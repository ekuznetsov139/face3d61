"""The Face3D61 network, variants "compact" and "high", as plain PyTorch modules (inference only).

Architecture version ARCH_VERSION (1).  A checkpoint records the architecture version it was trained with, and
build_model() constructs the matching network, so a later version of this package can keep building version-1
networks for version-1 checkpoints.  NN.md describes the design; in short:

* encoder: 7 levels, each a 3x3 conv + activation [+ multi-head self-attention, "compact" levels 3-6] + a learned 2x
  downsampler, then a mirror-equivariant GroupNorm(1) + activation.  Every level is left/right mirror-equivariant: its
  channels are "even" (flip with the image) or "sign-odd" (flip and change sign); odd channels take tanh and their own
  normalisation.
* embedding: the spatial means of levels 5 and 6, concatenated (no dense layer).
* geometry heads (mirror-equivariant linear layers on the embedding): orientation (8 numbers), a trained mean head plus
  an 11-coefficient symmetric deformation (5 PCA-initialised rows, 3 hand-made mouth rows behind an ELU, 3 learned
  rows), its pinhole projection into the crop, and per-keypoint visibility.
* decoder: 6 levels, 2x2 -> 128x128: a 2x upsample with a radial 3x3 smoother (one Triton kernel), concat the encoder
  level of the same size, a mirror-constrained 3x3 conv (1/8 of the outputs) + per-pixel linear, GroupNorm(1), GELU;
  levels 0-4 then a per-pixel linear to the 61 keypoint channels + GELU; a spatial softmax on every level.

Coordinate convention: heatmap cell i of the 128 grid decodes to x = 0.5 + 2i,
y = 1 + 2i, and the 3D head projects around (127.5, 128) -- so a horizontal flip of the crop is x -> 255 - x, the
convention of the training labels.  The model's predictions are exactly mirror-consistent: run on the flipped crop they
are the flipped predictions (with _l / _r swapped).

Parameter and buffer names are those of the training code, so checkpoints load with ``strict=True``.  The buffers
``_deform_reg_ear_idx`` / ``_deform_reg_l_idx`` feed only a training regulariser; they are kept so strict loading works.
The package holds no 3D head of its own: the mean head comes from the checkpoint (``head_mean`` + ``head_gauge``)."""
import torch
import torch.nn.functional as F
from torch import nn

from .constants import KEYPOINT_NAMES
from .mirror import MirrorConvLayer, MirrorDesc, MirrorLinear, MirrorUpLayer, kp_split, split_desc
from .radial_upsample import RadialUpsample2x

KP_COUNT = len(KEYPOINT_NAMES)          # 61
N_BASIS_PC, N_BASIS_MOUTH, N_BASIS_LEARN = 5, 3, 3
N_BASIS = N_BASIS_PC + N_BASIS_MOUTH + N_BASIS_LEARN

XY_ORIGIN = (0.5, 1.0)                  # heatmap cell i -> crop pixel origin + 2 i, per axis
PROJ_CENTER = (127.5, 128.0)            # the 3D head's projection centre in the crop, per axis

# The network definition's version.  Change it (and keep the old definition buildable) whenever a change to the code
# below would alter the parameter set or the outputs of an existing checkpoint.
ARCH_VERSION = 1

# Per variant, per encoder level (out channels C, of which P sign-odd; downsampler mode 2 =
# 4x4 conv at stride 2, 1 = half 4x4 conv (pool_odd of its outputs odd) + half 2x2 average pool; pool_groups;
# self-attention), the attention head count and the decoder width.
VARIANTS = {
    "compact": dict(attn_heads=4, up_width=91, levels=(
        dict(C=12, P=2, pool_mode=2, pool_groups=2),
        dict(C=16, P=2, pool_mode=2, pool_groups=2),
        dict(C=32, P=5, pool_mode=2, pool_groups=2),
        dict(C=48, P=8, pool_mode=2, pool_groups=2, attn=True),
        dict(C=48, P=8, pool_mode=1, pool_odd=4, attn=True),
        dict(C=48, P=8, pool_mode=1, pool_odd=4, attn=True),
        dict(C=48, P=8, pool_mode=1, pool_odd=4, attn=True),
    )),
    "high": dict(attn_heads=4, up_width=122, levels=(
        dict(C=28, P=18, pool_mode=2),
        dict(C=40, P=20, pool_mode=2),
        dict(C=64, P=24, pool_mode=2),
        dict(C=112, P=32, pool_mode=2),
        dict(C=112, P=32, pool_mode=1, pool_odd=16),
        dict(C=112, P=32, pool_mode=1, pool_odd=16),
        dict(C=112, P=32, pool_mode=1, pool_odd=16),
    )),
}
EMBED_LEVELS = (5, 6)                   # encoder levels whose spatial means form the embedding

# (keypoint, axis) slots pinned to 0 in the symmetric head layout: brow_center.z,
# eye_outer_l.y (eye_outer_r.y follows) and nose_low.y / .z.  Together with x = 0 on the midline they fix the canonical
# frame -- nose_low at the origin, eye_outer.y = 1 the scale, brow_center.z = 0 the pitch.
HEAD_PINS = (("brow_center", 2), ("eye_outer_l", 1), ("nose_low", 1), ("nose_low", 2))

# Mirror behaviour of the 8 packed orientation outputs (cam_dir x, y, z, roll, offset x, y, raw scale, raw inv_TTL):
# a flip negates cam_dir.x, the roll and the x offset.
ORIENT_SIGNS = (-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0)


def symmetric_deform_projection(kp_names=KEYPOINT_NAMES, pin_kp_axis=HEAD_PINS):
    """The compressed layout of the symmetric mean head and deformation rows.

    A row in this layout stores only the free (keypoint, axis) slots of a left/right-symmetric head or deformation:
    midline keypoints have x pinned to 0, a _r keypoint copies its _l sibling with x negated, and the ``pin_kp_axis``
    slots (mirrored to the other side) are pinned to 0.  Returns (param_indices (K, 3) int64, param_signs (K, 3) float32,
    n_free); a row expands to (K, 3) as ``row[param_indices] * param_signs``.  n_free = 98 for the 61 keypoints."""
    pin_set = set(pin_kp_axis)
    for name, axis in tuple(pin_set):
        if name.endswith('_l'):
            pin_set.add((name[:-2] + '_r', axis))
        elif name.endswith('_r'):
            pin_set.add((name[:-2] + '_l', axis))
    kp_names = list(kp_names)
    axis_indices = [i for i, n in enumerate(kp_names) if not (n.endswith('_l') or n.endswith('_r'))]
    pair_l_indices = [i for i, n in enumerate(kp_names) if n.endswith('_l')]
    param_indices = torch.zeros((len(kp_names), 3), dtype=torch.int64)
    param_signs = torch.zeros((len(kp_names), 3), dtype=torch.float32)
    free = 0
    for i in axis_indices:
        for a in (1, 2):
            if (kp_names[i], a) not in pin_set:
                param_indices[i, a] = free
                param_signs[i, a] = 1.0
                free += 1
    for li in pair_l_indices:
        ri = kp_names.index(kp_names[li][:-2] + '_r')
        for a in (0, 1, 2):
            if (kp_names[li], a) in pin_set:
                continue
            param_indices[li, a] = free
            param_signs[li, a] = 1.0
            param_indices[ri, a] = free
            param_signs[ri, a] = -1.0 if a == 0 else 1.0
            free += 1
    return param_indices, param_signs, free


def log_scale_hsv_2(x):
    """(B, 4, H, W) BGR + alpha in [0, 1) -> the 12 input planes: log B, G, R, alpha, log mean, log (max - min), and
    sin / cos of 1x, 2x, 4x a hue angle."""
    a = x[:, 3:4, :, :]
    x = x[:, :3, :, :]
    sh = [x.shape[0], 1, x.shape[2], x.shape[3]]
    v = torch.mean(x, axis=1).reshape(sh)
    s = torch.maximum(torch.max(x, axis=1).values - torch.min(x, axis=1).values, torch.tensor(1. / 256.)).reshape(sh)
    h = x - v
    h_angle = torch.where((h[:, 0, :, :] == 0.0) & (h[:, 1, :, :] == 0.0), 0.0,
                          torch.atan2(h[:, 0, :, :], h[:, 1, :, :])).reshape(sh)
    hs = torch.sin(h_angle)
    hc = torch.cos(h_angle)
    h2s = torch.sin(h_angle * 2)
    h2c = torch.cos(h_angle * 2)
    h4s = torch.sin(h_angle * 4)
    h4c = torch.cos(h_angle * 4)
    x = torch.log(torch.maximum(x[:, :3, :, :], torch.tensor(1. / 256.)))
    v = torch.log(torch.maximum(v, torch.tensor(1. / 256.)))
    s = torch.log(s)
    return torch.concatenate([x, a, v, s, hs, hc, h2s, h2c, h4s, h4c], axis=1)


def spatial_softmax(x):
    """Softmax over the last axis (max-subtracted)."""
    x = x - torch.max(x, dim=2, keepdim=True).values
    x = torch.exp(x)
    return x / torch.sum(x, dim=2, keepdim=True)


def nn_projection_torch(z_row, roll, scale, offset, inv_TTL, kp, center):
    """Pinhole projection of (B, K, 3) head keypoints into the crop.

    z_row (B, 3) camera direction in head coords, roll (B,) about it, scale (B,) crop pixels per head unit, offset (B, 2)
    pixel shift, inv_TTL (B,) 1 / camera distance, center a number or (cx, cy).  Returns (B, K, 2) crop pixels, y down."""
    face_up = torch.tensor([0.0, 1.0, 0.0], device=z_row.device, dtype=z_row.dtype)
    y_row = face_up - z_row[:, 1:2] * z_row
    y_row = y_row / torch.sqrt(torch.sum(y_row ** 2, dim=1, keepdim=True) + 1e-8)
    x_row = torch.cross(y_row, z_row, dim=1)
    roll, scale, inv_TTL = roll[:, None], scale[:, None], inv_TTL[:, None]
    c, s = torch.cos(roll), torch.sin(roll)
    x_new = c * x_row + s * y_row
    y_new = -s * x_row + c * y_row
    R1 = torch.stack([x_new, y_new, z_row], dim=1)
    t = torch.einsum("bij,bkj->bki", R1, kp)
    t_xy = t[:, :, :2] * scale[:, None, :] + offset[:, None, :]
    denom = 1.0 - t[:, :, 2:3] * inv_TTL[:, None, :]
    DENOM_MIN = 1e-2                       # keeps |denom| >= 0.01, sign preserved (points on the focal plane)
    _denom_sign = torch.where(denom >= 0, torch.ones_like(denom), -torch.ones_like(denom))
    denom = torch.where(denom.abs() < DENOM_MIN, _denom_sign * DENOM_MIN, denom)
    t_xy = t_xy / denom
    cx, cy = center if isinstance(center, (tuple, list)) else (center, center)
    nn_x = cx + t_xy[:, :, 0]
    nn_y = cy - t_xy[:, :, 1]
    return torch.stack([nn_x, nn_y], dim=-1)


def _scaled(d, sg):
    return MirrorDesc(d.perm, [sg * x for x in d.sign])


class FaceKeypointer(nn.Module):
    """Face keypointer, architecture version 1, ``variant`` "compact" or "high".  ``forward(x)`` takes
    (B, 256, 256, 3 or 4) BGR(A) values in 0..255 (uint8, or a float / bf16 tensor holding the same integers) and returns
    a dict -- see forward().

    ``use_bf16``: run the network in bfloat16.  That needs the module's parameters in bf16 too
    (``model.to(torch.bfloat16)``); load_model() does both."""

    CONV_COUNT = 7
    ARCH_VERSION = 1

    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {sorted(VARIANTS)}, got {variant!r}")
        cfg = VARIANTS[variant]
        self.variant, self.arch_version = variant, self.ARCH_VERSION
        self.xy_origin, self.proj_center = XY_ORIGIN, PROJ_CENTER
        self.use_bf16 = False
        K = KP_COUNT
        names = list(KEYPOINT_NAMES)

        pi, ps, n_free = symmetric_deform_projection()
        self.register_buffer("_deform_reg_ear_idx", torch.tensor(
            [KEYPOINT_NAMES.index(n) for n in ("ear_l", "earlow_l", "earlobe_l", "eartop_l", "parietal_l")]))
        self.register_buffer("_deform_reg_l_idx", torch.tensor([k for k, n in enumerate(KEYPOINT_NAMES) if n.endswith("_l")]))
        self.register_buffer("v3_param_indices", pi)
        self.register_buffer("v3_param_signs", ps)
        # The mean head and the basis rows, all in the compressed layout above; their values come from the checkpoint.
        # head_gauge holds the frame's one non-zero pinned value, eye_outer_{l,r}.y = 1 (the checkpoint carries it too).
        self.head_mean = nn.Parameter(torch.zeros(n_free))
        gauge = torch.zeros((K, 3), dtype=torch.float32)
        gauge[KEYPOINT_NAMES.index("eye_outer_l"), 1] = 1.0
        gauge[KEYPOINT_NAMES.index("eye_outer_r"), 1] = 1.0
        self.register_buffer("head_gauge", gauge)
        self.head_basis_v4_1_pc = nn.Parameter(torch.zeros(N_BASIS_PC, n_free))
        self.head_basis_v4_1_mouth = nn.Parameter(torch.zeros(N_BASIS_MOUTH, n_free), requires_grad=False)
        self.head_basis_v4_1_learnable = nn.Parameter(torch.zeros(N_BASIS_LEARN, n_free))

        # Encoder.  Level j's output is (256 >> (j + 1)) square; the input is 12 planes, all mirror-even.
        convs, d = [], MirrorDesc.even(12)
        for lv in cfg["levels"]:
            convs.append(MirrorConvLayer(d, lv["C"], lv["P"], pool_mode=lv["pool_mode"], pool_groups=lv.get("pool_groups", 1),
                                         pool_odd=lv.get("pool_odd"), attn=lv.get("attn", False), attn_heads=cfg["attn_heads"]))
            d = convs[-1].mirror_desc()
        self.convs = nn.ModuleList(convs)
        self.upscale_conv = RadialUpsample2x(normalized=True)

        d_e = MirrorDesc.even(0)
        for j in EMBED_LEVELS:
            d_e = d_e + self.convs[j].mirror_desc()
        width = len(d_e)
        self.embed_width = width
        d_kp = MirrorDesc.keypoints(names)

        # Geometry heads.  Visibility input = embedding x cam_dir.{x, y, z} then the embedding: cam_dir.x is odd.
        d_oh = split_desc(width)
        self.orient_estimator1 = MirrorLinear(d_e, d_oh)
        self.orient_estimator = MirrorLinear(d_oh, MirrorDesc(range(8), ORIENT_SIGNS))
        self.head_deformer = MirrorLinear(d_e, MirrorDesc.even(N_BASIS))
        self.visibility_estimator = MirrorLinear(_scaled(d_e, -1.0) + d_e + d_e + d_e, d_kp)

        # Decoder: level j runs at (4 << j) square and concatenates encoder level 5 - j.
        upconvs, out_transforms, d_x = [], [], d_e
        for j in range(self.CONV_COUNT - 1):
            last = j == self.CONV_COUNT - 2
            out_ch = K if last else cfg["up_width"]
            n_conv = max(1, int(round(out_ch * 0.125)))
            d_in = d_x + self.convs[self.CONV_COUNT - 2 - j].mirror_desc()
            if last:
                # heatmap channels: the conv part takes whole mirror pairs / midline keypoints, then a fixed reordering
                # back to keypoint order
                first, rest = kp_split(names, n_conv)
                sub = lambda ids: MirrorDesc([ids.index(d_kp.perm[i]) for i in ids], [1.0] * len(ids))
                order = sorted(range(K), key=lambda i: (first + rest)[i])
                upconvs.append(MirrorUpLayer(d_in, sub(first), sub(rest), out_order=order))
                d_x = d_kp
            else:
                d_conv, d_lin = split_desc(n_conv), split_desc(out_ch - n_conv)
                upconvs.append(MirrorUpLayer(d_in, d_conv, d_lin))
                d_x = d_conv + d_lin
                out_transforms.append(MirrorLinear(d_x, d_kp))
        self.upconvs = nn.ModuleList(upconvs)
        self.out_transforms = nn.ModuleList(out_transforms)

    def freeze(self):
        """Compute every mirror layer's projected weights once and reuse them (inference).  Outputs are bit-identical to
        the unfrozen model; a call costs about half the GPU kernel launches (batch 1: ~2.5x faster).  load_model() does
        this.  Moving or casting the model (.to / .cuda / .half ...) re-freezes it; train() unfreezes it, so a model
        being trained always uses its live parameters."""
        self._is_frozen = True
        for m in self.modules():
            if m is not self and hasattr(m, "freeze"):
                m.freeze()
        return self

    def unfreeze(self):
        self._is_frozen = False
        for m in self.modules():
            if m is not self and hasattr(m, "unfreeze"):
                m.unfreeze()
        return self

    def _apply(self, fn, *args, **kwargs):
        was = getattr(self, "_is_frozen", False)
        if was:
            self.unfreeze()
        out = super()._apply(fn, *args, **kwargs)
        if was:
            self.freeze()
        return out

    def train(self, mode=True):
        if mode and getattr(self, "_is_frozen", False):
            self.unfreeze()
        return super().train(mode)

    def base_head(self):
        """(61, 3) the trained mean head in head units, canonical frame (x left -> right, y up, z forward, nose_low at the
        origin, eye_outer.y = 1, brow_center.z = 0).  In the module's dtype (bf16 after ``.to(torch.bfloat16)``)."""
        return self.head_gauge + self.head_mean[self.v3_param_indices] * self.v3_param_signs

    def hemisphere_head(self):
        """(positions (61, 3), centre (3,)), float64 numpy: base_head() and the mean of its 61 rows -- what the
        hemisphere-visibility prior is computed from."""
        head = self.base_head().detach().to(torch.float32).cpu().numpy().astype(float)
        return head, head.mean(axis=0)

    def _expand_basis(self, rows):
        return rows[:, self.v3_param_indices.view(-1)].view(rows.shape[0], KP_COUNT, 3) * self.v3_param_signs[None, ...]

    def _run_geometry(self, dense_output):
        packed = self.orient_estimator(F.gelu(self.orient_estimator1(dense_output)))
        roll = packed[:, 3]
        cam_dir = packed[:, :3] / torch.sqrt(torch.sum(packed[:, :3] ** 2, axis=1, keepdim=True) + 1e-8)
        offset = packed[:, 4:6] * 256.
        _scale_raw = packed[:, 6]
        scale = 1.25 + 0.75 * _scale_raw / (1.0 + _scale_raw.abs())          # softsign into (0.5, 2.0)
        _ttl_raw = packed[:, 7]
        inv_TTL = 0.10 + 0.10 * _ttl_raw / (1.0 + _ttl_raw.abs())            # softsign into (0, 0.2)
        orient = torch.concatenate([cam_dir, roll[:, None], scale[:, None], offset, inv_TTL[:, None]], axis=1)

        coeffs = self.head_deformer(dense_output)                            # (B, 11): 5 pc, 3 mouth, 3 learnable
        head = self.base_head()[None, ...] + torch.einsum(
            "sij,bs->bij", self._expand_basis(self.head_basis_v4_1_pc), coeffs[:, :N_BASIS_PC])
        mouth_hi = N_BASIS_PC + N_BASIS_MOUTH
        head = head + torch.einsum("sij,bs->bij", self._expand_basis(self.head_basis_v4_1_mouth),
                                   F.elu(coeffs[:, N_BASIS_PC:mouth_hi]))
        head = head + torch.einsum("sij,bs->bij", self._expand_basis(self.head_basis_v4_1_learnable), coeffs[:, mouth_hi:])

        xy_3d = nn_projection_torch(
            z_row=cam_dir.to(torch.float32), roll=roll.to(torch.float32), scale=scale.to(torch.float32) * 32.0,
            offset=offset.to(torch.float32), inv_TTL=inv_TTL.to(torch.float32), kp=head.to(torch.float32),
            center=self.proj_center,
        ).to(dense_output.dtype)

        B = dense_output.shape[0]
        vis_in = (dense_output[:, None, :] * orient[:, :3, None]).reshape([B, -1])
        vis_in = torch.concatenate([vis_in, dense_output], axis=1)
        vis = torch.tanh(self.visibility_estimator(vis_in.to(dense_output.dtype))) * 0.5 + 0.5
        return orient, xy_3d, vis, head, coeffs

    def _run_decoder(self, x, bypass_layers):
        heatmaps = []
        n_up = len(self.upconvs)
        for j in range(n_up):
            x = self.upscale_conv(x.to(torch.bfloat16) if self.use_bf16 else x)     # 2x upsample + radial smoother
            x = torch.concatenate([x, bypass_layers[self.CONV_COUNT - 2 - j]], axis=1)
            x = self.upconvs[j](x)
            if j < n_up - 1:
                s = x.shape
                xt = self.out_transforms[j](x.permute([0, 2, 3, 1]).reshape([-1, s[1]]))
                xt = F.gelu(xt.reshape([s[0], s[2], s[3], -1]).permute([0, 3, 1, 2]))
            else:
                xt = x
            s = xt.shape
            heatmaps.append(spatial_softmax(xt.reshape([s[0], s[1], -1])).reshape(s))
        return heatmaps

    def forward(self, x):
        """x: (B, 256, 256, C) BGR(A), C = 3 or 4, values 0..255.  A 3-channel input gets an all-ones alpha.

        Returns a dict:
          heatmaps     list of 6 (B, 61, R, R) spatial-softmax maps, R = 4, 8, ..., 128
          visibility   (B, 61) in (0, 1)
          orientation  (B, 8): cam_dir (3, unit), residual roll, scale, offset (2, px), inv_TTL
          xy_3d        (B, 61, 2) the deformed 3D head projected into the crop, 256-px coords
          head_3d      (B, 61, 3) deformed head, head units
          coeffs       (B, 11) raw deformer coefficients (the mouth three go through an ELU before use)
        In bf16 mode everything is bf16 (head_3d too, since the mean head is a bf16 parameter then); note that xy_3d is
        then rounded to bf16 (0.5 px steps at 64-128, 1 px at 128-256)."""
        x = x.to(torch.float32) / 256.
        if x.shape[3] == 3:
            x = torch.concatenate([x, torch.ones([x.shape[0], x.shape[1], x.shape[2], 1], device=x.device)], axis=3)
        x = log_scale_hsv_2(x.permute(0, 3, 1, 2))
        if self.use_bf16:
            x = x.to(torch.bfloat16)

        bypass_layers, pooled = [], []
        for j in range(self.CONV_COUNT):
            x = self.convs[j].norm_act(self.convs[j](x))
            bypass_layers.append(x)
            if j in EMBED_LEVELS:
                pooled.append(torch.mean(x, axis=(2, 3)))
        dense_output = torch.concatenate(pooled, axis=1)                    # (B, embed_width)

        orient, xy_3d, vis, head, coeffs = self._run_geometry(dense_output)
        heatmaps = self._run_decoder(dense_output[:, :, None, None].repeat(1, 1, 2, 2), bypass_layers)
        return dict(heatmaps=heatmaps, visibility=vis, orientation=orient, xy_3d=xy_3d, head_3d=head, coeffs=coeffs)


# Every architecture version this package can build: version -> (network class, its variants).  A new version adds an
# entry and leaves the old ones in place.
ARCHITECTURES = {1: (FaceKeypointer, VARIANTS)}


def build_model(variant, arch_version=ARCH_VERSION):
    """An untrained network of the given architecture version and variant."""
    if arch_version not in ARCHITECTURES:
        raise ValueError(f"architecture version {arch_version} is not supported by this package (it builds versions "
                         f"{sorted(ARCHITECTURES)}); a newer package version may be needed")
    cls, variants = ARCHITECTURES[arch_version]
    if variant not in variants:
        raise ValueError(f"architecture version {arch_version} has no variant {variant!r} (has {sorted(variants)})")
    return cls(variant)
