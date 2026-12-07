"""Single-box AlphaPose (Halpe-136, FastPose 256x192) inference, self-contained except for the `alphapose` package.

One pose pass for one box:

1. The box goes to a 256 x 192 (h x w) input window.  A box WIDER than 192:256 is extended DOWNWARD only (its top stays
   at the top of the window, after the 1.25 scale_mult), because the model expects the head at the top of a person
   crop; centring a head-only box puts the face mid-window and its heatmap scores collapse.  Taller boxes use
   alphapose's own symmetric _box_to_center_scale.
2. The window is sampled bilinearly with the border replicated, BGR -> RGB, / 256, minus the per-channel means
   (0.406, 0.457, 0.480).  On the GPU this is a small Triton warp kernel (3 channels, bilinear, border replicated,
   BGR -> RGB); a torch version of the same math (float32, same order) serves on the CPU -- it differs by 1 grey level
   on ~0.1-0.5 % of the values (fused multiply-adds), enough to move an occasional keypoint by a heatmap cell.
3. Body / foot heatmaps (0..25) are decoded with heatmap_to_coord_simple, face / hand (26..135) with
   heatmap_to_coord_simple_regress, both against the padded box, so coordinates come back in image pixels.

There is no second, face-specific refinement pass: the face landmarks are those of this one pass.
"""
import numpy as np
import torch
import triton
import triton.language as tl

INPUT_H, INPUT_W = 256, 192
MEANS = (0.406, 0.457, 0.480)


def load_pose_model(cfg_path, weights_path, device="cuda"):
    """The pose model and its decoder settings (heatmap size, normalisation type) from an AlphaPose config + weights."""
    from alphapose.models import builder
    from alphapose.utils.config import update_config
    cfg = update_config(cfg_path)
    model = builder.build_sppe(cfg.MODEL, preset_cfg=cfg.DATA_PRESET)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval().to(device)
    return dict(model=model, device=torch.device(device), hm_size=cfg.DATA_PRESET.HEATMAP_SIZE,
                norm_type=cfg.LOSS.get("NORM_TYPE", None))


def center_scale(box):
    """box = (left, top, right, bottom) -> alphapose center / scale, with the downward extension for wide boxes."""
    from alphapose.utils.bbox import _box_to_center_scale
    aspect = float(INPUT_W) / INPUT_H
    xmin, ymin, xmax, ymax = box
    w, h = xmax - xmin, ymax - ymin
    if w > aspect * h:
        new_h, mult = w / aspect, 1.25
        center = np.array([xmin + w * 0.5, ymin + new_h * mult * 0.5], dtype=np.float32)
        scale = np.array([w, new_h], dtype=np.float32) * mult
    else:
        center, scale = _box_to_center_scale(xmin, ymin, w, h, aspect)
    return center, scale


@triton.jit
def _warp_kernel(dst, src, w, h, dst_w, dst_h,
                 m11: float, m12: float, m13: float, m21: float, m22: float, m23: float):
    """dst (dst_h, dst_w, 3) uint8 RGB <- src (h, w, 3) uint8 BGR at (m11 x + m12 y + m13, m21 x + m22 y + m23):
    bilinear, coordinates clamped to the image (border replicated)."""
    x = (tl.program_id(0) * 64 + tl.arange(0, 64)).cast(tl.int32)
    y = tl.program_id(1).cast(tl.int32)
    src_x = (m11 * x + m12 * y + m13)
    src_y = (m21 * x + m22 * y + m23)
    src_x = tl.minimum(tl.maximum(src_x, 0.0), w - 1.0)
    src_y = tl.minimum(tl.maximum(src_y, 0.0), h - 1.0)
    src_fx = tl.floor(src_x)
    src_fy = tl.floor(src_y)
    src_ix = src_fx.cast(tl.int32)
    src_iy = src_fy.cast(tl.int32)
    fx = src_x - src_fx
    fy = src_y - src_fy
    src_ix = tl.maximum(src_ix, 0)
    src_iy = tl.maximum(src_iy, 0)
    src_ix = tl.minimum(src_ix, w - 1)
    src_iy = tl.minimum(src_iy, h - 1)
    mask = (x < dst_w) & (y < dst_h)
    for it in range(3):
        v_src_00 = tl.load(src + src_ix * 3 + src_iy * 3 * w + it, mask=True, other=0)
        v_src_01 = tl.load(src + tl.minimum(src_ix + 1, w - 1) * 3 + src_iy * 3 * w + it, mask=True, other=0)
        v_src_10 = tl.load(src + src_ix * 3 + tl.minimum(src_iy + 1, h - 1) * 3 * w + it, mask=True, other=0)
        v_src_11 = tl.load(src + tl.minimum(src_ix + 1, w - 1) * 3 + tl.minimum(src_iy + 1, h - 1) * 3 * w + it,
                           mask=True, other=0)
        v_src = v_src_00 * (1 - fx) * (1 - fy) + v_src_01 * fx * (1 - fy) + v_src_10 * (1 - fx) * fy + v_src_11 * fx * fy
        tl.store(dst + x * 3 + y * 3 * dst_w + (2 - it), v_src, mask=mask)


def sample_window(img, m11, m13, m22, m23):
    """(H, W, 3) uint8 BGR tensor -> (3, 256, 192) float32 RGB input, normalised."""
    if img.device.type == "cpu":
        return sample_window_torch(img, m11, m13, m22, m23)
    out = torch.zeros((INPUT_H, INPUT_W, 3), dtype=torch.uint8, device=img.device)
    _warp_kernel[triton.cdiv(INPUT_W, 64), INPUT_H](out, img, img.shape[1], img.shape[0], INPUT_W, INPUT_H,
                                                      m11, 0.0, m13, 0.0, m22, m23, num_warps=1)
    out = out.to(torch.float32).permute(2, 0, 1) / 256.
    for c in range(3):
        out[c].add_(-MEANS[c])
    return out


def sample_window_torch(img, m11, m13, m22, m23):
    """CPU fallback of sample_window: (H, W, 3) uint8 BGR tensor -> (3, 256, 192) float32 RGB input.  dst (x, y) samples src (m11 x + m13,
    m22 y + m23), bilinear, coordinates clamped to the image (border replicated), uint8 truncation as the Triton store."""
    dev = img.device
    h, w = img.shape[:2]
    f32 = torch.float32
    x = torch.arange(INPUT_W, dtype=torch.int32, device=dev).to(f32)
    y = torch.arange(INPUT_H, dtype=torch.int32, device=dev).to(f32)
    sx = (torch.tensor(m11, dtype=f32, device=dev) * x + torch.tensor(m13, dtype=f32, device=dev))
    sy = (torch.tensor(m22, dtype=f32, device=dev) * y + torch.tensor(m23, dtype=f32, device=dev))
    sx = sx.clamp(0.0, w - 1.0)
    sy = sy.clamp(0.0, h - 1.0)
    fx0, fy0 = torch.floor(sx), torch.floor(sy)
    ix, iy = fx0.to(torch.int64).clamp(0, w - 1), fy0.to(torch.int64).clamp(0, h - 1)
    fx, fy = (sx - fx0)[None, :, None], (sy - fy0)[:, None, None]
    ix1, iy1 = (ix + 1).clamp(max=w - 1), (iy + 1).clamp(max=h - 1)
    src = img.to(f32)
    v00 = src[iy][:, ix]
    v01 = src[iy][:, ix1]
    v10 = src[iy1][:, ix]
    v11 = src[iy1][:, ix1]
    v = v00 * (1 - fx) * (1 - fy) + v01 * fx * (1 - fy) + v10 * (1 - fx) * fy + v11 * fx * fy
    v = v.to(torch.uint8)                                   # truncation, as storing float into uint8
    out = v.flip(-1).to(f32).permute(2, 0, 1) / 256.        # BGR -> RGB
    for c in range(3):
        out[c].add_(-MEANS[c])
    return out


@torch.no_grad()
def pose_single_box(pm, bgr, box=None):
    """Raw 136-point output for one box of a BGR uint8 image: (coords (136, 2) in image pixels, scores (136,))."""
    from alphapose.utils.bbox import _center_scale_to_box
    from alphapose.utils.transforms import (get_affine_transform, heatmap_to_coord_simple,
                                            heatmap_to_coord_simple_regress)
    if box is None:
        box = (0, 0, bgr.shape[1], bgr.shape[0])
    center, scale = center_scale(box)
    trans = get_affine_transform(center, scale, 0, [INPUT_W, INPUT_H])
    img = torch.from_numpy(np.ascontiguousarray(bgr)).to(pm["device"])
    inp = sample_window(img, 1. / trans[0][0], -trans[0][2] / trans[0][0], 1. / trans[1][1], -trans[1][2] / trans[1][1])
    padded = _center_scale_to_box(center, scale)
    preds = pm["model"](inp[None])
    bb = (padded[0], padded[1], padded[2], padded[3])
    c_body, s_body = heatmap_to_coord_simple(preds[0, :26], bb, hm_shape=pm["hm_size"], norm_type=pm["norm_type"])
    c_face, s_face = heatmap_to_coord_simple_regress(preds[0, 26:], bb, hm_shape=pm["hm_size"],
                                                     norm_type=pm["norm_type"])
    coords = np.concatenate((c_body, c_face), axis=0)                 # regress squeezes the batch axis itself
    scores = np.concatenate((s_body, s_face), axis=0).reshape(-1)
    return coords, scores
