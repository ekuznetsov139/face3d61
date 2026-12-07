"""Left/right mirror-equivariant layers (inference only).

Every layer here commutes with the horizontal flip of the face crop: run on the mirrored image, it produces the mirrored
response.  What "mirrored" means for a stack of channels is described by a MirrorDesc (one entry per channel):

* even      -- the channel's map flips spatially and keeps its sign (a left/right-symmetric feature);
* sign-odd  -- the map flips and changes sign (an "x-like" feature: positive on one side of a pattern, negative on the
               other);
* swap pair -- two channels trade places as the map flips (used where the channels name left/right things: the keypoint
               heatmaps, e.g. eye_outer_l <-> eye_outer_r).

A weight tensor is stored unconstrained (``V``) and projected at run time onto the equivariant subspace,
``W = (V + S_out flip(V) S_in) / 2``, where S_in / S_out permute and sign the channels per the descriptors and flip
mirrors the kernel's width axis.  The stored tensors therefore have more numbers than the layer has degrees of freedom
(see NN.md for the free-parameter counts).  Names of parameters (``V``, ``b``, ``c_V``, ``c_be``, ``p_V``, ``p_be``,
``qkv``) are those of the training code, so checkpoints load with ``strict=True``.

Only what the two variants use is implemented: sign-odd features are single channels with a tanh activation and their
own normalisation; there is no swap-pair channel class in the encoder."""
import torch
import torch.nn.functional as F
from torch import nn


class MirrorDesc:
    """How a left-right mirror acts on a stack of channels: channel i of the mirrored input's map equals
    sign[i] * (channel perm[i] of the original, spatially flipped).  perm is an involution.  Concatenate with +."""

    def __init__(self, perm, sign):
        self.perm, self.sign = list(perm), list(sign)
        assert all(self.perm[p] == i for i, p in enumerate(self.perm)), "perm must be an involution"
        assert all(self.sign[p] == s for p, s in zip(self.perm, self.sign)), "pair partners need the same sign"

    def __len__(self):
        return len(self.perm)

    def __add__(self, other):
        n = len(self)
        return MirrorDesc(self.perm + [p + n for p in other.perm], self.sign + other.sign)

    @staticmethod
    def even(n):
        return MirrorDesc(range(n), [1.0] * n)

    @staticmethod
    def odd(n):
        return MirrorDesc(range(n), [-1.0] * n)

    @staticmethod
    def pairs(n_pairs):
        return MirrorDesc([i ^ 1 for i in range(2 * n_pairs)], [1.0] * (2 * n_pairs))

    @staticmethod
    def keypoints(names):
        """One channel per keypoint name: *_l <-> *_r swap pairs, everything else even."""
        idx = {n: i for i, n in enumerate(names)}
        perm = [idx.get(n[:-2] + ("_r" if n.endswith("_l") else "_l"), i) if n.endswith(("_l", "_r")) else i
                for i, n in enumerate(names)]
        return MirrorDesc(perm, [1.0] * len(names))

    def tensors(self, device):
        return torch.as_tensor(self.perm, device=device), torch.as_tensor(self.sign, device=device)

    def apply(self, t, dim=1):
        """The channel part of the mirror (the caller flips spatially)."""
        perm, sign = self.tensors(t.device)
        shape = [1] * t.dim()
        shape[dim] = -1
        return t.index_select(dim, perm) * sign.to(t.dtype).view(shape)


def mirror_project(V, d_out, d_in):
    """W = (V + S_out mirror(V) S_in) / 2 for (O, I, ...) kernels (mirror = flip of the last axis; none for 2-D)."""
    po, so = d_out.tensors(V.device)
    pi, si = d_in.tensors(V.device)
    T = torch.flip(V, dims=[-1]) if V.dim() == 4 else V
    T = T.index_select(0, po) * so.to(V.dtype).view(-1, *([1] * (V.dim() - 1)))
    T = T.index_select(1, pi) * si.to(V.dtype).view(1, -1, *([1] * (V.dim() - 2)))
    return 0.5 * (V + T)


def mirror_bias(b, d_out):
    po, so = d_out.tensors(b.device)
    return 0.5 * (b + so.to(b.dtype) * b.index_select(0, po))


def split_desc(n, odd_frac=1.0 / 6.0):
    """n channels: even, then max(1, round(n * odd_frac)) swap pairs (the decoder's layout)."""
    p = max(1, round(n * odd_frac)) if n >= 3 else 0
    return MirrorDesc.even(n - 2 * p) + MirrorDesc.pairs(p)


def kp_split(names, n_first):
    """Keypoint channels -> (first, rest) index lists, ``first`` of exactly n_first channels made of whole mirror pairs
    and midline keypoints, so neither part splits a pair."""
    idx = {n: i for i, n in enumerate(names)}
    partner = [idx.get(n[:-2] + ("_r" if n.endswith("_l") else "_l"), i) if n.endswith(("_l", "_r")) else i
               for i, n in enumerate(names)]
    first, used = [], set()
    for i in range(len(names)):
        if len(first) == n_first:
            break
        if i in used:
            continue
        grp = [i] if partner[i] == i else [i, partner[i]]
        if len(first) + len(grp) <= n_first:
            first += grp
            used.update(grp)
    if len(first) != n_first:
        raise ValueError(f"cannot pick {n_first} keypoint channels made of whole pairs")
    return first, [i for i in range(len(names)) if i not in used]


class _Frozen:
    """Inference cache of projected weights (FaceKeypointer.freeze): the projection gives the same tensors on every
    call, so computing it once at load time changes no output bit; it saves about half the kernel launches per call."""
    _frozen = None

    def freeze(self):
        self._frozen = None
        self._frozen = self._project_all()

    def unfreeze(self):
        self._frozen = None


class MirrorConv2d(_Frozen, nn.Module):
    """k x k conv (k odd, 'same' padding) whose output obeys d_out whenever its input obeys d_in."""

    def __init__(self, d_in, d_out, k=3):
        super().__init__()
        self.d_in, self.d_out, self.k = d_in, d_out, k
        self.V = nn.Parameter(torch.zeros(len(d_out), len(d_in), k, k))
        self.b = nn.Parameter(torch.zeros(len(d_out)))

    def _project_all(self):
        with torch.no_grad():
            return self.weight(), mirror_bias(self.b, self.d_out)

    def weight(self):
        return self._frozen[0] if self._frozen is not None else mirror_project(self.V, self.d_out, self.d_in)

    def bias(self):
        return self._frozen[1] if self._frozen is not None else mirror_bias(self.b, self.d_out)

    def forward(self, x):
        return F.conv2d(x, self.weight().to(x.dtype), self.bias().to(x.dtype), padding=self.k // 2)


class MirrorLinear(_Frozen, nn.Module):
    """nn.Linear-shaped (acts on the last axis): a 1x1 MirrorConv2d."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.d_in, self.d_out = d_in, d_out
        self.in_features, self.out_features = len(d_in), len(d_out)
        self.V = nn.Parameter(torch.zeros(len(d_out), len(d_in)))
        self.b = nn.Parameter(torch.zeros(len(d_out)))

    def _project_all(self):
        with torch.no_grad():
            return self.weight(), mirror_bias(self.b, self.d_out)

    def weight(self):
        return self._frozen[0] if self._frozen is not None else mirror_project(self.V, self.d_out, self.d_in)

    def bias(self):
        return self._frozen[1] if self._frozen is not None else mirror_bias(self.b, self.d_out)

    def forward(self, x):
        return F.linear(x, self.weight().to(x.dtype), self.bias().to(x.dtype))


class MirrorConvLayer(_Frozen, nn.Module):
    """One encoder level: 3x3 conv -> activation -> [multi-head self-attention, added] -> learned 2x downsampler.
    The caller applies norm_act() to the output.

    ``C`` output channels of which ``P`` are sign-odd (the rest even).  The 3x3 conv makes E = C - P even channels
    (biased, GELU) and P odd ones (no bias -- a bias is even -- and tanh, an odd function).
    Downsampler, pool_mode 2: a 4x4 conv at stride 2, padding 1, C -> C with P odd.  (Trained as 'same' padding at full
    resolution then [::2, ::2], which computes the same values: the kept output o reads input rows 2o - 1 .. 2o + 2.)
    pool_mode 1: that conv for C/2 outputs (pool_odd of them odd), concatenated with a 2x2 average pool of the first C/2
    feature channels (all even here).  pool_groups > 1: the 4x4 conv is grouped (contiguous groups; stored as a full
    kernel with the cross-group weights masked to zero).
    Attention (attn=True): one MirrorLinear makes q, k, v per position; nh heads; q and k share a layout per head (half
    even, half sign-odd), so q . k is mirror-invariant; v has the features' layout and the attended response is added."""

    def __init__(self, d_in, C, P, pool_mode=2, pool_groups=1, pool_odd=None, attn=False, attn_heads=4):
        super().__init__()
        E = C - P
        self.d_in, self.in_channels, self.out_channels, self.n_even, self.n_odd = d_in, len(d_in), C, E, P
        self.do_poolconv, self.pool_groups = pool_mode, pool_groups
        self._d_lin = MirrorDesc.even(E) + MirrorDesc.odd(P)          # 3x3 conv outputs = the features y
        self.c_V = nn.Parameter(torch.zeros(E + P, len(d_in), 3, 3))
        self.c_be = nn.Parameter(torch.zeros(E))
        if pool_mode == 2:
            Cp, Pp = C, P
        else:
            Cp, Pp = C // 2, pool_odd
        Ep = Cp - Pp
        self._p_even, self._p_odd = Ep, Pp
        self._d_plin = MirrorDesc.even(Ep) + MirrorDesc.odd(Pp)
        if pool_mode == 1:
            half = MirrorDesc.even(C // 2) if E >= C // 2 else MirrorDesc.even(E) + MirrorDesc.odd(C // 2 - E)
        else:
            half = MirrorDesc.even(0)
        self._d_out = MirrorDesc.even(Ep) + MirrorDesc.odd(Pp) + half
        if pool_groups > 1:
            go, gi = (Ep + Pp) // pool_groups, C // pool_groups
            gm = ((torch.arange(Ep + Pp) // go)[:, None] == (torch.arange(C) // gi)[None, :]).to(torch.float32)
            self.register_buffer("_pool_mask", gm[:, :, None, None], persistent=False)
        self.p_V = nn.Parameter(torch.zeros(Ep + Pp, C, 4, 4))
        self.p_be = nn.Parameter(torch.zeros(Ep))
        self.register_buffer("_odd_out", torch.tensor([s < 0 for s in self._d_out.sign]), persistent=False)
        self.attn = attn
        if attn:
            D = (C // 2 + 3) & ~3
            nh = attn_heads
            hd = D // nh
            d_qk = MirrorDesc.even(0)
            for _ in range(nh):
                d_qk = d_qk + MirrorDesc.even(hd - hd // 2) + MirrorDesc.odd(hd // 2)
            self.D, self.nh, self._d_qk = D, nh, d_qk
            self.qkv = MirrorLinear(self._d_lin, d_qk + d_qk + self._d_lin)

    def _project_all(self):
        with torch.no_grad():
            return self.conv_weight(), self.pool_weight()

    def conv_weight(self):
        if self._frozen is not None:
            return self._frozen[0]
        return mirror_project(self.c_V, self._d_lin, self.d_in)

    def pool_weight(self):
        if self._frozen is not None:
            return self._frozen[1]
        W = mirror_project(self.p_V, self._d_plin, self._d_lin)
        return W * self._pool_mask if self.pool_groups > 1 else W

    @staticmethod
    def _emit(y, E, b_even, act):
        """(B, E + P, H, W): bias the even channels; with act, GELU on even and tanh on odd channels."""
        ye = y[:, :E] + b_even.to(y.dtype)[None, :, None, None]
        yo = y[:, E:]
        return torch.cat([F.gelu(ye), torch.tanh(yo)] if act else [ye, yo], dim=1)

    def _attend(self, y):
        B, C, H, W = y.shape
        w = y.reshape(B, C, H * W).permute(0, 2, 1)                           # (B, HW, C)
        qkv = self.qkv(w)
        D, nh = self.D, self.nh
        q, k, v = qkv[..., :D], qkv[..., D:2 * D], qkv[..., 2 * D:]
        q = q.reshape(B, H * W, nh, D // nh) / ((D // nh) ** 0.25)
        k = k.reshape(B, H * W, nh, D // nh) / ((D // nh) ** 0.25)
        v = v.reshape(B, H * W, nh, C // nh)
        a = torch.softmax(torch.einsum("bijk,bmjk->bimj", q, k), dim=2)
        r = torch.einsum("bimj,bmjl->bijl", a, v).permute(0, 2, 3, 1).reshape(y.shape)
        return y + r

    def norm_act(self, x, eps=1e-5):
        """The level's normalisation + activation (mirror-equivariant GroupNorm(1) + GELU): even channels centred and
        scaled by their own mean / variance, odd channels scaled by their own RMS (not centred: an odd channel's mean
        flips sign under the mirror); then GELU on even and tanh on odd channels."""
        odd = self._odd_out[None, :, None, None]
        ev = (~self._odd_out).to(x.dtype)[None, :, None, None]
        HW = x.shape[2] * x.shape[3]
        mu = (x * ev).sum((1, 2, 3), keepdim=True) / (ev.sum() * HW)
        xc = x - mu * ev
        od = 1.0 - ev
        var_e = (xc.pow(2) * ev).sum((1, 2, 3), keepdim=True) / (ev.sum() * HW)
        var_o = (x.pow(2) * od).sum((1, 2, 3), keepdim=True) / (od.sum() * HW)
        xn = xc * torch.where(odd, torch.rsqrt(var_o + eps), torch.rsqrt(var_e + eps))
        return torch.where(odd, torch.tanh(xn), F.gelu(xn))

    def forward(self, x):
        y = F.conv2d(x, self.conv_weight().to(x.dtype), padding=1)
        y = self._emit(y, self.n_even, self.c_be, True)
        if self.attn:
            y = self._attend(y)
        yc = F.conv2d(y, self.pool_weight().to(y.dtype), stride=2, padding=1)
        yc = self._emit(yc, self._p_even, self.p_be, False)
        if self.do_poolconv == 1:
            return torch.cat([yc, F.avg_pool2d(y, 2, 2)[:, :self.out_channels // 2]], dim=1)
        return yc

    def mirror_desc(self):
        return self._d_out


class MirrorUpLayer(nn.Module):
    """Decoder level body: a mirror-constrained 3x3 conv for the first channels and a per-pixel MirrorLinear for the
    rest, concatenated; GroupNorm(1, no affine); GELU; optionally a fixed reordering of the output channels.  Output
    layout = d_conv + d_lin (even channels and swap pairs only: the activation would break a sign-odd channel)."""

    def __init__(self, d_in, d_conv, d_lin, out_order=None):
        super().__init__()
        d_out = d_conv + d_lin
        assert all(s > 0 for s in d_out.sign)
        self.in_channels, self.out_channels, self.d_out = len(d_in), len(d_out), d_out
        self.linear_conv = MirrorConv2d(d_in, d_conv, k=3)
        self.linear = MirrorLinear(d_in, d_lin)
        self.ln = nn.GroupNorm(1, len(d_out), affine=False)
        self.register_buffer("_out_order", None if out_order is None else torch.as_tensor(out_order), persistent=False)

    def forward(self, x):
        y_lin = self.linear(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        y = torch.cat([self.linear_conv(x), y_lin], dim=1)
        y = F.gelu(self.ln(y))
        if self._out_order is not None:
            y = y.index_select(1, self._out_order)
        return y
