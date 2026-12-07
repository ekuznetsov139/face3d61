"""2x nearest-neighbour upsample followed by a radial 3x3 smoother, as ONE Triton kernel (inference only).

Forward only (no autograd), with a CPU fallback.  The kernel is launched directly rather than registered as a custom
op; torch.compile traces a plain Triton launch as well.

It computes, at the same result, the pattern

    x = torch.repeat_interleave(x, 2, dim=2)
    x = torch.repeat_interleave(x, 2, dim=3)
    x = conv2d(x, k, padding=1)          # per channel, k = [[c,e,c],[e,m,e],[c,e,c]] (/ (4c + 4e + m) when normalized)

with (c, e, m) = ``weight``.  After the nearest-neighbour step a 3x3 stencil centred on output pixel (2i+a, 2j+b),
a, b in {0, 1}, only ever reads four input cells.  With di = 2a-1 and dj = 2b-1,

    y[2i+a, 2j+b] = own  * x[i,    j   ]        own  = c + 2e + m
                  + near * x[i+di, j   ]        near = c + e
                  + near * x[i,    j+dj]        far  = c
                  + far  * x[i+di, j+dj]        (all / (4c + 4e + m) when normalized)

and a cell outside x reads as 0, which is exactly conv2d's zero padding.  The kernel accumulates in float32 whatever
the input dtype (float32 or bfloat16) and stores in the input dtype.
"""
import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F

# Lanes per program.  On AMD every lane issues its own address, so a stride-2 load or store costs what a contiguous one
# does and no lane shuffling is needed.
_BLOCK = 32


@triton.jit
def _load_at(ptr, r, c, R, C):
    """Element (r, c) of an R x C plane as f32, 0 outside it.  r is a scalar, c a vector."""
    ok = (r >= 0) & (r < R) & (c >= 0) & (c < C)
    return tl.load(ptr + r * C + c, mask=ok, other=0).to(tl.float32)


@triton.jit
def _up2x_kernel(x_ptr, y_ptr, coef_ptr, H, W, BLOCK: tl.constexpr):
    """One program: BLOCK columns of input row i, writing the matching 2 x BLOCK columns of output rows 2i and 2i+1."""
    plane = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1)
    j = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    far = tl.load(coef_ptr)
    near = tl.load(coef_ptr + 1)
    own = tl.load(coef_ptr + 2)

    xp = x_ptr + plane * H * W
    a = _load_at(xp, i - 1, j - 1, H, W)
    b = _load_at(xp, i - 1, j, H, W)
    c = _load_at(xp, i - 1, j + 1, H, W)
    d = _load_at(xp, i, j - 1, H, W)
    e = _load_at(xp, i, j, H, W)
    f = _load_at(xp, i, j + 1, H, W)
    g = _load_at(xp, i + 1, j - 1, H, W)
    h = _load_at(xp, i + 1, j, H, W)
    k = _load_at(xp, i + 1, j + 1, H, W)

    oe = own * e
    y0 = y_ptr + plane * 4 * H * W + (2 * i) * (2 * W) + 2 * j
    y1 = y0 + 2 * W
    m = j < W
    tl.store(y0, oe + near * (b + d) + far * a, mask=m)
    tl.store(y0 + 1, oe + near * (b + f) + far * c, mask=m)
    tl.store(y1, oe + near * (h + d) + far * g, mask=m)
    tl.store(y1 + 1, oe + near * (h + f) + far * k, mask=m)


def radial_up2x(x, coef):
    """x (..., H, W) on a GPU -> (..., 2H, 2W).  coef = (far, near, own), float32, on x's device; x float32 or bfloat16."""
    h, w = x.shape[-2], x.shape[-1]
    planes = x.numel() // (h * w)
    x = x.contiguous()
    y = x.new_empty(x.shape[:-2] + (2 * h, 2 * w))
    grid = (planes, h, triton.cdiv(w, _BLOCK))
    with torch.cuda.device(x.device):       # Triton launches on the CURRENT device, not the tensors'
        _up2x_kernel[grid](x, y, coef, h, w, BLOCK=_BLOCK)
    return y


class RadialUpsample2x(nn.Module):
    """(B, C, H, W) -> (B, C, 2H, 2W), each channel independently: see the module docstring.

    ``weight`` = (c, e, m), the corner / edge / centre weights of the radial 3x3 kernel (state-dict key
    ``upscale_conv.weight`` in the keypointer); ``normalized`` divides the kernel by its sum 4c + 4e + m.  The kernel is
    radial by construction (no corner / edge / centre mask parameters)."""

    def __init__(self, normalized=True):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.15, 0.18, 0.28], dtype=torch.float32))   # the checkpoint's replace it
        self.normalized = normalized

    def coefficients(self):
        """(far, near, own) as float32."""
        c, e, m = self.weight.to(torch.float32).unbind()
        coef = torch.stack([c, c + e, c + 2 * e + m])
        if self.normalized:
            coef = coef / (4 * c + 4 * e + m)
        return coef

    def forward(self, x):
        if x.device.type != 'cuda':
            return self.reference(x)
        return radial_up2x(x, self.coefficients().to(x.device))

    def reference(self, x):
        """The repeat_interleave + conv2d pattern this module replaces; used on devices without Triton (CPU).  Equal to
        the kernel up to float rounding (the kernel sums in a different order, and in float32 for bf16 input)."""
        c, e, m = self.weight.to(x.dtype).to(x.device).unbind()
        k = torch.stack([c, e, c, e, m, e, c, e, c]).reshape(1, 1, 3, 3)
        if self.normalized:
            k = k / (4 * c + 4 * e + m)
        y = torch.repeat_interleave(torch.repeat_interleave(x, 2, dim=-2), 2, dim=-1)
        sh = y.shape
        return F.conv2d(y.reshape(-1, 1, sh[-2], sh[-1]), k, padding=1).reshape(sh)
