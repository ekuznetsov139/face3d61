"""Face3D61: 61 head keypoints, their visibility and a 3D head from one face crop.  Needs torch, triton, numpy.

Two submodels, same inputs and outputs: "compact" (228k free parameters) and "high" (822k; more accurate).
See README.md for their accuracy and NN.md for the network design.

Input contract
--------------
* A 256 x 256 face crop, uint8, channel order **BGR** (as OpenCV reads / produces images), as (256, 256, C) for one
  face or (B, 256, 256, C) for a batch; numpy array or torch tensor.
* C = 4: the 4th channel is the person's mask, 0 (background) / 255 (person).  C = 3: an all-ones mask is used (the
  model was trained with real masks and is more accurate with one).  The background must NOT be grey-flooded: the
  network was trained on crops whose BGR keeps the real background, with the silhouette only in the alpha channel.
* Framing, as in training: a square about 4.8 face sizes on a side centred on the head, rolled so the face is upright,
  perspective-corrected toward the head (for wide-angle shots away from the image centre), brightness equalised over
  the masked foreground.  Faces framed much tighter or looser than that degrade the predictions.

Output (``predict``) -- all numpy, one row per face, crop pixel coordinates (0..256, x right, y down)
------------------------------------------------------------------------------------------------------
``names`` (61 keypoint names, the channel order), ``xy_heatmap`` (B, 61, 2) decoded heatmap peaks (on the 2-px grid
x = 0.5 + 2i, y = 1 + 2i unless refine_mode > 0), ``xy_3d`` (B, 61, 2) the network's deformed 3D head projected into
the crop (defined even for hidden points), ``visibility`` (B, 61) predicted visibility in (0, 1), ``hemisphere_visible``
(B, 61) a geometric prior from the model's trained mean head and the predicted camera direction only, ``orientation``
(B, 8) = cam_dir (unit 3-vector in head coordinates: x left->right, y up, z forward), residual roll (rad), scale (crop
px = 32 * scale per head unit), offset (2, px), inv_TTL (1 / camera distance in head units), ``head_3d`` (B, 61, 3) the
deformed head in head units, ``coeffs`` (B, 11) its raw deformer coefficients; with ``return_heatmaps=True`` also
``heatmaps`` (6 levels).  Two points the model does not predict are derived from ``xy_heatmap`` (so after
``refine_mode``): ``derived`` = {"eye_l": (B, 2), "eye_r": (B, 2)}, each eye centre the midpoint of eye_outer_<side>
and eye_inner_<side>, and ``derived_visibility`` = {"eye_l": (B,), "eye_r": (B,)}, the smaller of the two corners'
``visibility``.  ``names`` and every (B, 61, ...) array stay the 61 model keypoints.

Versions
--------
``__version__`` is the package's version.  Checkpoints carry their own format version and the network's architecture
version (see checkpoint.py); ``load_model`` builds whatever architecture a checkpoint records, and refuses one newer
than this package knows.

Example::

    import cv2
    import Face3D61 as f3d
    model = f3d.load_model("compact")                         # or a checkpoint path
    face = cv2.imread("crop.png", cv2.IMREAD_UNCHANGED)       # (256, 256, 4) BGRA uint8
    out = f3d.predict(model, face)
    for name, (x, y), v in zip(out["names"], out["xy_heatmap"][0], out["visibility"][0]):
        print(name, x, y, v)
"""
import os

import numpy as np
import torch

from .checkpoint import FORMAT_VERSION, read_checkpoint, save_checkpoint
from .constants import KEYPOINT_NAMES
from .decode import decode_heatmaps, hemisphere_visible, hemisphere_visible_one
from .model import ARCH_VERSION, ARCHITECTURES, VARIANTS, FaceKeypointer, build_model
from .radial_upsample import RadialUpsample2x

__version__ = "1.0.0"

__all__ = ["load_model", "predict", "derived_eye_centres", "save_checkpoint", "read_checkpoint", "build_model",
           "FaceKeypointer", "decode_heatmaps", "hemisphere_visible", "hemisphere_visible_one", "RadialUpsample2x",
           "KEYPOINT_NAMES", "VARIANTS", "WEIGHTS", "ARCH_VERSION", "ARCHITECTURES", "FORMAT_VERSION", "__version__"]

_HERE = os.path.dirname(os.path.abspath(__file__))
# The bundled checkpoints, by variant (only the ones present in weights/ are shipped).
WEIGHTS = {v: os.path.join(_HERE, "weights", f"face_keypointer_{v}.pth") for v in VARIANTS}


def load_model(path_or_variant="compact", device="cuda", bf16=False, variant=None):
    """Build the network a checkpoint records and load its weights strictly.

    path_or_variant: a variant name ("compact", "high") for the bundled weights, WEIGHTS[...], or a checkpoint path.
    Any checkpoint format up to FORMAT_VERSION loads; a bare state dict (format 0) is taken as architecture version 1,
    its variant inferred from the tensor shapes.  ``variant``, if given, must agree with the checkpoint's.
    bf16=False (default) runs in float32.  bf16=True casts the weights to bfloat16 and runs the network in it; it moves
    some keypoints by a grid cell (see README).  The returned model carries ``variant``, ``arch_version`` and
    ``weights_version`` (None for a format-0 file), and is frozen (FaceKeypointer.freeze): its mirror layers' projected
    weights are computed once; call ``model.unfreeze()`` (or ``train()``) before changing its parameters."""
    if path_or_variant in VARIANTS:
        path = WEIGHTS[path_or_variant]
        if not os.path.exists(path):
            shipped = sorted(v for v in VARIANTS if os.path.exists(WEIGHTS[v]))
            raise FileNotFoundError(f"no bundled weights for variant {path_or_variant!r} ({path}); this package "
                                    f"ships {shipped}")
        variant = variant or path_or_variant
    else:
        path = path_or_variant
    state, info = read_checkpoint(path)
    if variant is not None and variant != info["variant"]:
        raise ValueError(f"{path}: checkpoint is variant {info['variant']!r}, not {variant!r}")
    model = build_model(info["variant"], info["arch_version"])
    model.load_state_dict(state, strict=True)
    model.weights_version = info["weights_version"]
    model = model.to(device).eval()
    if bf16:
        model = model.to(torch.bfloat16)
    model.use_bf16 = bool(bf16)
    return model.freeze()          # projected weights computed once (bit-identical outputs; see FaceKeypointer.freeze)


def _as_batch(faces, device):
    t = torch.as_tensor(np.ascontiguousarray(faces)) if isinstance(faces, np.ndarray) else faces
    if t.dim() == 3:
        t = t[None]
    if t.dim() != 4 or tuple(t.shape[1:3]) != (256, 256) or t.shape[3] not in (3, 4):
        raise ValueError(f"faces must be (256, 256, C) or (B, 256, 256, C) with C = 3 or 4, got {tuple(t.shape)}")
    return t.to(device)


@torch.no_grad()
def predict(model, faces, refine_mode=2, batch_size=64, return_heatmaps=False):
    """Run the keypointer on one face or a batch.  See the module docstring for the input contract and outputs.

    refine_mode: 2 (default) = parabolic sub-cell vertex, 0 = integer peak,
        1 = sub-cell centroid (see decode_heatmaps).
    Faces are processed in chunks of batch_size."""
    device = next(model.parameters()).device
    x = _as_batch(faces, device)
    B = x.shape[0]
    res = {k: [] for k in ("xy_heatmap", "xy_3d", "visibility", "orientation", "head_3d", "coeffs", "heatmaps")}
    for s in range(0, B, batch_size):
        out = model(x[s:s + batch_size])
        hm = [h.to(torch.float32) for h in out["heatmaps"]]
        xy = decode_heatmaps(hm, refine_mode=refine_mode, origin=model.xy_origin)
        res["xy_heatmap"].append(xy.to(torch.float32).cpu().numpy())
        for k in ("xy_3d", "visibility", "orientation", "head_3d", "coeffs"):
            res[k].append(out[k].to(torch.float32).cpu().numpy())
        if return_heatmaps:
            res["heatmaps"].append([h.cpu().numpy() for h in hm])
    result = {k: np.concatenate(v, axis=0) for k, v in res.items() if k != "heatmaps"}
    result["names"] = list(KEYPOINT_NAMES)
    head, center = model.hemisphere_head()
    result["hemisphere_visible"] = hemisphere_visible(result["orientation"], KEYPOINT_NAMES, head, center)
    result["derived"], result["derived_visibility"] = derived_eye_centres(result["xy_heatmap"], result["visibility"])
    if return_heatmaps:
        result["heatmaps"] = [np.concatenate([c[l] for c in res["heatmaps"]], axis=0) for l in range(6)]
    return result


def derived_eye_centres(xy, visibility):
    """eye_l / eye_r, which the model does not predict: the midpoint of eye_outer_<s> and eye_inner_<s>, with
    visibility = the smaller of the two corners'.  xy (B, 61, 2), visibility (B, 61) -> ({name: (B, 2)}, {name: (B,)})."""
    pos, vis = {}, {}
    for s in ("l", "r"):
        o, i = KEYPOINT_NAMES.index(f"eye_outer_{s}"), KEYPOINT_NAMES.index(f"eye_inner_{s}")
        pos[f"eye_{s}"] = 0.5 * (xy[:, o] + xy[:, i])
        vis[f"eye_{s}"] = np.minimum(visibility[:, o], visibility[:, i])
    return pos, vis
