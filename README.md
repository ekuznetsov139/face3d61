# Face3D61

3D-aware face keypoint detector. 

Given one 256x256 face crop it predicts:
- 61 head keypoints (heatmap peaks) and their visibility;
- the camera direction / roll / scale / offset / distance of the head;
- a deformed 3D head, whose projection gives a second set of 2D positions.

<p align="center">
  <a href="img/ride_frontal.jpg"><img src="img/ride_frontal.jpg" width="32%" alt="Keypoints on a frontal portrait (Sally Ride, 1984, NASA)"></a>
  <a href="img/capone_profile.jpg"><img src="img/capone_profile.jpg" width="32%" alt="Keypoints on a right profile (Al Capone, 1931 mugshot)"></a>
  <a href="img/woman_profile_gray.jpg"><img src="img/woman_profile_gray.jpg" width="32%" alt="Keypoints on a left profile (unidentified woman, c. 1900, Library of Congress)"></a>
</p>

<p align="center">
  <a href="img/turnaround_alphapose_vs_face3d61.mp4"><img src="img/turnaround_alphapose_vs_face3d61.gif" width="768" alt="A head turning through 360 degrees: AlphaPose's head keypoints (left) and Face3D61's (right)"></a>
</p>

Two submodels, with the same inputs and outputs:

| variant | free parameters | checkpoint | compute per face | heatmap accuracy, 4 / 8 px[^acc] | 3D accuracy, 4 / 8 px[^acc] | heatmap accuracy, 8 / 16 px[^acc] | 3D accuracy, 8 / 16 px[^acc] | heatmap error, 90th percentile[^p90] |
|---|---|---|---|---|---|---|---|---|
| `compact` | 228k | 1.7 MB | 1.35 GFLOP | 86.6 % | 77.9 % | 97.5 % | 96.2 % | 5.3 px |
| `high`| 822k | 6.0 MB | 3.15 GFLOP | 88.6 % | 80.7 % | 98.1 % | 96.9 % | 5.0 px |

[^acc]: The share of labelled keypoints that a prediction places within tolerance, in the 256 px crop, on 267 held-out
    faces (mean over 6 augmentation seeds). "4 / 8 px" means 4 px for most keypoints and 8 px for the loosely defined
    ones (jaw, zygomatic, parietal, forehead, skull, hair centre, cheeks); "8 / 16 px" doubles both. Heatmap accuracy
    scores `xy_heatmap`, 3D accuracy scores `xy_3d`.
[^p90]: The heatmap position's distance from its label, over the keypoints with the normal tolerance (same faces and
    seeds).

Only the 'compact' model is being released at this time.

NN.md describes the network.

Needs `torch`, `triton` and `numpy` (Triton for the upsampler on the GPU; on a CPU device the module falls back to the
equivalent repeat_interleave + conv2d, equal up to float rounding). The model was trained on faces with segmentation masks generated using Ultralytics YOLO8m; segmentation masks are recommended but not required.

## Files

- `weights/face_keypointer_compact.pth` - the `compact` checkpoint (`f3d.WEIGHTS["compact"]`).
- `__init__.py` - `load_model`, `predict`, and the input/output contract.
- `checkpoint.py` - the versioned checkpoint format (`save_checkpoint`, `read_checkpoint`).
- `model.py` - the network (`FaceKeypointer(variant)`, the `VARIANTS` table; `base_head()` = the trained mean head).
- `mirror.py` - the mirror-equivariant layers.
- `radial_upsample.py` - `RadialUpsample2x`, the Triton upsample + smoother (forward only).
- `decode.py` - heatmap decoding (`decode_heatmaps`) and the geometric hemisphere-visibility prior.
- `constants.py` - the 61 keypoint names.
- `NN.md` - the network design: layers, widths, parameter and compute budget.
- `demo/` - AlphaPose vs this model on four head crops (`demo/README.md`); needs the `alphapose` package and its
  weights.

## Input

- uint8 **BGR** (OpenCV order), `(256, 256, C)` or `(B, 256, 256, C)`, numpy or torch.
- `C = 4`: the 4th channel is the person mask, 0 / 255. `C = 3`: an all-ones mask is substituted; the model is more
  accurate with a real mask. Keep the real background in BGR (do not grey-flood it).
- For optimal performance, the head should be properly framed and centered (fully inside the box but taking up at least half of its width and height), rolled upright, and (for wide-angle shots near the edge) preferably perspective-corrected. Iterative process may be employed (run the first pass using an estimate of face's location, use its results to reframe the view).

## Output of `predict` (numpy, crop pixels 0..256, x right, y down)

| key | shape | meaning |
|---|---|---|
| `names` | 61 | keypoint names = channel order |
| `xy_heatmap` | (B, 61, 2) | heatmap peak; on the grid x = 0.5 + 2i, y = 1 + 2i with `refine_mode=0` |
| `xy_3d` | (B, 61, 2) | deformed 3D head projected into the crop (defined for hidden points too) |
| `visibility` | (B, 61) | predicted visibility, (0, 1) |
| `hemisphere_visible` | (B, 61) | prior visibility from the model's mean head + predicted cam_dir only |
| `orientation` | (B, 8) | cam_dir (unit, head coords: x left->right, y up, z forward), roll, scale (32 x scale crop px per head unit), offset (2, px), inv_TTL |
| `head_3d` | (B, 61, 3) | the deformed head, head units (canonical frame of the mean head; the deformation may move nose_low etc.) |
| `coeffs` | (B, 11) | raw deformer coefficients (5 PCA, 3 mouth (ELU'd before use), 3 learned) |
| `heatmaps` | 6 x (B, 61, R, R) | only with `return_heatmaps=True`; spatial-softmax maps, R = 4 ... 128 |
| `derived` | {"eye_l": (B, 2), "eye_r": (B, 2)} | eye centres the model does not predict: midpoint of `eye_outer_<side>` and `eye_inner_<side>` in `xy_heatmap` (so after `refine_mode`) |
| `derived_visibility` | {"eye_l": (B,), "eye_r": (B,)} | the smaller of the two corners' `visibility` |

`names` and every 61-row array are the model's keypoints only; the derived points live in their own keys.
`derived_eye_centres(xy, visibility)` is the same computation on any (B, 61, 2) positions.

Optional arguments:
- `refine_mode=2` (the default) refines each peak to the vertex of a parabola through it and its neighbours.
  `refine_mode=1` gives a sub-cell centroid, `refine_mode=0` the grid peak.

The mean head itself is `model.base_head()` ((61, 3), canonical frame). `hemisphere_visible(orientation, names, head,
head_center=None)` takes the head explicitly; `model.hemisphere_head()` gives the (positions, centre) pair `predict`
uses.

## Example

### Easy mode: head already framed and segmented

```python
import cv2
import Face3D61 as f3d

model = f3d.load_model("compact", device="cuda")      # or a checkpoint path; float32 (bf16=True for bfloat16)
face = cv2.imread("crop.png", cv2.IMREAD_UNCHANGED)   # (256, 256, 4) BGRA uint8
out = f3d.predict(model, face)
for name, (x, y), v in zip(out["names"], out["xy_heatmap"][0], out["visibility"][0]):
    print(f"{name:16s} {x:6.1f} {y:6.1f}  vis {v:.2f}")
```

### Intermediate mode: head framed but not segmented

The person mask can come from YOLOv8m-seg run on the crop itself (`pip install ultralytics`):

```python
import cv2
import numpy as np
from ultralytics import YOLO
import Face3D61 as f3d

model = f3d.load_model("compact", device="cuda")
yolo = YOLO("yolov8m-seg.pt")                             # Ultralytics downloads it on first use

face = cv2.imread("crop.png", cv2.IMREAD_COLOR)            # (256, 256, 3) BGR, head already framed
for conf in (0.25, 0.10):                                  # retry once at a lower confidence
    r = yolo(face, classes=[0], conf=conf, retina_masks=True, verbose=False)[0]
    if r.masks is not None and len(r.masks.data):
        masks = (r.masks.data > 0.5).cpu().numpy()         # (N, 256, 256), one per person found
        mask = masks[masks[:, 96:160, 96:160].sum(axis=(1, 2)).argmax()]   # the person at the crop's centre
        face = np.dstack([face, mask.astype(np.uint8) * 255])             # BGRA, alpha = mask 0 / 255
        break
out = f3d.predict(model, face)                             # no person found: an all-ones mask is used
for name, (x, y), v in zip(out["names"], out["xy_heatmap"][0], out["visibility"][0]):
    print(f"{name:16s} {x:6.1f} {y:6.1f}  vis {v:.2f}")
```

If you already run YOLO on the whole frame, cropping its mask with the face works as well. On three test crops, the
mask YOLO found on the crop alone matched the whole-frame one (IoU 0.99), and the keypoints moved by 0.03 px median;
without any mask they moved by 0.6 - 1.6 px.

## Precision

`load_model` defaults to **float32**. `bf16=True` is available; it slightly shifts predictions but does not substantially affect accuracy.

## Versioning

Three version numbers, each with its own job:

- `f3d.__version__` - the package release (`1.0.0`).
- **Architecture version** (`f3d.ARCH_VERSION`, currently 1) - the network definition. It changes whenever a code
  change would alter the parameter set or the outputs of existing weights; the old definition stays buildable
  (`f3d.ARCHITECTURES`, `f3d.build_model(variant, arch_version)`).
- **Checkpoint format version** (`f3d.FORMAT_VERSION`, currently 1) - the layout of the checkpoint file.

A checkpoint is a `torch.save`d dict, loadable with `torch.load(..., weights_only=True)`:

| key | meaning |
|---|---|
| `format` | `"face3d61"` |
| `format_version` | layout of this dict |
| `arch_version` | network definition the weights belong to |
| `variant` | `"compact"`, `"high"`, ... |
| `weights_version` | identifies the trained weights (a retrain of the same variant gets a new one); `"1.0"` for the bundled `compact` |
| `keypoint_names` | output-channel order, checked against `KEYPOINT_NAMES` on load |
| `state_dict` | parameters and buffers (float32) |

`load_model` reads any format up to its own and builds the architecture the checkpoint records. A checkpoint from a
newer format or architecture is refused with a message to upgrade the package, rather than loaded into the wrong network.
Unknown extra keys are ignored. A bare state dict (format 0) is read as architecture 1, with the variant inferred from
the tensor shapes. The loaded model carries `variant`, `arch_version` and `weights_version`.
`f3d.save_checkpoint(model, path, weights_version)` writes the current format.
