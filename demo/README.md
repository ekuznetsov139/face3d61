# Demo: AlphaPose vs the FaceKeypointer

`demo.png` (512 x 1024, no text) compares two keypoint models on four heads:

- one head per row, in `boxes.json` order (`body_0` at the top);
- **left column (x 0-255): AlphaPose**;
- **right column (x 256-511): the FaceKeypointer** (this package, `compact` by default).

Both columns show the same 256 x 256 head crop, with each method's keypoints drawn on its own copy.

## Run

From the package's root directory (paths are resolved relative to the script, so any working directory works):

```bash
python3 demo/run_demo.py [--checkpoint compact|high|PTH] [--ap-config YAML] [--ap-weights PTH] [--out PNG]
```

It prints, per head, how many keypoints each method produced.

Requirements:

- `torch`, `triton`, `numpy`, OpenCV;
- this package (imported from the directory above `demo/`, whatever that directory is called);
- the `alphapose` Python package (its model builder, config loader, box helpers and heatmap decoders);
- AlphaPose's FastPose-DCN Halpe-136 model ("Multi Domain" in AlphaPose's model zoo), not included here (170 MB):

| argument | default |
|---|---|
| `--ap-config` | `$ALPHAPOSE_DIR/configs/halpe_coco_wholebody_136/resnet/256x192_res50_lr1e-3_2x-dcn-combined.yaml` |
| `--ap-weights` | `$ALPHAPOSE_DIR/pretrained_models/multi_domain_fast50_dcn_combined_256x192.pth` |
| `--checkpoint` | `compact`; or `high`, or a checkpoint path |

`ALPHAPOSE_DIR` is an AlphaPose checkout. Without it, pass both paths explicitly.

Files:

| file | role |
|---|---|
| `run_demo.py` | head cutting, drawing, layout; also the whole-frame mode (below) |
| `alphapose_single.py` | the single-box AlphaPose pass |
| `annotate_frames.py` | the same comparison on a centred square of arbitrary frames (below) |
| `links.py` | both link lists (FaceKeypointer, AlphaPose), the AlphaPose side table, line drawing |
| `body_<k>.png`, `boxes.json` | the inputs of the fixed demo |
| `demo.png` | its output |

## Inputs

- `body_<k>.png`: a person crop, BGRA, with the person mask in alpha as 0 / 255.
- `boxes.json`: `{"heads": [{"file", "x0", "y0", "size"}, ...]}`, one square head box per image, in that image's pixels.
  A box may extend past the image; that part is zero-padded (alpha 0).

## The head boxes

There is no face detector in the fixed demo; the boxes are pre-recorded. Each is a square of 4.8 x the face size
around the head centre, the framing the package's input contract asks for. It is axis-aligned and ignores perspective
correction, so it is approximate:

- the head's roll relative to the image is not undone (kept under 15° when the faces were picked);
- the scale is off by about 1/cos of the off-axis angle.

Each box is cut out, zero-padded where it leaves the image, and resized to 256 x 256. BGR uses INTER_AREA when
shrinking and linear otherwise. Alpha is resized linearly and re-thresholded to 0 / 255.

## What is drawn

Each marker is a 3x3 square:

| names | colour (BGR) | centre pixel |
|---|---|---|
| `*_l` | (255, 0, 0) | (0, 0, 255) |
| `*_r` | (0, 0, 255) | (255, 0, 0) |
| all others | (0, 255, 0) | same colour |

Each method shows only some of its keypoints:

- **AlphaPose**: the pose model's raw Halpe-136 output for the head crop. It is one pose pass with a box covering the
  whole crop (`alphapose_single.py`, described below). Drawn: all 68 face landmarks (ids 26-93) with score >= 0.1,
  plus the head body points with score >= 0.2. The body points are nose 0, eyes 1/2, ears 3/4 and head top 17. Nose
  and eyes are also dropped when no face landmark reaches 0.1.
- **FaceKeypointer**: the `xy_heatmap` peaks (refine_mode 2) whose `visibility` exceeds a per-keypoint threshold
  (`emit_vis_threshold` in `run_demo.py`): 0.85 for the keypoints the model most often calls visible when they are
  not (back of the head, `earback`, `chin_base`), 0.2 for cheeks / forehead_l|r / skull_mid_*, and 0.5 otherwise.
  - The eye centres `eye_l` / `eye_r` come from the package's `derived` output: the midpoint of the outer and inner
    corner. One is drawn when both of its corners pass their thresholds.
  - `hemisphere_visible` is not used as a gate. Its count is printed for reference.
  - The 2D / 3D agreement test that the whole-frame mode uses (below) is not applied, so a few confident-but-wrong
    peaks can show.

AlphaPose colours follow the subject's anatomical side. The 68 face landmarks use the iBUG / 300-W layout,
i = id - 26, where "right" is the subject's right:

| side | iBUG indices |
|---|---|
| subject's right (`_r` colour) | jaw 0-7, brow 17-21, nostrils 31-32, eye 36-41, outer lip 48-50 and 58-59, inner lip 60-61 and 67 |
| subject's left (`_l` colour) | jaw 9-16, brow 22-26, nostrils 34-35, eye 42-47, outer lip 52-56, inner lip 63-65 |
| midline (green) | chin 8, nose bridge 27-30, subnasale 33, lip centres 51 / 57 / 62 / 66 |

Of the body points, the eye and ear ids 1 / 3 are left and 2 / 4 are right (COCO). Nose 0 and head top 17 are
midline.

## Links

Both panels join their keypoints with lines, defined in `links.py`.

### FaceKeypointer (`LINKS`, 76 links)

- **Midline profile chain**, open, so `skull_base` is not joined back to `chin_base`: chin_base, chin_low, menton,
  chin_front, chin_dip, lip_bot, lip_bot_inner, lip_top_inner, lip_top, nose_low, nose_tip, nose_bridge, brow_center,
  forehead_center, forehead_top, skull_mid_top, skull_top, hair_center, skull_back, skull_mid_back, skull_base.
- **Per side**, written for `_l` and mirrored to `_r` (midline names unchanged):
  - lip_l to each of lip_bot, lip_bot_inner, lip_top_inner, lip_top;
  - menton - cheeklow_l - jaw_l - earlow_l - earback_l - skull_base;
  - earlow_l - ear_l - earlobe_l - earlow_l (a closed triangle);
  - ear_l - parietal_l;
  - nose_low - nose_l - cheek_l - jaw_l;
  - cheek_l - cheekup_l - nose_side_l - nose_l;
  - nose_bridge - eye_inner_l - eye_outer_l - zygomatic_l - ear_l;
  - brow_center - brow_inner_l - brow_l - brow_outer_l;
  - forehead_top - forehead_l - parietal_l.
- The derived eye centres are not linked. Every endpoint is checked against `KEYPOINT_NAMES` at import, and so is
  the rule that no link joins `_l` to `_r`.

### AlphaPose (`AP_LINKS`, 64 links)

These are AlphaPose's own Halpe-136 skeleton: `l_pair` in the `kp_num == 136` branch of `alphapose/utils/vis.py`
(the same list in `vis_frame_fast` and `vis_frame`), restricted to the points drawn here (head ids 0-4 and 17, face
ids 26-93):

- the "Head" row: 0-1, 0-2, 1-3, 2-4 (nose to eyes, eyes to ears);
- its 60 "Face" pairs, consecutive ids along: jaw 26-42, right brow 43-47, left brow 48-52, nose bridge 53-56,
  lower nose 57-61, right eye 62-67, left eye 68-73, and the lips 74-93.

The list is used verbatim, including what it does not contain:

- the eyes and lips are open chains, not closed loops;
- the outer lip runs straight on into the inner lip (85-86, i.e. iBUG 59-60);
- head top 17 links only to the neck (18), which is not drawn, so it has no link here.

`links.py` asserts at import that the ids are in range and every link joins drawable points. No AlphaPose link joins a
left point directly to a right one (`AP_LR_LINKS` is empty): every chain crosses the midline through a midline point.

### Drawing rules (both lists)

- A link is drawn only when both endpoints are drawn: they passed the thresholds and their markers fit in the panel.
- Lines run between the marker centres (`int()` of the positions); 1 px `cv.LINE_8`, or anti-aliased when thicker.
- Colours match the markers: midline to midline is green (0, 255, 0); any `_l` endpoint gives (255, 0, 0); any
  `_r` endpoint gives (0, 0, 255). A direct left-right link would be green; neither list has one.
- All lines are drawn first, with the markers on top.

## The AlphaPose pass (`alphapose_single.py`)

One pose pass for one box:

1. **Window.** The box maps to the model's 256 x 192 (h x w) input window.
   - A box wider than 192:256 is extended downward only: its top stays at the top of the window, after AlphaPose's
     1.25 scale factor. The model expects a head at the top of a person crop; a centred head-only box makes the face
     scores collapse.
   - Taller boxes use AlphaPose's own symmetric `_box_to_center_scale`.
2. **Sampling.** The window is sampled bilinearly with the border replicated, converted BGR -> RGB, divided by 256,
   and has the channel means (0.406, 0.457, 0.480) subtracted. On the GPU this is a small Triton kernel; on a CPU, a
   torch version of the same math, which differs by 1 grey level on 0.1-0.5 % of values.
3. **Model.** The pose model is built from `--ap-config` / `--ap-weights` with AlphaPose's builder.
4. **Decoding.** Body / foot heatmaps (0-25) go through `heatmap_to_coord_simple`, face / hand (26-135) through
   `heatmap_to_coord_simple_regress`, both against the padded box, so coordinates come back in image pixels. All 136
   points keep their scores.

There is no second, face-specific refinement pass.

## Other frames: `annotate_frames.py`

`annotate_frames.py` runs the same comparison on a centred square of any images:

```bash
python3 demo/annotate_frames.py [IMG ...] [--glob 'DIR/[0-9][0-9][0-9][0-9].png'] \
    --out-pattern 'OUTDIR/{num}_annotated.png' [--crop N] [--panel 512] [--mask auto|use|ignore] \
    [--yolo-mask [--yolo-weights PT] [--yolo-conf 0.25] [--yolo-retry-conf 0.10]]
```

For each image:

1. It takes the centred square of side `--crop` (default: the image's shorter side).
2. It resizes that square to 256 x 256 (INTER_AREA).
3. It runs both models exactly as `run_demo.py` does, reusing its thresholds, side mapping and colours.
4. It writes the square at `--panel` x `--panel`, twice side by side: AlphaPose on the left, FaceKeypointer on the
   right, no text.

Details:

- **Keypoint positions** are mapped from the 256 crop with the pixel-centre convention,
  `(p + 0.5) * panel / 256 - 0.5`.
- **Markers** grow with the panel: a (2r+1) x (2r+1) square with r = round(panel / 256), so 5 x 5 at 512. Left and
  right markers get a single contrasting centre pixel; midline markers have none. A marker is drawn only when the
  whole square fits.
- **Mask:** a 4th channel is used only as the keypointer's mask. With `auto` it is used only when it varies inside
  the crop. A constant alpha is dropped, and the package then substitutes its all-ones mask.
- **`--yolo-mask`:** the keypointer's mask comes from YOLOv8m-seg, the segmentation model the keypointer's training
  masks were made with.
  - It is loaded with `ultralytics` from `--yolo-weights` (default `yolov8m-seg.pt`, which ultralytics downloads on
    first use; or a path).
  - It runs on the full frame, person class only, with full-resolution masks. The confidence threshold is
    `--yolo-conf` 0.25, retried at `--yolo-retry-conf` 0.10 when nobody is found.
  - The chosen person is the one whose mask covers the centre of the square (if several, the one overlapping the
    square most); failing that, the one overlapping the square most.
  - That mask gets the same centre crop and INTER_AREA resize to 256 as the image, is binarised to 0 / 255, and
    becomes the keypointer's 4th channel. It is not used for anything else.
  - When nobody is found, the frame falls back to 3 channels (the package's all-ones mask), with a warning.
  - `--yolo-mask` overrides `--mask`.
- **`--glob`:** adds every matching file, in numeric order. A file whose size changes over `--settle` seconds
  (default 2) or that fails to load is skipped and reported, so a sequence that is still being written can be
  processed safely.
- **Output names:** `{stem}` is the file name without extension; `{num}` is the stem as an integer when it is all
  digits, so `0401` becomes `401`.
- **Printout:** one line per image with:
  - the AlphaPose face landmarks >= 0.1 and head points;
  - the FaceKeypointer emitted count + eye centres;
  - the head turn `atan2(cam_dir.x, cam_dir.z)` in degrees: 0 = frontal, + = camera toward the subject's left,
    +-180 = from behind;
  - a warning when either model finds fewer than 5 points.

  The frames are not curated head crops: the head may be small, off-centre or absent.

## Whole frames: `run_demo.py IMG ...`

Given images, `run_demo.py` finds the people and their heads itself instead of using the pre-recorded boxes (no images
= the fixed demo above):

```bash
python3 demo/run_demo.py frame1.png frame2.png \
    [--mode keypointer|alphapose|both] [--out-dir DIR] [--ap-box body|head] [--yolo-weights PT] [--max-side 2048] \
    [--panel 512] [--labels] [--bf16] [--dump NPZ]
```

It needs `ultralytics` and YOLOv8m-seg weights as well (`--yolo-weights`, default `yolov8m-seg.pt`, downloaded by
ultralytics on first use). Per frame:

1. **People:** every YOLO person mask over 0.2 % of the frame.
2. **Head estimate,** assuming the person is upright:
   - mask cut off by the bottom edge: the head width comes from the mask's top rows (a fixed point that climbs from the
     crown to the head's width and stops before the shoulders), and the head height is 1.25 x the width;
   - mask wholly in frame: the head height is the mask height / 7.
3. **Keypointer,** a small search over crops:
   - 12 upright square crops around the estimate (4 scales x 3 vertical shifts), each with the person's mask as alpha;
   - each crop scored by the agreement between its heatmap peaks and the projection of its predicted 3D head (an
     affine fit, the worst 20 % dropped; the count of keypoints within 8 px, 16 px for the loosely defined ones);
   - the best crop reframed until the projected 3D head sits at the framing of well-framed crops;
   - a face reported at >= 10 agreeing keypoints.
4. **Drawing:** on the frame, scaled to `--max-side`: mask outlines, head squares, keypoints and links.

`--mode alphapose` draws AlphaPose's head points instead. Its box is the person's mask box by default, or the head
square with `--ap-box head`. `--mode both` writes the largest person's head side by side, AlphaPose left and the
keypointer right, in the fixed demo's layout. `--labels` writes
"Alphapose" / "Face3D61" in white in the panels' top-left corners. `--bf16` runs the keypointer in bfloat16; `--dump` saves each person's
final crop and keypointer outputs to an `.npz`.

Outputs go to `<out-dir>/<stem>_<mode>.png`; the default directory is `demo/out`. The script's docstring gives every
constant.

## Notes

- AlphaPose is designed for body boxes at full resolution. In the fixed demo its input is a 256 x 256 head-only crop,
  padded below to its 256 x 192 input; in the whole-frame mode it gets the person's box by default.
- For three-quarter views, nose_tip lies outside the inner eye corners horizontally. That is expected for a turned
  face, not an error.
