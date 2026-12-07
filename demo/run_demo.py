#!/usr/bin/env python3
"""Face keypoints on whole frames: YOLO person masks -> a head estimate per mask -> the FaceKeypointer ("compact" or
"high") with a small search over crops -> keypoints drawn on the frame.  AlphaPose can take the keypointer's place, or
both can run side by side.

    python3 demo/run_demo.py IMG [IMG ...] [--mode keypointer|alphapose|both] [--out-dir DIR]
        [--checkpoint compact|high|PATH] [--yolo-weights PT] [--ap-config YAML] [--ap-weights PTH]
        [--ap-box body|head] [--max-side 2048] [--panel 512] [--labels] [--bf16] [--dump NPZ]

With no IMG it runs the fixed demo instead (the four pre-recorded head boxes of boxes.json -> demo.png, 512 x 1024,
AlphaPose left, FaceKeypointer right; see fixed_demo and demo/README.md).

Needs torch, triton, numpy, OpenCV, ultralytics (YOLOv8m-seg, the segmentation model the keypointer's training masks
came from; --yolo-weights, fetched by ultralytics when given by name) and, for --mode alphapose / both and the fixed
demo, the `alphapose` package plus its config and weights (--ap-config / --ap-weights, or $ALPHAPOSE_DIR: an AlphaPose
checkout with the weights in pretrained_models/).

Per frame:
  1. YOLO (person class, full-resolution masks, conf 0.25, retried once at 0.10 when nobody is found).  Masks under
     MIN_MASK_AREA of the frame are skipped.
  2. Head estimate per mask, assuming an upright person (estimate_head):
     - mask cut off by the frame's bottom edge (within 1 % of the height): the head width w is the fixed point of
       w = 75th percentile of the mask's row widths over its top 1.25 w rows (started from the widest of the top 3 %
       of rows, so it climbs to the head and stops before the shoulders); head height 1.25 w;
     - mask wholly inside the frame: head height = mask height / 7 (a standing adult);
     - centre: x = mean x of the mask's pixels in the head rows, y = top of the mask + half the head height.
  3. Keypointer (bootstrap_head):
     - square, axis-aligned crops (upright: no roll), side L0 = head height x 256 / 200, at scales x 0.7 / 1.0 / 1.4 /
       2.0 and centre shifts of -0.15 / 0 / +0.15 L0 vertically: 12 crops, one batch.  Each crop is the frame's real
       BGR (zero-padded past the edges, INTER_AREA to 256) with that person's YOLO mask as the 4th channel (0 / 255);
     - each crop is scored by its 2D / 3D agreement (gate): of the keypoints over their per-keypoint emit threshold,
       fit an affine map from the predicted 3D head's projection (xy_3d) to the heatmap peaks (xy_heatmap), drop the
       worst 20 % and refit when there are >= 5, and count the keypoints within AGREE_TOL px (2 x for the
       loosely-defined set: jaw, zygomatic, parietal, forehead, skull, hair, cheek) of the fit.  Score = that count;
     - from the best crop, reframe up to REFRAME_ITERS times so the bounding box of the 61 projected 3D points has
       its centre at crop (128, 130) and its longer side 200 px (the medians of well-framed evaluation crops), then
       score the converged crop; the converged one is kept unless it scores lower than the grid's best;
     - a face is reported when the score reaches MIN_KPS (10).  Drawn: the agreeing emitted keypoints (xy_heatmap,
       refine_mode 2) and the package's derived eye centres where both corners agree.
  4. AlphaPose (--mode alphapose / both): the raw Halpe-136 head points of one single-box pass (alphapose_single.py),
     with the thresholds of head_points.  The box is the person's mask box (--ap-box body, default: AlphaPose's
     intended input, a person box), or the head square (--ap-box head: the keypointer's final crop in 'both', the
     head estimate's crop in 'alphapose'; resized to 256 x 256 as the fixed demo does).

Outputs (in --out-dir, default demo/out):
  --mode keypointer   <stem>_keypointer.png: the frame (scaled to --max-side), each person's mask outline (grey),
                      head crop (white when a face was found, dark grey when not), keypoints and links.
  --mode alphapose    <stem>_alphapose.png: the same with AlphaPose's head points and its own links.
  --mode both         <stem>_both.png: the LARGEST mask's head, as the fixed demo: AlphaPose left, FaceKeypointer
                      right, each 2 x --panel wide in total, the crop = the keypointer's final head square.
                      --labels writes "Alphapose" / "Face3D61" in white in the panels' top-left corners.
Marker colours and links as the fixed demo (BGR (255, 0, 0) subject's left, (0, 0, 255) right, (0, 255, 0) midline;
links.py), markers and lines scaled with the head's size on the output.

The fixed demo (no IMG; fixed_demo):

Inputs: body_<k>.png (BGRA, alpha = person mask 0/255) and boxes.json ({"heads": [{"file", "x0", "y0", "size"}]}, a
square head box per image, in its pixels).  Output: demo.png, 512 x 1024, no text: one head per row (boxes.json
order), AlphaPose on the left, the FaceKeypointer on the right.

Markers: a 3x3 square, BGR (255, 0, 0) for *_l names with a (0, 0, 255) centre pixel, (0, 0, 255) for *_r with a
(255, 0, 0) centre, (0, 255, 0) for the rest; drawn only where 1 <= x, y < 255, at int() of the position.

Both panels' keypoints are also joined by 1 px lines (links.py: LINKS for FaceKeypointer, AP_LINKS = AlphaPose's own
Halpe-136 head + face pairs; drawing rules there), drawn before the markers.

Which keypoints are drawn:
  AlphaPose       the pose model's raw Halpe-136 output on the crop, one pass, box = the whole crop
                  (alphapose_single.py): all 68 face landmarks (ids 26..93) with score >= 0.1 and the head body
                  points (nose 0, eyes 1 / 2, ears 3 / 4, head top 17) with score >= 0.2, nose / eyes dropped when
                  no face landmark reaches 0.1.  Coloured by the subject's anatomical side (links.AP_SIDE).
  FaceKeypointer  xy_heatmap (refine_mode 2) where visibility > the per-keypoint emit threshold (emit_vis_threshold):
                  0.85 for the keypoints most often predicted visible when they are not, 0.2 for cheeks /
                  forehead_l|r / skull_mid_*, 0.5 otherwise; plus the package's derived eye centres eye_l / eye_r
                  where both corners pass.  hemisphere_visible is NOT a gate (it discards too many confidently
                  predicted keypoints); its count is printed for reference.  The 2D / 3D agreement test of frame mode
                  (gate) is not applied here, so a few confident-but-wrong peaks can show.
"""
import argparse
import importlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)                           # the package: the directory above demo/, under any name
if os.path.dirname(PKG_DIR) not in sys.path:
    sys.path.insert(1, os.path.dirname(PKG_DIR))
DEFAULT_CKPT = "compact"                                  # a variant name (bundled weights) or a checkpoint path
# AlphaPose's FastPose-DCN Halpe-136 model ("Multi Domain" in AlphaPose's model zoo), at its place in an AlphaPose
# checkout named by $ALPHAPOSE_DIR; without it, --ap-config / --ap-weights must be given.
_AP_DIR = os.environ.get("ALPHAPOSE_DIR")
DEFAULT_AP_CONFIG = _AP_DIR and os.path.join(
    _AP_DIR, "configs/halpe_coco_wholebody_136/resnet/256x192_res50_lr1e-3_2x-dcn-combined.yaml")
DEFAULT_AP_WEIGHTS = _AP_DIR and os.path.join(_AP_DIR, "pretrained_models/multi_domain_fast50_dcn_combined_256x192.pth")


import cv2 as cv                                              # noqa: E402
import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402

sk = importlib.import_module(os.path.basename(PKG_DIR))      # the package (load_model, predict, KEYPOINT_NAMES)
import alphapose_single                                       # noqa: E402  (this directory, sys.path[0])
import links                                                  # noqa: E402  (FaceKeypointer link list + drawing)

S = 256

# Per-keypoint visibility thresholds for drawing a FaceKeypointer keypoint: strict for the keypoints the model most
# often calls visible when they are not, lenient for those it tends to under-call.
_EMIT_OFFENDERS = frozenset(['earback_l', 'earback_r', 'skull_back', 'skull_base', 'skull_mid_back', 'hair_center',
                             'chin_base'])
_KP_LOW_THRESH = frozenset(('forehead_l', 'forehead_r', 'skull_mid_top', 'skull_mid_back'))


def emit_vis_threshold(name):
    if name in _EMIT_OFFENDERS:
        return 0.85
    if 'cheek' in name or name in _KP_LOW_THRESH:
        return 0.2
    return 0.5


# Marker colours (BGR): subject's left, right, midline; and the contrasting centre pixel of left / right markers.
COL_L, COL_R, COL_M = (255, 0, 0), (0, 0, 255), (0, 255, 0)
INV_L, INV_R = (0, 0, 255), (255, 0, 0)


def draw_kps(disp, kps):
    """kps: {name: (x, y)} in crop pixels.  Returns the number of markers drawn."""
    n = 0
    for name, (x, y) in kps.items():
        x_, y_ = int(x), int(y)
        if not (1 <= x_ < S - 1 and 1 <= y_ < S - 1):
            continue
        n += 1
        if name.endswith('_l'):
            disp[y_ - 1:y_ + 2, x_ - 1:x_ + 2] = COL_L
            disp[y_, x_] = INV_L
        elif name.endswith('_r'):
            disp[y_ - 1:y_ + 2, x_ - 1:x_ + 2] = COL_R
            disp[y_, x_] = INV_R
        else:
            disp[y_ - 1:y_ + 2, x_ - 1:x_ + 2] = COL_M
    return n


def cut_head(body, box):
    """Square box (x0, y0, size) out of a BGRA crop, zero-padded where it leaves the crop, resized to 256x256.
    Alpha comes back 0 / 255."""
    x0, y0, size = box["x0"], box["y0"], box["size"]
    h, w = body.shape[:2]
    out = np.zeros((size, size, 4), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + size), min(h, y0 + size)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = body[sy0:sy1, sx0:sx1]
    interp = cv.INTER_AREA if size > S else cv.INTER_LINEAR
    bgr = cv.resize(np.ascontiguousarray(out[..., :3]), (S, S), interpolation=interp)
    a = cv.resize(np.ascontiguousarray(out[..., 3]), (S, S), interpolation=cv.INTER_LINEAR)
    return np.dstack([bgr, np.where(a > 127, 255, 0).astype(np.uint8)])


# Anatomical side of each drawn AlphaPose id (links.py, shared with the AlphaPose link list).
AP_SIDE, AP_FACE = links.AP_SIDE, links.AP_FACE
# AlphaPose score thresholds: face landmarks (ids 26..93), body head points (ids < 26).
AP_FACE_THRESH, AP_BODY_THRESH = 0.1, 0.2



def load_alphapose(args):
    """The AlphaPose pose model from --ap-config / --ap-weights, with a clear error when they are missing."""
    if not (args.ap_config and args.ap_weights):
        sys.exit("AlphaPose needs --ap-config and --ap-weights, or ALPHAPOSE_DIR=<AlphaPose checkout> (config under "
                 "configs/halpe_coco_wholebody_136/resnet/, weights in pretrained_models/)")
    for what, path in (("config", args.ap_config), ("weights", args.ap_weights)):
        if not os.path.isfile(path):
            sys.exit(f"AlphaPose {what} not found: {path}")
    return alphapose_single.load_pose_model(args.ap_config, args.ap_weights)


def head_points(coords, scores):
    """{id: (x, y, score)} for the head points above threshold; nose / eyes are dropped when no face landmark reaches
    0.1 (no face seen)."""
    out = {}
    for k in AP_SIDE:
        if scores[k] >= (AP_FACE_THRESH if k >= 26 else AP_BODY_THRESH):
            out[k] = (float(coords[k][0]), float(coords[k][1]), float(scores[k]))
    if max(scores[k] for k in AP_FACE) < 0.1:
        for k in (0, 1, 2):
            out.pop(k, None)
    return out


# --- Whole frames: YOLO masks -> head estimate -> keypointer crop search / AlphaPose ----------------------------------

DEFAULT_YOLO_WEIGHTS = "yolov8m-seg.pt"       # a path, or a name ultralytics downloads on first use
YOLO_CONF, YOLO_RETRY_CONF = 0.25, 0.10      # ultralytics' default; a lower retry when nobody is found
MIN_MASK_AREA = 0.002                         # of the frame; smaller people are skipped
MIN_HEAD_PX = 24                              # estimated head heights under this are skipped
BOTTOM_EDGE = 0.01                            # a mask ending within this fraction of the frame height is cut off
HEAD_H_OVER_W = 1.25                          # head height / width
BODY_OVER_HEAD = 7.0                          # standing height / head height (adult)
TARGET_C, TARGET_SPAN = (128.0, 130.0), 200.0  # framing of the 61 projected 3D points (well-framed crops)
GRID_SCALES = (0.7, 1.0, 1.4, 2.0)
GRID_SHIFTS = (-0.15, 0.0, 0.15)              # x L0, vertical (+ = down)
REFRAME_ITERS = 4
MIN_KPS = 10                                  # agreeing keypoints needed to report a face
AGREE_TOL = 8.0                               # crop px; 2 x for HIGH_TOL
HIGH_TOL = ("jaw", "zygomatic", "parietal", "forehead", "skull", "hair", "cheek")
GREY, WHITE, DARK = (128, 128, 128), (255, 255, 255), (70, 70, 70)


def yolo_people(yolo, bgr):
    """[{mask (H, W) bool, conf, area, bbox (x0, y0, x1, y1)}], largest first, and the confidence used."""
    for conf in (YOLO_CONF, YOLO_RETRY_CONF):
        res = yolo(bgr, classes=[0], conf=conf, retina_masks=True, verbose=False)
        if res and res[0].masks is not None and len(res[0].masks.data):
            break
    else:
        return [], None
    masks = (res[0].masks.data > 0.5).cpu().numpy()
    confs = res[0].boxes.conf.float().cpu().numpy()
    h, w = bgr.shape[:2]
    people = []
    for m, c in zip(masks, confs):
        ys, xs = np.nonzero(m)
        if len(ys) < MIN_MASK_AREA * h * w:
            continue
        people.append(dict(mask=m, conf=float(c), area=len(ys),
                           bbox=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)))
    people.sort(key=lambda p: -p["area"])
    return people, conf


def estimate_head(person, frame_h):
    """(cx, cy, head_height, how) for an upright person, from the mask alone (see the module docstring)."""
    x0, y0, x1, y1 = person["bbox"]
    rows = person["mask"][y0:y1, x0:x1]
    occupied = rows.any(1)
    left = rows.argmax(1)
    right = rows.shape[1] - rows[:, ::-1].argmax(1)
    width = np.where(occupied, right - left, 0).astype(np.float64)
    if y1 >= frame_h * (1 - BOTTOM_EDGE):
        wd = max(8.0, float(width[:max(1, int(0.03 * (y1 - y0)))].max()))
        for _ in range(40):
            band = max(2, int(round(HEAD_H_OVER_W * wd)))
            new = float(np.percentile(width[:band], 75))
            done = abs(new - wd) < 0.01 * wd
            wd = new
            if done:
                break
        head_h, how = HEAD_H_OVER_W * wd, "cut off at the bottom: head width from the mask's top rows"
    else:
        head_h, how = (y1 - y0) / BODY_OVER_HEAD, "whole person in frame: mask height / 7"
    band = rows[:max(1, int(round(head_h)))]
    xs = np.nonzero(band)[1]
    cx = x0 + (float(xs.mean()) + 0.5 if len(xs) else 0.5 * (x1 - x0))
    return cx, y0 + 0.5 * head_h, head_h, how


def crop_square(bgr, mask, cx, cy, side):
    """Axis-aligned square of `side` px centred at (cx, cy): real BGR (zero past the frame), INTER_AREA to 256, the
    mask as alpha 0 / 255.  Returns (crop (256, 256, 4) uint8, geom (x0, y0, side))."""
    side = max(8, int(round(side)))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    h, w = bgr.shape[:2]
    out = np.zeros((side, side, 4), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + side), min(h, y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0, :3] = bgr[sy0:sy1, sx0:sx1]
        if mask is not None:
            out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0, 3] = mask[sy0:sy1, sx0:sx1] * np.uint8(255)
    interp = cv.INTER_AREA if side > S else cv.INTER_LINEAR
    c = cv.resize(np.ascontiguousarray(out[..., :3]), (S, S), interpolation=interp)
    a = cv.resize(np.ascontiguousarray(out[..., 3]), (S, S), interpolation=cv.INTER_LINEAR)
    return np.dstack([c, np.where(a > 127, 255, 0).astype(np.uint8)]), (x0, y0, side)


def crop_to_frame(xy, geom):
    """Crop pixel (0..256, pixel-centre convention) -> frame pixel."""
    x0, y0, side = geom
    s = side / S
    return np.stack([x0 + (xy[..., 0] + 0.5) * s - 0.5, y0 + (xy[..., 1] + 0.5) * s - 0.5], -1)


def gate(out, k, thr):
    """2D / 3D agreement on one predict() row: emitted keypoints (visibility over their threshold) whose heatmap peak
    agrees with an affine fit of the 3D head's projection.  Returns (agree (61,) bool, count)."""
    names = out["names"]
    xy, p3 = out["xy_heatmap"][k].astype(np.float64), out["xy_3d"][k].astype(np.float64)
    emit = out["visibility"][k] > thr
    idx = np.nonzero(emit)[0]
    agree = np.zeros(len(names), bool)
    if len(idx) < 3:
        return agree, 0
    A = np.c_[p3[idx], np.ones(len(idx))]
    M = np.linalg.lstsq(A, xy[idx], rcond=None)[0]
    res = np.linalg.norm(A @ M - xy[idx], axis=1)
    if len(idx) >= 5:
        keep = res <= np.percentile(res, 80)
        M = np.linalg.lstsq(A[keep], xy[idx][keep], rcond=None)[0]
        res = np.linalg.norm(A @ M - xy[idx], axis=1)
    tol = np.array([2 * AGREE_TOL if any(t in names[j] for t in HIGH_TOL) else AGREE_TOL for j in idx])
    agree[idx] = res <= tol
    return agree, int(agree.sum())


def bootstrap_head(model, bgr, person, head, thr):
    """The keypointer on one person (module docstring, step 3).  Returns a dict: geom (final crop), crop, out / k
    (its predict() row), agree, score, found, tried (number of crops run)."""
    cx, cy, head_h, _ = head
    L0 = head_h * S / TARGET_SPAN
    crops, geoms = [], []
    for sh in GRID_SHIFTS:
        for sc in GRID_SCALES:
            c, g = crop_square(bgr, person["mask"], cx, cy + sh * L0, sc * L0)
            crops.append(c)
            geoms.append(g)
    out = sk.predict(model, np.stack(crops))
    scores = [gate(out, k, thr)[1] for k in range(len(crops))]
    kb = int(np.argmax(scores))
    best = dict(geom=geoms[kb], crop=crops[kb], out=out, k=kb, score=scores[kb])
    tried = len(crops)

    # Reframe from the best grid crop: bbox of the 61 projected 3D points -> centre (128, 130), longer side 200.
    cur_out, cur_k, cur_geom = out, kb, geoms[kb]
    conv = None
    for _ in range(REFRAME_ITERS):
        p3 = cur_out["xy_3d"][cur_k]
        lo, hi = p3.min(0), p3.max(0)
        span = float((hi - lo).max())
        x0, y0, side = cur_geom
        f = side / S
        bc = np.array([x0 + 0.5 * (lo[0] + hi[0]) * f, y0 + 0.5 * (lo[1] + hi[1]) * f])
        factor = float(np.clip(span / TARGET_SPAN, 0.5, 2.0))
        new_side = side * factor
        ncx = bc[0] - (TARGET_C[0] - S / 2) * new_side / S
        ncy = bc[1] - (TARGET_C[1] - S / 2) * new_side / S
        c, g = crop_square(bgr, person["mask"], ncx, ncy, new_side)
        moved = np.hypot(ncx - (x0 + side / 2), ncy - (y0 + side / 2))
        cur_out, cur_k, cur_geom = sk.predict(model, c[None]), 0, g
        conv = dict(geom=g, crop=c, out=cur_out, k=0)
        tried += 1
        if abs(factor - 1) < 0.05 and moved < 0.02 * side:
            break
    if conv is not None:
        conv["score"] = gate(conv["out"], 0, thr)[1]
        if conv["score"] >= best["score"]:
            best = conv
    best["agree"] = gate(best["out"], best["k"], thr)[0]
    best["found"] = best["score"] >= MIN_KPS
    best["tried"] = tried
    return best


def fk_frame_points(res):
    """{name: frame (x, y)}: the agreeing emitted keypoints, plus the derived eye centres where both corners agree."""
    out, k, agree, geom = res["out"], res["k"], res["agree"], res["geom"]
    names = out["names"]
    xy = crop_to_frame(out["xy_heatmap"][k], geom)
    pts = {n: xy[j] for j, n in enumerate(names) if agree[j]}
    for s_ in ("l", "r"):
        if all(agree[names.index(f"eye_{c}_{s_}")] for c in ("outer", "inner")):
            pts[f"eye_{s_}"] = crop_to_frame(out["derived"][f"eye_{s_}"][k], geom)
    return pts


def ap_frame_points(pm, bgr, person, head_geom, ap_box):
    """AlphaPose's head points for one person, in frame pixels: {halpe<id>_<side>: (x, y)} (run_demo's naming)."""
    if ap_box == "body":
        coords, scores = alphapose_single.pose_single_box(pm, bgr, person["bbox"])
    else:                                          # the head square, resized to 256 as the fixed demo does
        x0, y0, side = head_geom
        crop, _ = crop_square(bgr, None, x0 + side / 2, y0 + side / 2, side)
        coords, scores = alphapose_single.pose_single_box(pm, np.ascontiguousarray(crop[..., :3]))
        coords = crop_to_frame(np.asarray(coords, np.float64), head_geom)
    raw = head_points(coords, scores)
    return {f"halpe{i}_{AP_SIDE[i]}": np.array(v[:2]) for i, v in raw.items()}, raw


def draw_markers(disp, kps, r):
    """kps: {name: (x, y)} in disp pixels; *_l / *_r / other -> side colour, (2r+1)^2 squares, a contrasting centre
    pixel for l / r (draw_kps' style, scaled).  Returns the number drawn."""
    h, w = disp.shape[:2]
    n = 0
    for name, (x, y) in kps.items():
        x_, y_ = int(x), int(y)
        if not (r <= x_ < w - r and r <= y_ < h - r):
            continue
        n += 1
        sq = disp[y_ - r:y_ + r + 1, x_ - r:x_ + r + 1]
        if name.endswith('_l'):
            sq[:] = COL_L
            disp[y_, x_] = INV_L
        elif name.endswith('_r'):
            sq[:] = COL_R
            disp[y_, x_] = INV_R
        else:
            sq[:] = COL_M
    return n


def draw_points(disp, pts, scale, head_px, link_list):
    """pts in frame pixels -> disp (frame x scale), links first, markers on top, sizes from the head's disp size."""
    r = max(1, int(round(head_px / 220)))
    t = max(1, int(round(head_px / 300)))
    d = {n: ((p[0] + 0.5) * scale - 0.5, (p[1] + 0.5) * scale - 0.5) for n, p in pts.items()}
    h, w = disp.shape[:2]
    inb = lambda x, y: r <= x < w - r and r <= y < h - r                 # noqa: E731  (draw_markers' rule)
    nl = links.draw_links(disp, d, inb, COL_L, COL_R, COL_M, link_list, thickness=t)
    return draw_markers(disp, d, r), len(nl)


def annotate_frame(bgr, people, scale, draw):
    """The frame scaled by `scale`, mask outlines, head squares, and whatever draw(disp, i, person) adds."""
    disp = cv.resize(bgr, (int(round(bgr.shape[1] * scale)), int(round(bgr.shape[0] * scale))),
                     interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)
    lw = max(1, int(round(max(disp.shape[:2]) / 1000)))
    for p in people:
        m = cv.resize(p["mask"].astype(np.uint8), (disp.shape[1], disp.shape[0]), interpolation=cv.INTER_NEAREST)
        cs, _ = cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(disp, cs, -1, GREY, lw, cv.LINE_AA)
    for i, p in enumerate(people):
        x0, y0, side = p["geom"]
        a = (int(round(x0 * scale)), int(round(y0 * scale)))
        b = (int(round((x0 + side) * scale)), int(round((y0 + side) * scale)))
        cv.rectangle(disp, a, b, WHITE if p.get("found", True) else DARK, lw, cv.LINE_AA)
        draw(disp, i, p)
    return disp


def side_by_side(bgr, geom, ap_pts, fk_pts, panel):
    """The fixed demo's layout for one head: the square `geom` at panel x panel, AlphaPose left, keypointer right."""
    x0, y0, side = geom
    big = np.zeros((side, side, 3), np.uint8)
    h, w = bgr.shape[:2]
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + side), min(h, y0 + side)
    big[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = bgr[sy0:sy1, sx0:sx1]
    base = cv.resize(big, (panel, panel), interpolation=cv.INTER_AREA if side > panel else cv.INTER_LINEAR)
    s = panel / side
    shift = lambda pts: {n: (p[0] - x0, p[1] - y0) for n, p in pts.items()}  # noqa: E731
    left, right = base.copy(), base.copy()
    na = draw_points(left, shift(ap_pts), s, panel, links.AP_LINKS)
    nf = draw_points(right, shift(fk_pts), s, panel, links.LINKS)
    return np.hstack([left, right]), na, nf


def read_bgr(path):
    """An image file as contiguous BGR uint8 (alpha dropped, grey expanded; no EXIF rotation)."""
    img = cv.imread(path, cv.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f"cannot read {path}")
    if img.ndim == 2:
        img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img[..., :3])


def label_panels(img, panel, names=("Alphapose", "Face3D61")):
    """White names in the top-left corner of each panel of a side-by-side image."""
    sc = panel / 512
    for k, name in enumerate(names):
        cv.putText(img, name, (k * panel + int(12 * sc), int(36 * sc)), cv.FONT_HERSHEY_SIMPLEX, 1.0 * sc, WHITE,
                   max(1, int(round(2 * sc))), cv.LINE_AA)


def frame_demo(args, shown=None):
    """Frame mode.  shown: optional {image stem: (x0, y0, side)}, the square to display for that frame in --mode both
    instead of the keypointer's final square (display only; the models' inputs are unchanged)."""
    from ultralytics import YOLO
    yolo = YOLO(args.yolo_weights)
    model = thr = pm = None
    if args.mode in ("keypointer", "both"):
        model = sk.load_model(args.checkpoint, device="cuda", bf16=args.bf16)
        thr = np.array([emit_vis_threshold(n) for n in sk.KEYPOINT_NAMES])
    if args.mode in ("alphapose", "both"):
        pm = load_alphapose(args)
    os.makedirs(args.out_dir, exist_ok=True)
    dump = {}
    print(f"mode {args.mode}; checkpoint {args.checkpoint if model is not None else '-'}"
          f"{' (bf16)' if model is not None and args.bf16 else ''}; "
          f"AlphaPose box {args.ap_box if pm is not None else '-'}")
    for path in args.images:
        bgr = read_bgr(path)
        H, W = bgr.shape[:2]
        stem = os.path.splitext(os.path.basename(path))[0]
        people, conf = yolo_people(yolo, bgr)
        print(f"\n{path}: {W}x{H}, {len(people)} person mask(s)" + (f" at YOLO conf {conf:.2f}" if people else ""))
        kept = []
        for i, p in enumerate(people):
            head = estimate_head(p, H)
            cx, cy, hh, how = head
            line = f"  person {i}: mask conf {p['conf']:.2f}, {100 * p['area'] / (H * W):.1f} % of the frame; " \
                   f"head estimate ({cx:.0f}, {cy:.0f}) height {hh:.0f} px ({how})"
            if hh < MIN_HEAD_PX:
                print(line + " -- too small, skipped")
                continue
            p["head"] = head
            p["geom"] = crop_square(bgr, None, cx, cy, hh * S / TARGET_SPAN)[1]
            if model is not None:
                res = bootstrap_head(model, bgr, p, head, thr)
                p.update(fk=res, geom=res["geom"], found=res["found"], fk_pts=fk_frame_points(res) if res["found"] else {})
                if args.dump:
                    pre, o, k = f"{stem}/p{i}/", res["out"], res["k"]
                    dump.update({pre + "geom": np.array(res["geom"]), pre + "crop": res["crop"],
                                 pre + "score": np.array(res["score"]), pre + "agree": np.asarray(res["agree"]),
                                 pre + "tried": np.array(res["tried"])})
                    for key_ in ("xy_heatmap", "xy_3d", "visibility", "orientation", "head_3d", "coeffs"):
                        dump[pre + key_] = o[key_][k]
                cd = res["out"]["orientation"][res["k"], :3]
                turn = math.degrees(math.atan2(float(cd[0]), float(cd[2])))
                line += (f"\n    keypointer: {res['tried']} crops; final square ({res['geom'][0]}, {res['geom'][1]}) side "
                         f"{res['geom'][2]}; {res['score']} agreeing keypoints -> "
                         + (f"face, {len(p['fk_pts'])} drawn, turn {turn:+.0f} deg" if res["found"]
                            else f"no face (< {MIN_KPS})"))
            if pm is not None and (args.mode == "alphapose" or i == 0):
                p["ap_pts"], raw = ap_frame_points(pm, bgr, p, p["geom"], args.ap_box)
                n_face = sum(j >= 26 for j in raw)
                line += f"\n    AlphaPose ({args.ap_box} box): {n_face} / 68 face landmarks, {len(raw) - n_face} head body points"
            print(line)
            kept.append(p)

        if args.mode == "both":
            if not kept:
                print("  nobody to show")
                continue
            p = kept[0]                                    # the largest mask
            geom = (shown or {}).get(stem, p["geom"])
            img2, na, nf = side_by_side(bgr, geom, p.get("ap_pts", {}), p.get("fk_pts", {}), args.panel)
            if args.labels:
                label_panels(img2, args.panel)
            dst = os.path.join(args.out_dir, f"{stem}_both.png")
            cv.imwrite(dst, img2)
            print(f"  largest mask's head: AlphaPose {na[0]} points / {na[1]} links (left), keypointer {nf[0]} / {nf[1]} "
                  f"(right) -> {dst}")
            continue

        scale = min(1.0, args.max_side / max(H, W))
        key, link_list = ("fk_pts", links.LINKS) if args.mode == "keypointer" else ("ap_pts", links.AP_LINKS)

        def draw(disp, i, p):
            draw_points(disp, p.get(key, {}), scale, p["geom"][2] * scale, link_list)

        disp = annotate_frame(bgr, kept, scale, draw)
        dst = os.path.join(args.out_dir, f"{stem}_{args.mode}.png")
        cv.imwrite(dst, disp)
        print(f"  -> {dst} ({disp.shape[1]}x{disp.shape[0]})")
    if args.dump and dump:
        np.savez(args.dump, **dump)
        print(f"\nkeypointer results -> {args.dump}")


def fixed_demo(args):
    """The original demo: the four pre-recorded head boxes (boxes.json), AlphaPose | FaceKeypointer, demo.png."""
    with open(os.path.join(HERE, "boxes.json")) as f:
        heads = json.load(f)["heads"]
    crops = []
    for h in heads:
        body = cv.imread(os.path.join(HERE, h["file"]), cv.IMREAD_UNCHANGED)
        assert body is not None and body.ndim == 3 and body.shape[2] == 4, h["file"]
        crops.append(cut_head(body, h))

    # --- FaceKeypointer: the package only ----- ---------------------------------------------------------------------
    print("checkpoint", args.checkpoint, "(bf16)" if args.bf16 else "")
    model = sk.load_model(args.checkpoint, device="cuda", bf16=args.bf16)
    kp_in = np.stack(crops)       # the raw head crops, BGRA
    out = sk.predict(model, kp_in)
    names = out["names"]
    thr = np.array([emit_vis_threshold(n) for n in names])

    # --- AlphaPose: one pose pass on the whole head crop (alphapose_single.py) ------------------------------------
    print("AlphaPose", args.ap_config, args.ap_weights)
    pm = load_alphapose(args)

    rows = []
    for k, (h, crop) in enumerate(zip(heads, crops)):
        bgr = np.ascontiguousarray(crop[..., :3])
        coords, scores = alphapose_single.pose_single_box(pm, bgr)
        raw = head_points(coords, scores)
        ap_kps = {f"halpe{i}_{AP_SIDE[i]}": v[:2] for i, v in raw.items()}     # suffix = side for draw_kps

        vis = out["visibility"][k]
        hemi = out["hemisphere_visible"][k] > 0.5
        keep = vis > thr
        fk_kps = {n: out["xy_heatmap"][k, j] for j, n in enumerate(names) if keep[j]}
        for s_ in ("l", "r"):
            # eye centre: shown when both corners pass their own emit thresholds
            if all(keep[names.index(f"eye_{c}_{s_}")] for c in ("outer", "inner")):
                fk_kps[f"eye_{s_}"] = out["derived"][f"eye_{s_}"][k]

        left, right = bgr.copy(), bgr.copy()
        inb = lambda x, y: 1 <= x < S - 1 and 1 <= y < S - 1                   # noqa: E731  (draw_kps' rule)
        ap_links = links.draw_links(left, ap_kps, inb, COL_L, COL_R, COL_M, links.AP_LINKS)
        n_ap = draw_kps(left, ap_kps)
        fk_links = links.draw_links(right, fk_kps, inb, COL_L, COL_R, COL_M)  # lines first, markers on top
        n_fk = draw_kps(right, fk_kps)
        rows.append(np.hstack([left, right]))

        n_face = sum(i >= 26 for i in raw)
        n_body = len(raw) - n_face
        sides = {c: sum(AP_SIDE[i] == c for i in raw) for c in "lrm"}
        n_eyes = sum(n in fk_kps for n in ("eye_l", "eye_r"))
        print(f"\nhead {k}: {h['file']}  box ({h['x0']}, {h['y0']}, {h['size']})")
        print(f"  AlphaPose raw  : {n_face} / 68 face landmarks >= {AP_FACE_THRESH}, "
              f"{n_body} head body points >= {AP_BODY_THRESH}; {n_ap} drawn, "
              f"{len(ap_links)} / {len(links.AP_LINKS)} links "
              f"(l {sides['l']} / r {sides['r']} / mid {sides['m']})")
        print(f"  FaceKeypointer : {int(keep.sum())} / 61 over the emit threshold + {n_eyes} eye centres = "
              f"{len(fk_kps)}, {n_fk} drawn, {len(fk_links)} / {len(links.LINKS)} links  "
              f"(hemisphere-visible {int(hemi.sum())}, both {int((keep & hemi).sum())}); "
              f"cam_dir {[round(float(c), 2) for c in out['orientation'][k, :3]]}")

    demo = np.vstack(rows)
    assert demo.shape == (1024, 512, 3), demo.shape
    out = args.out or os.path.join(HERE, "demo.png")
    cv.imwrite(out, demo)
    print(f"\nwrote {out} {demo.shape[1]}x{demo.shape[0]}")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("images", nargs="*", help="frames to process; none = the fixed four-head demo")
    ap.add_argument("--mode", choices=("keypointer", "alphapose", "both"), default="keypointer")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "out"), help="frame mode output directory")
    ap.add_argument("--out", default=None, help="fixed demo output (default demo/demo.png)")
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT, help="compact | high (the package's bundled weights) or a checkpoint path")
    ap.add_argument("--yolo-weights", default=DEFAULT_YOLO_WEIGHTS, help="YOLOv8-seg weights (ultralytics)")
    ap.add_argument("--ap-config", default=DEFAULT_AP_CONFIG, help="AlphaPose model config (yaml)")
    ap.add_argument("--ap-weights", default=DEFAULT_AP_WEIGHTS, help="AlphaPose pose-model weights (.pth)")
    ap.add_argument("--ap-box", choices=("body", "head"), default="body", help="AlphaPose's box: the person's mask box or the head square")
    ap.add_argument("--max-side", type=int, default=2048, help="annotated frames are scaled down to this longer side")
    ap.add_argument("--panel", type=int, default=512, help="--mode both: size of each half")
    ap.add_argument("--labels", action="store_true", help="--mode both: label the panels 'Alphapose' / 'Face3D61'")
    ap.add_argument("--bf16", action="store_true", help="run the keypointer in bfloat16 (load_model(bf16=True)); default float32")
    ap.add_argument("--dump", default=None, help="frame mode: save each person's final crop and keypointer outputs to this .npz")
    return ap


def main():
    args = build_parser().parse_args()
    if args.images:
        frame_demo(args)
    else:
        fixed_demo(args)


if __name__ == "__main__":
    main()
