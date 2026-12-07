#!/usr/bin/env python3
"""AlphaPose vs the standalone FaceKeypointer on arbitrary frames: a centred square of each frame, both models, side by side.

    python3 demo/annotate_frames.py [IMG ...] [--glob PATTERN] \
        --out-pattern '/some/dir/{num}_annotated.png' [--crop N] [--panel 512] [--mask auto|use|ignore] \
        [--yolo-mask [--yolo-weights PT] [--yolo-conf 0.25] [--yolo-retry-conf 0.10]]

Per image:
  1. The centred square of side --crop (default: the image's shorter side) is cut out.
  2. Resized to 256 x 256 (INTER_AREA), it goes through both models exactly as run_demo.py runs them: AlphaPose via
     alphapose_single.py (one pass, box = the whole 256 crop, raw 136 points, run_demo's thresholds and side
     mapping) and the package's predict (default refine_mode, run_demo's per-keypoint emit thresholds, plus the
     derived eye centres when both corners pass).  No brightness stretch.
  3. Output: the same square resized to --panel x --panel (INTER_AREA, BGR), twice side by side (2*panel wide, panel
     tall), AlphaPose on the LEFT, FaceKeypointer on the RIGHT, no text.  Keypoints are mapped from the 256 crop with
     the pixel-centre convention, p_panel = (p + 0.5) * panel / 256 - 0.5, then drawn at int() of that.

Both panels' keypoints are joined by 1 px lines (links.py: FaceKeypointer LINKS, AlphaPose's own Halpe-136 AP_LINKS),
drawn before the markers.

Markers: run_demo.py's colours at a size scaled with the panel: a
(2r+1) x (2r+1) square, r = round(panel / 256), i.e. 5 x 5 at panel 512, in the side colour (BGR (255, 0, 0) for
subject's left / *_l, (0, 0, 255) for right / *_r, (0, 255, 0) midline), with a 1-pixel centre of the contrasting
colour for left / right (red on blue, blue on red) and none for the midline; drawn only when the whole square fits.

--mask: the 4th channel, when there is one, is the keypointer's person mask and nothing else (AlphaPose and the
display always get BGR).  'auto' (default) uses it only when it varies inside the crop; a constant alpha (e.g. a PNG
saved with an opaque alpha) is dropped, so the package substitutes its all-ones mask.  'use' / 'ignore' force it.

--yolo-mask: the keypointer's mask comes from YOLOv8m-seg (the segmentation model the keypointer's training masks
came from, loaded with ultralytics; --yolo-weights, fetched by ultralytics when given by name) run on the FULL frame,
person class only, full-resolution masks (retina_masks), at --yolo-conf (0.25, ultralytics' default) and, when nobody
is found, once more at --yolo-retry-conf (0.10).  The person is the one whose mask covers
the centre of the centred square (several: the largest overlap with the square), else the one overlapping the square
most.  That mask gets the image's centre crop + INTER_AREA resize to 256 and is binarised (> 127 -> 255): the 4th
channel of the keypointer's input, used for nothing else.  Nobody found (or no overlap with the square): 3 channels,
i.e. the package's all-ones mask, reported per frame.  Overrides --mask.

--glob: frames matching PATTERN, in numeric order of their stems; files still being written are skipped (size
changed over --settle seconds, default 2, or unreadable) and reported.

Out-pattern fields: {stem} (file name without extension) and {num} (the stem as an integer when it is all digits, so
0401 -> 401; else the stem).
"""
import argparse
import glob
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import run_demo as rd                                         # noqa: E402
import alphapose_single                                       # noqa: E402
import links                                                  # noqa: E402

import cv2 as cv                                              # noqa: E402
import numpy as np                                            # noqa: E402

sk = rd.sk                                                    # the package, as run_demo.py imports it

MODEL_SIZE = 256
FEW = 5           # fewer points than this from a model counts as "(almost) nothing"
DEFAULT_YOLO_WEIGHTS = rd.DEFAULT_YOLO_WEIGHTS                # a path, or a name ultralytics downloads on first use


def settled_frames(pattern, settle):
    """Files matching pattern, numeric order of the stem's digits; (ready, skipped) where skipped lists files whose
    size changed over `settle` seconds or that fail to load."""
    def key(p):
        d = re.findall(r"\d+", os.path.basename(p))
        return (int(d[-1]) if d else -1, p)
    paths = sorted(glob.glob(pattern), key=key)
    size0 = {p: os.path.getsize(p) for p in paths}
    time.sleep(settle)
    ready, skipped = [], []
    for p in paths:
        try:
            changed = os.path.getsize(p) != size0[p]
        except OSError:
            changed = True
        if changed:
            skipped.append((p, "still being written (size changed)"))
        elif cv.imread(p, cv.IMREAD_UNCHANGED) is None:
            skipped.append((p, "unreadable"))
        else:
            ready.append(p)
    return ready, skipped


def yolo_person_mask(yolo, img_bgr, geom, conf, retry_conf):
    """(H, W) bool mask of the person at the centre of the square geom = (x0, y0, side) in the full frame, or None;
    plus a short description.  ultralytics converts the BGR numpy frame to RGB itself."""
    x0, y0, side = geom
    for c in (conf, retry_conf):
        res = yolo(img_bgr, classes=[0], conf=c, retina_masks=True, verbose=False)
        if res and res[0].masks is not None and len(res[0].masks.data):
            break
    else:
        return None, "YOLO: nobody (even at %.2f)" % retry_conf
    masks = res[0].masks.data > 0.5                                       # (N, H, W) at frame resolution
    confs = res[0].boxes.conf.float().cpu().numpy()
    inside = masks[:, y0:y0 + side, x0:x0 + side].sum(dim=(1, 2)).float().cpu().numpy()
    cy, cx = y0 + side // 2, x0 + side // 2
    at_centre = masks[:, cy, cx].cpu().numpy()
    if at_centre.any():
        best, how = int(np.argmax(np.where(at_centre, inside, -1))), "covers the centre"
    elif inside.max() > 0:
        best, how = int(np.argmax(inside)), "largest overlap with the square"
    else:
        return None, f"YOLO: {len(confs)} person(s) at conf {c:.2f}, none in the square"
    return masks[best].cpu().numpy(), f"YOLO conf {c:.2f}: {len(confs)} person(s), chose #{best} ({confs[best]:.2f}, {how})"


def draw_markers(disp, kps, r):
    """kps: {name: (x, y)} in disp pixels; *_l / *_r / other -> side colour.  (2r+1)^2 squares, 1-px contrasting
    centre for l / r.  Returns the number drawn."""
    h, w = disp.shape[:2]
    n = 0
    for name, (x, y) in kps.items():
        x_, y_ = int(x), int(y)
        if not (r <= x_ < w - r and r <= y_ < h - r):
            continue
        n += 1
        sq = disp[y_ - r:y_ + r + 1, x_ - r:x_ + r + 1]
        if name.endswith('_l'):
            sq[:] = rd.COL_L
            disp[y_, x_] = rd.INV_L
        elif name.endswith('_r'):
            sq[:] = rd.COL_R
            disp[y_, x_] = rd.INV_R
        else:
            sq[:] = rd.COL_M
    return n


def centre_square(img, side):
    h, w = img.shape[:2]
    side = min(side, h, w)
    x0, y0 = (w - side) // 2, (h - side) // 2
    return img[y0:y0 + side, x0:x0 + side], (x0, y0, side)


def fk_points(out, k, thr):
    """run_demo.py's keypointer selection: emitted keypoints + eye centres whose both corners pass."""
    names = out["names"]
    keep = out["visibility"][k] > thr
    pts = {n: out["xy_heatmap"][k, j] for j, n in enumerate(names) if keep[j]}
    for s in ("l", "r"):
        if all(keep[names.index(f"eye_{c}_{s}")] for c in ("outer", "inner")):
            pts[f"eye_{s}"] = out["derived"][f"eye_{s}"][k]
    return pts, int(keep.sum())


def out_path(pattern, path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return pattern.format(stem=stem, num=int(stem) if stem.isdigit() else stem)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("images", nargs="*")
    ap.add_argument("--glob", default=None, help="also take every file matching this pattern (numeric order)")
    ap.add_argument("--settle", type=float, default=2.0, help="--glob: seconds a file's size must stay unchanged")
    ap.add_argument("--out-pattern", required=True, help="e.g. 'out/{num}_annotated.png' ({stem}, {num})")
    ap.add_argument("--crop", type=int, default=0, help="side of the centred square (default: the shorter side)")
    ap.add_argument("--panel", type=int, default=512, help="display size of each half")
    ap.add_argument("--mask", choices=("auto", "use", "ignore"), default="auto")
    ap.add_argument("--yolo-mask", action="store_true", help="keypointer mask from YOLOv8m-seg on the full frame")
    ap.add_argument("--yolo-weights", default=DEFAULT_YOLO_WEIGHTS)
    ap.add_argument("--yolo-conf", type=float, default=0.25)
    ap.add_argument("--yolo-retry-conf", type=float, default=0.10)
    ap.add_argument("--checkpoint", default=rd.DEFAULT_CKPT)
    ap.add_argument("--ap-config", default=rd.DEFAULT_AP_CONFIG)
    ap.add_argument("--ap-weights", default=rd.DEFAULT_AP_WEIGHTS)
    args = ap.parse_args()
    images = list(args.images)
    if args.glob:
        ready, skipped = settled_frames(args.glob, args.settle)
        for p, why in skipped:
            print(f"skipping {p}: {why}")
        images += [p for p in ready if p not in images]
    if not images:
        sys.exit("no images")
    yolo = None
    if args.yolo_mask:
        from ultralytics import YOLO
        yolo = YOLO(args.yolo_weights)

    small, panels, masks, info = [], [], [], []
    for p in images:
        img = cv.imread(p, cv.IMREAD_UNCHANGED)
        if img is None:
            sys.exit(f"cannot read {p}")
        if img.ndim == 2:
            img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
        sq, geom = centre_square(img, args.crop or min(img.shape[:2]))
        bgr = np.ascontiguousarray(sq[..., :3])
        small.append(cv.resize(bgr, (MODEL_SIZE, MODEL_SIZE), interpolation=cv.INTER_AREA))
        panels.append(cv.resize(bgr, (args.panel, args.panel), interpolation=cv.INTER_AREA))
        alpha = sq[..., 3] if sq.shape[2] == 4 else None
        varies = alpha is not None and int(alpha.min()) != int(alpha.max())
        use = alpha is not None and (args.mask == "use" or (args.mask == "auto" and varies))
        src, note = "all-ones", ""
        if yolo is not None:
            full, note = yolo_person_mask(yolo, np.ascontiguousarray(img[..., :3]), geom, args.yolo_conf,
                                          args.yolo_retry_conf)
            if full is None:
                masks.append(None)
            else:
                x0, y0, side = geom
                m = (full[y0:y0 + side, x0:x0 + side] * 255).astype(np.uint8)
                m = cv.resize(m, (MODEL_SIZE, MODEL_SIZE), interpolation=cv.INTER_AREA)
                masks.append(np.where(m > 127, 255, 0).astype(np.uint8))
                src = "yolo"
        elif use:
            a = cv.resize(np.ascontiguousarray(alpha), (MODEL_SIZE, MODEL_SIZE), interpolation=cv.INTER_LINEAR)
            masks.append(np.where(a > 127, 255, 0).astype(np.uint8))
            src = "alpha"
        else:
            masks.append(None)
        cover = None if masks[-1] is None else float((masks[-1] > 0).mean())
        info.append(dict(path=p, geom=geom, alpha="none" if alpha is None else
                         ("varies" if varies else f"constant {int(alpha.min())}"), mask_used=masks[-1] is not None,
                         mask_src=src, mask_cover=cover, mask_note=note))

    # FaceKeypointer: 4-channel input where a mask is used, else 3 channels (the package's all-ones mask).
    model = sk.load_model(args.checkpoint, device="cuda")
    names = sk.KEYPOINT_NAMES
    thr = np.array([rd.emit_vis_threshold(n) for n in names])
    with_mask = [k for k, m in enumerate(masks) if m is not None]
    without = [k for k, m in enumerate(masks) if m is None]
    outs = [None] * len(small)
    for idx, faces in ((with_mask, [np.dstack([small[k], masks[k]]) for k in with_mask]),
                       (without, [small[k] for k in without])):
        if idx:
            o = sk.predict(model, np.stack(faces))
            for j, k in enumerate(idx):
                outs[k] = (o, j)

    pm = rd.load_alphapose(args)
    s = args.panel / MODEL_SIZE
    r = max(1, int(round(s)))
    to_panel = lambda xy: ((xy[0] + 0.5) * s - 0.5, (xy[1] + 0.5) * s - 0.5)    # noqa: E731
    print(f"{'image':>12s}  {'mask':>14s}  AP face>=0.1  AP head pts  AP drawn  AP links  FK emitted+eyes  FK drawn  links  turn   note")
    for k, p in enumerate(images):
        coords, scores = alphapose_single.pose_single_box(pm, small[k])
        raw = rd.head_points(coords, scores)
        ap_kps = {f"halpe{i}_{rd.AP_SIDE[i]}": to_panel(v[:2]) for i, v in raw.items()}
        o, j = outs[k]
        fk, n_emit = fk_points(o, j, thr)
        fk_kps = {n: to_panel(v) for n, v in fk.items()}
        left, right = panels[k].copy(), panels[k].copy()
        P = args.panel
        inb = lambda x, y: r <= x < P - r and r <= y < P - r               # noqa: E731  (draw_markers' rule)
        ap_links = links.draw_links(left, ap_kps, inb, rd.COL_L, rd.COL_R, rd.COL_M, links.AP_LINKS)
        n_ap = draw_markers(left, ap_kps, r)                               # lines first, markers on top
        fk_links = links.draw_links(right, fk_kps, inb, rd.COL_L, rd.COL_R, rd.COL_M)
        n_fk = draw_markers(right, fk_kps, r)
        dst = out_path(args.out_pattern, p)
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        cv.imwrite(dst, np.hstack([left, right]))

        n_face = sum(i >= 26 for i in raw)
        n_head = len(raw) - n_face
        n_eyes = len(fk) - n_emit
        cd = o["orientation"][j, :3]
        turn = math.degrees(math.atan2(float(cd[0]), float(cd[2])))
        warn = []
        if n_face < FEW:
            warn.append("AlphaPose finds (almost) no face")
        if n_emit < FEW:
            warn.append("FaceKeypointer emits (almost) nothing")
        if yolo is not None and masks[k] is None:
            warn.append(info[k]["mask_note"] + " -> all-ones mask")
        info[k].update(n_face=n_face, n_head=n_head, n_ap=n_ap, n_emit=n_emit, n_eyes=n_eyes, n_fk=n_fk,
                       fk_links=fk_links, ap_links=ap_links, turn=turn,
                       out=dst, warn=warn, ap_kps=ap_kps, fk_kps=fk_kps, fk_xy=o["xy_heatmap"][j],
                       fk_keep=o["visibility"][j] > thr)
        mdesc = info[k]["mask_src"] + ("" if info[k]["mask_cover"] is None else f" {100 * info[k]['mask_cover']:.0f}%")
        print(f"{os.path.basename(p):>12s}  {mdesc:>14s}  {n_face:>11d}  {n_head:>11d}  {n_ap:>8d}  {len(ap_links):>8d}  "
              f"{n_emit:>11d}+{n_eyes}  {n_fk:>8d}  {len(fk_links):>5d}  {turn:+5.0f}  {'WARNING: ' + '; '.join(warn) if warn else ''}")
    if yolo is not None:
        for d in info:
            print(f"  {os.path.basename(d['path'])}: {d['mask_note']}")
    print(f"wrote {len(images)} images, e.g. {info[0]['out']}  ({2 * args.panel}x{args.panel}; markers "
          f"{2 * r + 1}x{2 * r + 1}; turn = atan2(cam_dir.x, cam_dir.z), + = toward the subject's left)")
    return info


if __name__ == "__main__":
    main()
