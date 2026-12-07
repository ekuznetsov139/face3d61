"""Lines between keypoints, shared by run_demo.py and annotate_frames.py: the FaceKeypointer (LINKS) and AlphaPose
Halpe-136 (AP_LINKS, AlphaPose's own pairs), plus AP_SIDE, the anatomical side of each drawn AlphaPose id.

LINKS: the midline profile chain (open: skull_base is not joined back to chin_base), then the left-side links and
their mirror (_l -> _r; midline names unchanged).  The derived eye centres eye_l / eye_r are not linked.

AP_LINKS: AlphaPose's own Halpe-136 skeleton, alphapose/utils/vis.py, `l_pair` of the `kp_num == 136` branch (lines
94-107 in vis_frame_fast, 316-329 in vis_frame; identical), restricted to the points drawn here (head 0-4 and 17, face
26-93): the 4 head pairs (0-1, 0-2, 1-3, 2-4) and its 60 face pairs.  Kept verbatim -- including what that list does
NOT have (no eye, lip or nose loop closure; head top 17 only links to the neck 18, which is not drawn) and the one link
it adds between contours, 85-86 (end of the outer lip, iBUG 59, to the start of the inner lip, iBUG 60).

draw_links(): a link is drawn only when both endpoints are drawn (passed the emit thresholds AND their marker fit in
the image), 1 px cv.LINE_8 between the marker centres (int() of the positions, as the markers use), coloured like the
markers: both midline -> midline green, any *_l endpoint -> the _l colour, any *_r -> the _r colour, and a link that
joins *_l to *_r directly -> green (none in either list; checked below).  Draw links first, markers on top.
"""
import importlib
import os
import sys

import cv2 as cv

# The package is the directory above demo/, imported under whatever name that directory has.
_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.dirname(_PKG_DIR) not in sys.path:
    sys.path.insert(1, os.path.dirname(_PKG_DIR))
KEYPOINT_NAMES = importlib.import_module(os.path.basename(_PKG_DIR)).KEYPOINT_NAMES

MIDLINE_CHAIN = ("chin_base", "chin_low", "menton", "chin_front", "chin_dip", "lip_bot", "lip_bot_inner",
                 "lip_top_inner", "lip_top", "nose_low", "nose_tip", "nose_bridge", "brow_center", "forehead_center",
                 "forehead_top", "skull_mid_top", "skull_top", "hair_center", "skull_back", "skull_mid_back",
                 "skull_base")

# One side (_l); each tuple is a path, consecutive names are linked.
_SIDE_PATHS = (
    ("lip_l", "lip_bot"), ("lip_l", "lip_bot_inner"), ("lip_l", "lip_top_inner"), ("lip_l", "lip_top"),
    ("menton", "cheeklow_l", "jaw_l", "earlow_l", "earback_l", "skull_base"),
    ("earlow_l", "ear_l", "earlobe_l", "earlow_l"),                       # closed triangle
    ("ear_l", "parietal_l"),
    ("nose_low", "nose_l", "cheek_l", "jaw_l"),
    ("cheek_l", "cheekup_l", "nose_side_l", "nose_l"),
    ("nose_bridge", "eye_inner_l", "eye_outer_l", "zygomatic_l", "ear_l"),
    ("brow_center", "brow_inner_l", "brow_l", "brow_outer_l"),
    ("forehead_top", "forehead_l", "parietal_l"),
)


def _pairs(path):
    return list(zip(path[:-1], path[1:]))


def _mirror(name):
    return name[:-2] + "_r" if name.endswith("_l") else name


_left = [pair for path in _SIDE_PATHS for pair in _pairs(path)]
LINKS = tuple(_pairs(MIDLINE_CHAIN) + _left + [(_mirror(a), _mirror(b)) for a, b in _left])

_missing = sorted({n for pair in LINKS for n in pair} - set(KEYPOINT_NAMES))
assert not _missing, f"link endpoints not among the model's keypoints: {_missing}"
assert not any({a[-2:], b[-2:]} == {"_l", "_r"} for a, b in LINKS), "a link joins _l to _r"


# --- AlphaPose (Halpe-136) -------------------------------------------------------------------------------------------
def _ibug_side(i):
    """Side of 68-point face landmark i (iBUG / 300-W; "right" = the subject's right)."""
    if i <= 7 or 17 <= i <= 21 or i in (31, 32) or 36 <= i <= 41 or i in (48, 49, 50, 58, 59, 60, 61, 67):
        return "r"
    if 9 <= i <= 16 or 22 <= i <= 26 or i in (34, 35) or 42 <= i <= 47 or i in (52, 53, 54, 55, 56, 63, 64, 65):
        return "l"
    return "m"                       # 8, 27-30, 33, 51, 57, 62, 66


AP_BODY_HEAD = {0: "m", 1: "l", 2: "r", 3: "l", 4: "r", 17: "m"}       # nose, eyes, ears (COCO), head top
AP_FACE = range(26, 94)                                                # the 68 face landmarks, i = id - 26
AP_SIDE = {**AP_BODY_HEAD, **{k: _ibug_side(k - 26) for k in AP_FACE}}

# alphapose/utils/vis.py l_pair (kp_num == 136): "# Head" row and the five "#Face" rows, verbatim.
AP_PAIRS = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (26, 27), (27, 28), (28, 29), (29, 30), (30, 31), (31, 32), (32, 33), (33, 34), (34, 35), (35, 36), (36, 37),
    (37, 38),
    (38, 39), (39, 40), (40, 41), (41, 42), (43, 44), (44, 45), (45, 46), (46, 47), (48, 49), (49, 50), (50, 51),
    (51, 52),
    (53, 54), (54, 55), (55, 56), (57, 58), (58, 59), (59, 60), (60, 61), (62, 63), (63, 64), (64, 65), (65, 66),
    (66, 67),
    (68, 69), (69, 70), (70, 71), (71, 72), (72, 73), (74, 75), (75, 76), (76, 77), (77, 78), (78, 79), (79, 80),
    (80, 81),
    (81, 82), (82, 83), (83, 84), (84, 85), (85, 86), (86, 87), (87, 88), (88, 89), (89, 90), (90, 91), (91, 92),
    (92, 93),
)
assert all(0 <= i < 136 for pair in AP_PAIRS for i in pair), "AlphaPose id out of range"
assert all(a in AP_SIDE and b in AP_SIDE for a, b in AP_PAIRS), "AlphaPose link to a point that is never drawn"
assert len(set(AP_PAIRS)) == len(AP_PAIRS) == 64


def ap_name(i):
    """The name an AlphaPose id is drawn under: its side as the suffix (halpe<i>_l / _r / _m)."""
    return f"halpe{i}_{AP_SIDE[i]}"


AP_LINKS = tuple((ap_name(a), ap_name(b)) for a, b in AP_PAIRS)
AP_LR_LINKS = [(a, b) for a, b in AP_PAIRS if {AP_SIDE[a], AP_SIDE[b]} == {"l", "r"}]   # direct left-right: none


def link_colour(a, b, col_l, col_r, col_m):
    if {a[-2:], b[-2:]} == {"_l", "_r"}:
        return col_m
    if a.endswith("_l") or b.endswith("_l"):
        return col_l
    if a.endswith("_r") or b.endswith("_r"):
        return col_r
    return col_m


def draw_links(disp, kps, inbounds, col_l, col_r, col_m, link_list=LINKS, thickness=1):
    """kps: {name: (x, y)} in disp pixels (the points whose markers are drawn, before the in-bounds test);
    inbounds(x_int, y_int) -> bool is the marker's own in-bounds rule; link_list: LINKS (FaceKeypointer, default) or
    AP_LINKS (AlphaPose, names from ap_name); thickness in disp pixels.  Returns the list of links drawn."""
    pos = {}
    for n, (x, y) in kps.items():
        x_, y_ = int(x), int(y)
        if inbounds(x_, y_):
            pos[n] = (x_, y_)
    drawn = []
    for a, b in link_list:
        if a in pos and b in pos:
            cv.line(disp, pos[a], pos[b], link_colour(a, b, col_l, col_r, col_m), thickness, cv.LINE_8 if thickness == 1 else cv.LINE_AA)
            drawn.append((a, b))
    return drawn
