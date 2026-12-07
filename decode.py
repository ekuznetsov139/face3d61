"""Heatmap decoding and the hemisphere-visibility prior for the Face3D61 keypointers."""
import numpy as np
import torch


def decode_heatmaps(heatmaps, refine_mode=0, origin=(0.5, 1.0)):
    """Heatmap pyramid -> (B, 61, 2) keypoint positions in 256-px crop coordinates.

    Levels 0..4 are summed coarse to fine, each upsampled 2x by pixel repetition before the next is added, then level 5
    (128x128) is added and the argmax taken.  The input is not modified.  A 128-grid cell c maps to crop pixel
    origin + 2c, per axis: origin (0.5, 1.0) for the Face3D61 models (``model.xy_origin``).  The result is float32 at
    every refine_mode.

    heatmaps: the 6 levels from the model, float32 (convert bf16 output first, as predict() does).
    refine_mode: 0 integer argmax; 1 sub-cell centroid of the peak and its 4 neighbours; 2 parabolic refinement, the
        vertex of the parabola through the peak and its two neighbours on each axis.
    origin: (ox, oy) or a number."""
    ox, oy = origin if isinstance(origin, (tuple, list)) else (origin, origin)
    output = heatmaps
    W = output[0].shape[1]
    vprev = None
    for k in range(0, 5):
        v = output[k]
        if vprev is not None:
            v = v + vprev
        v = torch.repeat_interleave(v, 2, dim=2)
        v = torch.repeat_interleave(v, 2, dim=3)
        vprev = v
    v = v + output[5]
    v = v.reshape([v.shape[0], W, 128 * 128])

    predictions = torch.argmax(v, axis=2)
    predictions_x = predictions % 128
    predictions_y = predictions // 128
    if refine_mode > 0:
        v = v.reshape([v.shape[0], W, 128, 128])
        v = torch.nn.functional.pad(v, (1, 1, 1, 1), mode='constant', value=0.0)
        n_idx = torch.arange(v.shape[0], device=v.device)[:, None]
        w_idx = torch.arange(W, device=v.device)[None, :]
        v00 = v[n_idx, w_idx, predictions_y + 1, predictions_x + 1]
        v0p = v[n_idx, w_idx, predictions_y + 1, predictions_x + 2]
        v0m = v[n_idx, w_idx, predictions_y + 1, predictions_x]
        vp0 = v[n_idx, w_idx, predictions_y + 2, predictions_x + 1]
        vm0 = v[n_idx, w_idx, predictions_y, predictions_x + 1]
        if refine_mode == 1:
            predictions_x = predictions_x.to(torch.float32) + (v0p - v0m) / (v00 + v0p + v0m)
            predictions_y = predictions_y.to(torch.float32) + (vp0 - vm0) / (v00 + vp0 + vm0)
        else:
            # A flat plateau (peak == both neighbours) has no vertex: no correction there instead of 0/0.
            dx, dy = 2 * v00 - v0p - v0m, 2 * v00 - vp0 - vm0
            predictions_x = predictions_x.to(torch.float32) + torch.where(dx > 0, 0.5 * (v0p - v0m) / dx.clamp_min(1e-12), 0.0)
            predictions_y = predictions_y.to(torch.float32) + torch.where(dy > 0, 0.5 * (vp0 - vm0) / dy.clamp_min(1e-12), 0.0)
        return torch.stack([ox + 2 * predictions_x, oy + 2 * predictions_y], dim=2)
    return torch.stack([ox + 2 * predictions_x.to(torch.float32), oy + 2 * predictions_y.to(torch.float32)], dim=2)


# Fitted visibility planes, canonical _l names: visible when dot(normal, cam_dir) >= slack.
_FITTED_PLANES = {
    "skull_back":     ((0.00,  0.11, -0.99), -0.32),
    "skull_mid_back": ((0.00,  0.02, -1.00), -0.27),
    "skull_base":     ((0.00, -0.08, -1.00), -0.42),
    "hair_center":    ((0.00,  0.63, -0.78), -0.31),
    "menton":         ((0.00, -0.75,  0.66), -0.33),
    "lip_bot":        ((0.00, -0.40,  0.91), -0.34),
    "lip_top":        ((0.00, -0.18,  0.98), -0.32),
    "lip_bot_inner":  ((0.00, -0.34,  0.94), -0.02),
    "lip_top_inner":  ((0.00, -0.39,  0.92),  0.02),
    "chin_front":     ((0.00, -0.61,  0.79), -0.11),
    "chin_dip":       ((0.00, -0.61,  0.80), -0.14),
    "chin_base":      ((0.00, -1.00, -0.05),  0.07),
    "nose_low":       ((0.00, -0.79,  0.61), -0.12),
    "nose_tip":       ((0.00,  0.26,  0.97), -0.47),
    "nose_bridge":    ((0.00,  0.19,  0.98), -0.25),
    "brow_center":    ((0.00, -0.10,  0.99), -0.05),
    "forehead_top":   ((0.00,  0.47,  0.89), -0.11),
    "lip_l":          ((0.42, -0.26,  0.87),  0.16),
    "nose_l":         ((0.60, -0.33,  0.73),  0.28),
    "brow_l":         ((0.41,  0.08,  0.91),  0.02),
    "brow_inner_l":   ((0.22, -0.06,  0.97),  0.08),
    "brow_outer_l":   ((0.64,  0.17,  0.75),  0.02),
    "eye_outer_l":    ((0.52,  0.08,  0.85),  0.13),
    "cheek_l":        ((0.48, -0.10,  0.87),  0.26),
    "cheekup_l":      ((0.45,  0.06,  0.89),  0.29),
    "cheeklow_l":     ((0.63, -0.48,  0.62),  0.28),
    "zygomatic_l":    ((0.83, -0.22,  0.51),  0.00),
    "jaw_l":          ((0.92, -0.34,  0.22),  0.00),
    "forehead_l":     ((0.55,  0.12,  0.83),  0.00),
    "earback_l":      ((0.85, -0.38, -0.36),  0.30),
}
# Direction used instead of (keypoint - head centre) for these.
_VECTOR_OVERRIDES = {
    "chin_low":        [0.0, -1.0, 0.1],
    "earlow_l":        [1.0,  0.0, 0.0],
    "earlobe_l":       [1.0,  0.0, 0.0],
    "ear_l":           [1.0,  0.0, 0.0],
    "eartop_l":        [1.0,  0.0, 0.0],
    "parietal_l":      [1.0,  0.0, 0.0],
    "eye_inner_l":     [0.0,  0.0, 1.0],
    "skull_mid_top":   [0.0,  1.0, 0.1],
    "skull_top":       [0.0,  1.0, 0.0],
    "forehead_center": [0.0,  0.0, 1.0],
}
_MASK_RULES = {
    "nose_side_l": ((-1.0, 0.0, 0.0), 0.2),
    "eye_inner_l": ((-1.0, 0.0, 0.0), 0.7),
}


def hemisphere_visible_one(kp, cam_dir, kp_pos, head_center):
    """Prior visibility in [0, 1] of keypoint ``kp`` seen from unit camera direction ``cam_dir`` (head coords), from a
    head's geometry alone -- no image involved.

    kp_pos: (3,) the keypoint's position on the head; head_center: (3,) the head's centre (float64 arrays).  Only
    keypoints without a fitted plane or a direction override read them, through (kp_pos - head_center)."""
    vec = np.asarray(kp_pos, dtype=float) - np.asarray(head_center, dtype=float)
    slack = -0.15
    if kp in ('earlow_l', 'earlow_r', 'ear_l', 'ear_r'):
        slack = -0.05
    if kp in ('eartop_l', 'eartop_r', 'skull_top'):
        slack = -0.25
    cam_dir = np.array(cam_dir)
    if kp.endswith("_r"):
        kp = kp[:-2] + "_l"
        vec[0] *= -1
        cam_dir[0] *= -1
    if kp in _FITTED_PLANES:
        n, s = _FITTED_PLANES[kp]
        d = float(np.dot(np.asarray(n), cam_dir))
        return max(0.0, min(1.0, 0.5 + 4. * (d - s)))
    if kp in _VECTOR_OVERRIDES:
        vec = np.array(_VECTOR_OVERRIDES[kp])
    if kp == 'skull_mid_top' and cam_dir[2] < 0:
        if abs(cam_dir[0]) < 0.6 and cam_dir[1] < 0.2:
            return 0.0
    if kp == 'chin_low':
        if cam_dir[2] < 0 and abs(cam_dir[0]) < 0.3:                          # behind: the neck
            return 0.0
        if cam_dir[2] < 0 and abs(cam_dir[0]) < 0.5 and cam_dir[1] > 0.2:     # behind and above: the skull
            return 0.0
    n = np.linalg.norm(vec)
    if n < 1e-3:
        return 1.0
    base_mult = 1.0
    if kp in _MASK_RULES:
        mask_vec, mask_thr = _MASK_RULES[kp]
        base_mult = max(0.0, min(1.0, 0.5 - 4. * (np.dot(cam_dir, mask_vec) - mask_thr)))
    vis = max(0.0, min(1.0, 0.5 + 4. * ((np.dot(vec, cam_dir) / n) - slack)))
    return min(vis, base_mult)


def hemisphere_visible(orientation, names, head, head_center=None):
    """(B, 8) orientation (numpy or tensor) -> (B, len(names)) float64 prior visibilities, one row per face.  cam_dir is
    re-normalised in float64.

    head: (len(names), 3) keypoint positions, row j for names[j] -- for this model ``model.hemisphere_head()[0]``, the
    trained mean head.  head_center: (3,); default the mean of ``head``'s rows, which is the model's centre
    (``model.hemisphere_head()[1]``) when head holds all 61 keypoints.  Pass it explicitly for a subset of names."""
    if isinstance(orientation, torch.Tensor):
        orientation = orientation.detach().to(torch.float32).cpu().numpy()
    orientation = np.asarray(orientation)
    head = np.asarray(head, dtype=float)
    if head.shape != (len(names), 3):
        raise ValueError(f"head must be (len(names), 3) = ({len(names)}, 3), got {head.shape}")
    head_center = head.mean(axis=0) if head_center is None else np.asarray(head_center, dtype=float)
    out = np.zeros((orientation.shape[0], len(names)), dtype=float)
    for b in range(orientation.shape[0]):
        o = np.array(orientation[b].flatten(), dtype=float)
        cam = o[:3] / max(1e-8, np.linalg.norm(o[:3]))
        for j, kp in enumerate(names):
            out[b, j] = hemisphere_visible_one(kp, cam, head[j], head_center)
    return out
