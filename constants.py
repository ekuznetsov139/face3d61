"""Constants of the Face3D61 keypointers.

Only the keypoint names: the model's 3D mean head is a trained parameter and comes from the checkpoint
(``FaceKeypointer.base_head()``).  Nothing here is read from disk at import time."""

# The 61 keypoints the model predicts, in output-channel order.  Only the order matters to the model: channel k of
# every output is KEYPOINT_NAMES[k].  Checkpoints record this list, and loading checks it.
KEYPOINT_NAMES = (
    'nose_low', 'chin_low', 'chin_base', 'menton', 'chin_front', 'chin_dip', 'lip_bot_inner', 'lip_bot', 'lip_top',
    'lip_top_inner', 'nose_tip', 'nose_bridge', 'brow_center', 'forehead_center', 'forehead_top', 'skull_base', 'skull_back',
    'skull_top', 'hair_center', 'nose_l', 'lip_l', 'eye_inner_l', 'eye_outer_l', 'eartop_l', 'earlobe_l', 'earlow_l', 'ear_l',
    'brow_inner_l', 'brow_outer_l', 'zygomatic_l', 'parietal_l', 'jaw_l', 'nose_side_l', 'skull_mid_top', 'skull_mid_back',
    'cheekup_l', 'cheek_l', 'cheeklow_l', 'forehead_l', 'brow_l', 'earback_l', 'nose_r', 'lip_r', 'eye_inner_r', 'eye_outer_r',
    'eartop_r', 'earlobe_r', 'earlow_r', 'ear_r', 'brow_inner_r', 'brow_outer_r', 'zygomatic_r', 'parietal_r', 'jaw_r',
    'nose_side_r', 'cheekup_r', 'cheek_r', 'cheeklow_r', 'forehead_r', 'brow_r', 'earback_r',
)
