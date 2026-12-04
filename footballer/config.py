"""Paths, keypoint schema and constants shared by every module."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = Path(os.environ.get("FOOTBALLER_CKPT", REPO_ROOT / "checkpoints" / "vitpose_B_mix_best.pt"))
HF_REPO = os.environ.get("FOOTBALLER_HF_REPO")            # optional: "user/repo" holding the checkpoint
HF_FILENAME = os.environ.get("FOOTBALLER_HF_FILENAME", "vitpose_B_mix_best.pt")
ASSISTANT_DATA = Path(os.environ.get("FOOTBALLER_DATA", REPO_ROOT / "assistant_data"))
DATA_ROOT = Path(os.environ.get("FOOTBALLER_DATA_ROOT", REPO_ROOT / "data"))
DSP_ROOT = DATA_ROOT / "3D-Shot-Posture-Dataset"
CROWD_ROOT = DATA_ROOT / "CrowdPose"
OUTPUTS = REPO_ROOT / "outputs"

MODEL_ID = "usyd-community/vitpose-base-simple"
INPUT_W, INPUT_H = 192, 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
FPS = 25                       # 3DSP clips: 40 ms between frames
SEED = 42
N_VAL_SHOTS = 20

# ---- Keypoint schema (3DSP order, NOT COCO) ----
KP_NAMES = ["Center_Hips", "L_Hip", "L_Knee", "L_Ankle", "R_Hip", "R_Knee", "R_Ankle",
            "Center_Body", "Center_Shoulder", "Neck", "Head",
            "R_Shoulder", "R_Elbow", "R_Wrist", "L_Shoulder", "L_Elbow", "L_Wrist"]
EXACT = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16]          # real limb joints (no derived centres)
FLIP = [0, 4, 5, 6, 1, 2, 3, 7, 8, 9, 10, 14, 15, 16, 11, 12, 13]
FLIP_INV = [FLIP.index(j) for j in range(17)]
SKELETON = [(0, 7), (7, 8), (8, 9), (9, 10), (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6),
            (8, 14), (14, 15), (15, 16), (8, 11), (11, 12), (12, 13)]
C_HIP, L_HIP, L_KNEE, L_ANK, R_HIP, R_KNEE, R_ANK = 0, 1, 2, 3, 4, 5, 6
C_SH, R_SH, R_EL, L_SH, L_EL = 8, 11, 12, 14, 15

# COCO-17 -> 3DSP (used only to evaluate the un-tuned COCO baseline)
COCO_TO_3DSP = {0: [11, 12], 1: [11], 2: [13], 3: [15], 4: [12], 5: [14], 6: [16],
                7: [5, 6, 11, 12], 8: [5, 6], 9: [5, 6], 10: [0], 11: [6], 12: [8], 13: [10],
                14: [5], 15: [7], 16: [9]}
# CrowdPose-14 -> 3DSP
CROWD_TO_DSP = {0: 14, 1: 11, 2: 15, 3: 12, 4: 16, 5: 13, 6: 1, 7: 4, 8: 2, 9: 5,
                10: 3, 11: 6, 12: 10, 13: 9}

# ---- Assistant metrics ----
METRICS = {   # key: (label, unit, meaning)
    "backswing_knee": ("Backswing knee angle", "deg", "smallest kicking-knee angle before the strike (smaller = leg more loaded)"),
    "strike_knee":    ("Strike knee angle",    "deg", "kicking-knee angle at the strike (larger = leg extended through the ball)"),
    "plant_knee":     ("Plant knee angle",     "deg", "support-leg knee angle at the strike (180 = locked straight)"),
    "trunk_lean":     ("Trunk lean",           "deg", "torso tilt from vertical at the strike"),
    "balance_arm":    ("Balance arm",          "deg", "opposite-arm abduction from the torso at the strike"),
    "stance":         ("Stance width",         "torso", "ankle separation at the strike, in torso lengths"),
    "foot_speed":     ("Foot speed",           "torso/s", "peak kicking-ankle speed relative to the hips"),
}
MOTION_WINDOW = (-4, 3)        # frames around the strike used for pro-twin matching
