"""Datasets: 3DSP (shots) and CrowdPose (extra people), split, loaders and the training Dataset."""
import configparser
import glob
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np

from . import config as C

DSP_GIT = "https://github.com/calvinyeungck/3D-Shot-Posture-Dataset.git"
CROWD_IMAGES_GDRIVE = "https://drive.google.com/uc?id=1VprytECcLtU4tKP32SYi_7oDRbw7yUTL"
CROWD_ANN_GDRIVE = "https://drive.google.com/uc?id=196vsma1uuLLCcUt1NrXp1K8PBU6tVH8w"


# ---------------- download ----------------
def download_3dsp(root=C.DSP_ROOT):
    root = Path(root)
    if not root.is_dir():
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", DSP_GIT, str(root)], check=True)
    if not (root / "3dsp" / "train").is_dir():
        subprocess.run(["unzip", "-q", "-o", str(root / "3dsp.zip"), "-d", str(root)], check=True)
    return root


def download_crowdpose(root=C.CROWD_ROOT):
    root = Path(root)
    images, ann = root / "images", root / "json" / "crowdpose_train.json"
    if images.is_dir() and len(os.listdir(images)) > 19000 and ann.exists():
        return root
    root.mkdir(parents=True, exist_ok=True)
    import gdown
    gdown.download(CROWD_IMAGES_GDRIVE, str(root / "images.zip"), quiet=False)
    gdown.download(CROWD_ANN_GDRIVE, str(root / "annotations.zip"), quiet=False)
    subprocess.run(["unzip", "-q", "-o", str(root / "images.zip"), "-d", str(root)], check=True)
    subprocess.run(["unzip", "-q", "-o", str(root / "annotations.zip"), "-d", str(root)], check=True)
    return root


# ---------------- 3DSP helpers ----------------
def list_shots(dsp_root=C.DSP_ROOT, split="train"):
    return sorted(glob.glob(f"{dsp_root}/3dsp/{split}/*/"))


def get_split(dsp_root=C.DSP_ROOT, n_val=C.N_VAL_SHOTS, seed=C.SEED):
    """Exactly the split used for training: shuffle sorted shots with seed 42, first 20 = validation."""
    shots = list_shots(dsp_root)
    random.seed(seed)
    random.shuffle(shots)
    return shots[n_val:], shots[:n_val]


def shot_id(shot_dir):
    return os.path.basename(str(shot_dir).rstrip("/"))


def posture_files(shot_dir):
    return sorted(glob.glob(f"{shot_dir}/posture/*.json"))


def image_for(posture_path):
    return posture_path.replace("/posture/", "/img/").replace(".json", ".jpg")


def load_gt(posture_path):
    gt = json.load(open(posture_path))
    return np.array([[gt["keypoint_2d"][str(i)]["x"], gt["keypoint_2d"][str(i)]["y"]] for i in range(17)])


def load_gt_seq(shot_dir):
    ps = posture_files(shot_dir)
    return np.array([load_gt(p) for p in ps]) if ps else None


def shot_info(shot_dir):
    c = configparser.ConfigParser()
    c.read(f"{shot_dir}/info.ini")
    return dict(c["info"]) if "info" in c else {}


# ---------------- CrowdPose ----------------
def _derive(mapped, target, sources):
    valid = [mapped[s] for s in sources if mapped[s, 2] > 0]
    if valid:
        mapped[target, :2] = np.mean([v[:2] for v in valid], axis=0)
        mapped[target, 2] = 2


def load_crowdpose_samples(root=C.CROWD_ROOT, min_kps=8, min_w=40, min_h=60):
    root = Path(root)
    data = json.load(open(root / "json" / "crowdpose_train.json"))
    img_by_id = {im["id"]: im for im in data["images"]}
    samples = []
    for ann in data["annotations"]:
        kps = ann["keypoints"]
        if ann.get("iscrowd", 0) > 0 or len(kps) != 42 or ann.get("num_keypoints", 0) < min_kps:
            continue
        x, y, w, h = ann["bbox"]
        info = img_by_id.get(ann["image_id"])
        if w < min_w or h < min_h or info is None:
            continue
        path = root / "images" / info["file_name"]
        if not path.exists():
            continue
        mapped = np.zeros((17, 3), dtype=np.float32)
        for c_idx, d_idx in C.CROWD_TO_DSP.items():
            px, py, v = kps[c_idx * 3:c_idx * 3 + 3]
            if v > 0:
                mapped[d_idx] = [px, py, 2]
        _derive(mapped, 0, [1, 4])
        _derive(mapped, 8, [11, 14])
        _derive(mapped, 7, [1, 4, 11, 14])
        samples.append((str(path), [x, y, w, h], mapped))
    return samples
