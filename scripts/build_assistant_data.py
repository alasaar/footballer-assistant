"""Build assistant_data/ (pro benchmark DB, pro motion windows, pro strike frames, tuned config)
and examples/ (unlabelled 3DSP test shots for the demo app).

    python scripts/build_assistant_data.py                 # + calibration & validation with the model
    python scripts/build_assistant_data.py --no-model      # pro DB only, default config
"""
import argparse
import json
import shutil

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from footballer import config as C
from footballer.biomech import analyse_shot, motion_window, smooth_seq
from footballer.data import download_3dsp, get_split, list_shots, load_gt_seq, shot_id, shot_info

p = argparse.ArgumentParser()
p.add_argument("--no-model", action="store_true")
p.add_argument("--ckpt", default=None)
p.add_argument("--examples", type=int, default=3, help="number of test shots copied to examples/")
args = p.parse_args()

download_3dsp()
OUT = C.ASSISTANT_DATA
(OUT / "pro_frames").mkdir(parents=True, exist_ok=True)

# ---- 1) Pro database from 3DSP ground truth (all 200 train shots) ----
rows, motion = [], {}
for s in tqdm(list_shots(), desc="pro database"):
    g = load_gt_seq(s)
    if g is None or len(g) < 8:
        continue
    a, info, sid = analyse_shot(g), shot_info(s), shot_id(s)
    rows.append(dict(id=sid, kick=a["kick"], strike=a["strike"], game=info.get("game", ""),
                     time=info.get("gametime", ""), label=info.get("label", ""), **a["metrics"]))
    motion[f"w_{sid}"] = motion_window(g, a["kick"], a["strike"])
    motion[f"k_{sid}"] = g[a["strike"]]
    shutil.copy(f"{s}/img/{a['strike'] + 1:03d}.jpg", OUT / "pro_frames" / f"{sid}.jpg")
pro_db = pd.DataFrame(rows).set_index("id")
pro_db.to_csv(OUT / "pro_db.csv")
np.savez_compressed(OUT / "pro_motion.npz", **motion)
print(f"Pro DB: {len(pro_db)} shots | right-footed {(pro_db.kick == 'R').mean() * 100:.0f}% | "
      f"strike within ±2 frames of annotated moment: {(pro_db.strike.sub(12.5).abs() <= 2.5).mean() * 100:.0f}%")

# ---- 2) Calibrate confidence threshold + smoothing on the 20 held-out shots ----
cfg = dict(low_conf=0.3, use_smooth=True, smooth_low_conf=None)
if not args.no_model:
    from scipy.stats import spearmanr
    from footballer.pose import SoccerPose
    pose = SoccerPose(args.ckpt)
    _, val_shots = get_split()
    runs = []
    for s in tqdm(val_shots, desc="calibrating"):
        g = load_gt_seq(s)
        imgs = [Image.open(f"{s}/img/{i + 1:03d}.jpg") for i in range(len(g))]
        raw, conf = pose.predict_batch(imgs)
        runs.append((raw, conf, g))
    EX = C.EXACT
    all_conf = np.concatenate([c[:, EX].ravel() for _, c, _ in runs])
    all_err = np.concatenate([np.linalg.norm(r[:, EX] - g[:, EX], axis=-1).ravel() for r, _, g in runs])
    low = float(np.quantile(all_conf, 0.10))
    print(f"Spearman(conf, error) = {spearmanr(all_conf, all_err)[0]:+.2f} | low-conf threshold {low:.3f}")
    res = {}
    for name, kw in [("raw", None), ("savgol", None), ("conf+savgol", low)]:
        e = [np.linalg.norm((r if name == "raw" else smooth_seq(r, c, kw))[:, EX] - g[:, EX], axis=-1).ravel()
             for r, c, g in runs]
        res[name] = float(np.concatenate(e).mean())
    best = min(res, key=res.get)
    print("Smoothing (mean px):", {k: round(v, 2) for k, v in res.items()}, "->", best)
    cfg = dict(low_conf=low, use_smooth=best != "raw", smooth_low_conf=low if best == "conf+savgol" else None)

    # validation of the coaching metrics: model vs ground truth
    errs, kick_ok, strike_ok = {m: [] for m in C.METRICS}, [], []
    for r, c, g in runs:
        seq = smooth_seq(r, c, cfg["smooth_low_conf"]) if cfg["use_smooth"] else r
        ap, ag = analyse_shot(seq), analyse_shot(g)
        kick_ok.append(ap["kick"] == ag["kick"]); strike_ok.append(abs(ap["strike"] - ag["strike"]) <= 1)
        for m in C.METRICS:
            errs[m].append(abs(ap["metrics"][m] - ag["metrics"][m]))
    val = {"kicking_foot_agreement": float(np.mean(kick_ok)), "strike_within_1_frame": float(np.mean(strike_ok)),
           "metric_mae": {m: float(np.mean(v)) for m, v in errs.items()}}
    json.dump(val, open(OUT / "validation.json", "w"), indent=2)
    print(json.dumps(val, indent=2))
json.dump(cfg, open(OUT / "config.json", "w"), indent=2)
print("config:", cfg)

# ---- 3) Example shots for the app (3DSP test split: no labels, never used in training) ----
ex_dir = C.REPO_ROOT / "examples"
for s in list_shots(split="test")[:args.examples]:
    dst = ex_dir / f"test_shot_{shot_id(s)}"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(f"{s}/img", dst)
print(f"Saved {OUT} and {ex_dir}")
