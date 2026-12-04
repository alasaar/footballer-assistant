"""Evaluate the fine-tuned model vs the COCO baseline on the 400 held-out 3DSP frames.

    python scripts/evaluate.py                 # tables + figures in outputs/
"""
import argparse
import json

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy import stats
from tqdm import tqdm
from transformers import AutoProcessor

from footballer import config as C
from footballer.data import download_3dsp, get_split, image_for, load_gt, posture_files
from footballer.pose import SoccerPose, load_vitpose

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=None)
p.add_argument("--history", default=str(C.REPO_ROOT / "checkpoints" / "history.json"))
args = p.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
OUT = C.OUTPUTS
OUT.mkdir(exist_ok=True)
EX = C.EXACT

download_3dsp()
_, val_shots = get_split()
val_samples = [pp for s in val_shots for pp in posture_files(s)]

processor = AutoProcessor.from_pretrained(C.MODEL_ID)
base = load_vitpose(device=device, pretrained_only=True)
ft = SoccerPose(args.ckpt, device)


def infer_base(img):
    W, H = img.size
    boxes = [[[0, 0, W, H]]]
    inp = processor(images=[img], boxes=boxes, return_tensors="pt").to(device)
    with torch.no_grad():
        out = base(**inp)
    pred = processor.post_process_pose_estimation(out, boxes=boxes)[0][0]["keypoints"].cpu().numpy()
    if pred.shape[0] != 17:
        return None
    return np.array([pred[s[0]] if len(s) == 1 else pred[s].mean(0) for s in
                     (C.COCO_TO_3DSP[i] for i in range(17))])


cache = []
for pp in tqdm(val_samples, desc="evaluating"):
    img = Image.open(image_for(pp)).convert("RGB")
    b = infer_base(img)
    if b is None:
        continue
    f = ft.predict(img, tta=False)
    t, _ = ft.predict_with_conf(img, tta=True)
    cache.append(dict(pp=pp, ip=image_for(pp), gt=load_gt(pp), base=b, ft=f, ft_tta=t))

err = lambda d, k: np.hypot(*(d["gt"][EX] - d[k][EX]).T)            # (12,) per-joint errors
E = {k: np.concatenate([err(d, k) for d in cache]) for k in ["base", "ft", "ft_tta"]}
names = {"base": "COCO baseline", "ft": "fine-tuned", "ft_tta": "fine-tuned+TTA"}

lines = [f"{'model':<20}{'mean L2':>9}{'median L2':>11}{'PCK@10px':>10}"]
for k, n in names.items():
    lines.append(f"{n:<20}{E[k].mean():9.2f}{np.median(E[k]):11.2f}{(E[k] <= 10).mean() * 100:9.2f}%")
lines.append(f"\nImprovement (ft+TTA vs baseline): {(1 - E['ft_tta'].mean() / E['base'].mean()) * 100:+.1f}%")

lines.append(f"\n{'joint':<16}{'baseline':>9}{'ft+TTA':>9}{'delta':>9}")
for jj, j in enumerate(EX):
    b = np.mean([err(d, 'base')[jj] for d in cache]); t = np.mean([err(d, 'ft_tta')[jj] for d in cache])
    lines.append(f"{C.KP_NAMES[j]:<16}{b:9.2f}{t:9.2f}{(1 - t / b) * 100:+8.1f}%")

base_ps = np.array([err(d, "base").mean() for d in cache])
ft_ps = np.array([err(d, "ft_tta").mean() for d in cache])
diffs = base_ps - ft_ps
t_stat, t_p = stats.ttest_rel(base_ps, ft_ps)
w_stat, w_p = stats.wilcoxon(base_ps, ft_ps)
rng = np.random.default_rng(0)
boot = [rng.choice(diffs, len(diffs)).mean() for _ in range(2000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
lines += ["", f"Paired t-test: t={t_stat:+.2f}, p={t_p:.2e}", f"Wilcoxon: W={w_stat:.0f}, p={w_p:.2e}",
          f"Mean improvement {diffs.mean():+.2f} px (95% CI {lo:+.2f} to {hi:+.2f}); "
          f"ft+TTA better on {np.mean(ft_ps < base_ps) * 100:.1f}% of frames",
          "Note: the validation set also selected the checkpoint, so these are validation scores."]
report = "\n".join(lines)
print(report)
(OUT / "evaluation.txt").write_text(report)

# ---------------- figures ----------------
def draw(ax, img, kps, color):
    ax.imshow(img)
    for i, j in C.SKELETON:
        ax.plot(kps[[i, j], 0], kps[[i, j], 1], "-", color=color, lw=1.5)
    ax.scatter(kps[:, 0], kps[:, 1], s=10, c="red", zorder=3)
    ax.set_xticks([]); ax.set_yticks([])

ranked = sorted(cache, key=lambda d: err(d, "ft_tta").mean())
picks = [ranked[0], ranked[len(ranked) // 3], ranked[2 * len(ranked) // 3], ranked[-1]]
fig, axes = plt.subplots(4, 3, figsize=(12, 16))
for r, (d, lbl) in enumerate(zip(picks, ["best", "good", "hard", "worst"])):
    img = Image.open(d["ip"]).convert("RGB")
    for c, (k, col) in enumerate([("gt", "lime"), ("base", "gray"), ("ft_tta", "lime")]):
        draw(axes[r, c], img, d[k], col)
        if r == 0:
            axes[r, c].set_title({"gt": "GT", **names}[k])
    axes[r, 0].set_ylabel(f"{lbl} ({err(d, 'ft_tta').mean():.1f}px)")
plt.tight_layout(); fig.savefig(OUT / "comparison.png", dpi=100); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
bins = np.linspace(0, 30, 60)
axes[0].hist(E["base"], bins, alpha=.55, color="gray", density=True, label="COCO baseline")
axes[0].hist(E["ft_tta"], bins, alpha=.65, color="tab:green", density=True, label="Fine-tuned + TTA")
axes[0].set_xlabel("per-joint error (px)"); axes[0].legend(); axes[0].set_title("Error distribution")
th = np.linspace(0, 30, 400)
for k, col in [("base", "gray"), ("ft_tta", "tab:green")]:
    axes[1].plot(th, [(E[k] <= t).mean() * 100 for t in th], color=col, lw=2.5, label=names[k])
axes[1].set_xlabel("threshold (px)"); axes[1].set_ylabel("% joints within threshold")
axes[1].legend(); axes[1].set_title("CDF"); axes[1].grid(alpha=.3)
plt.tight_layout(); fig.savefig(OUT / "error_distribution.png", dpi=100); plt.close(fig)

try:
    h = json.load(open(args.history))
    ep = [x["epoch"] for x in h]
    fig, ax = plt.subplots(figsize=(8, 5)); ax2 = ax.twinx()
    ax.plot(ep, [x["train_loss"] for x in h], "o-", color="tab:blue", label="train loss")
    ax2.plot(ep, [x["val_px"] for x in h], "s-", color="tab:orange", label="val error (px)")
    best = ep[int(np.argmin([x["val_px"] for x in h]))]
    ax.axvline(best, color="green", ls="--"); ax.set_xlabel("epoch")
    ax.set_title(f"Training curve (best checkpoint: epoch {best})")
    fig.savefig(OUT / "training_curve.png", dpi=100, bbox_inches="tight"); plt.close(fig)
except FileNotFoundError:
    print("(no history.json -> training curve skipped)")
print(f"\nSaved to {OUT}/")
