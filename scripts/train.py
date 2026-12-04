"""Fine-tune ViTPose-B on 3DSP (+ CrowdPose).

    python scripts/train.py                     # reproduces the reported model (12 epochs, best = epoch 3)
    python scripts/train.py --epochs 4          # same quality, ~1/3 of the time
"""
import argparse
import json
import math

import _bootstrap  # noqa: F401
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from footballer import config as C
from footballer.data import download_3dsp, download_crowdpose, get_split, load_crowdpose_samples, posture_files
from footballer.dataset import MixedPoseDataset
from footballer.pose import decode_heatmaps, load_vitpose

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--batch-size", type=int, default=8)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--weight-decay", type=float, default=1e-4)
p.add_argument("--oversample", type=int, default=3, help="repeat 3DSP training frames N times")
p.add_argument("--sigma", type=float, default=2.0, help="Gaussian target sigma (heatmap px)")
p.add_argument("--no-crowdpose", action="store_true")
p.add_argument("--workers", type=int, default=2)
p.add_argument("--out", default=str(C.REPO_ROOT / "checkpoints"))
args = p.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"


def make_targets(labels, H, W, sigma):
    xy, vis = labels[..., :2], labels[..., 2]
    B, K = xy.shape[:2]
    ys = torch.arange(H, device=xy.device, dtype=torch.float32).view(1, 1, H, 1)
    xs = torch.arange(W, device=xy.device, dtype=torch.float32).view(1, 1, 1, W)
    cx = xy[..., 0].view(B, K, 1, 1) * (W - 1)
    cy = xy[..., 1].view(B, K, 1, 1) * (H - 1)
    g = torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
    g = g / (g.amax(dim=(2, 3), keepdim=True) + 1e-6)
    return g, (vis > 0).float().view(B, K, 1, 1)


# ---- data ----
download_3dsp()
train_shots, val_shots = get_split()
dsp_train = [pp for s in train_shots for pp in posture_files(s)] * args.oversample
dsp_val = [pp for s in val_shots for pp in posture_files(s)]
crowd = []
if not args.no_crowdpose:
    download_crowdpose()
    crowd = load_crowdpose_samples()
train_dl = DataLoader(MixedPoseDataset(dsp_train, crowd, augment=True), batch_size=args.batch_size,
                      shuffle=True, num_workers=args.workers, drop_last=True)
val_dl = DataLoader(MixedPoseDataset(dsp_val), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
print(f"train: {len(train_dl.dataset)} | val: {len(val_dl.dataset)} | steps/epoch: {len(train_dl)}")

# ---- model: pretrained backbone, re-initialised head ----
model = load_vitpose(device=device, pretrained_only=True)
with torch.no_grad():
    torch.nn.init.normal_(model.head.conv.weight, mean=0.0, std=0.01)
    torch.nn.init.zeros_(model.head.conv.bias)

total, warmup = args.epochs * len(train_dl), len(train_dl)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: s / warmup if s < warmup
    else max(0.1, 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(total - warmup, 1)))))

best, history = float("inf"), []
for epoch in range(1, args.epochs + 1):
    model.train()
    tr = 0.0
    for b in tqdm(train_dl, desc=f"E{epoch}/{args.epochs}"):
        pv, lbl = b["pixel_values"].to(device), b["labels"].to(device)
        ds = torch.zeros(pv.size(0), dtype=torch.long, device=device)
        hm = model(pixel_values=pv, dataset_index=ds).heatmaps
        tgt, msk = make_targets(lbl, hm.size(2), hm.size(3), args.sigma)
        loss = ((hm - tgt) ** 2 * msk).sum() / (msk.sum() * hm.size(2) * hm.size(3) + 1e-6)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        tr += loss.item()
    tr /= len(train_dl)

    model.eval()
    vpx, vn = 0.0, 0
    with torch.no_grad():
        for b in val_dl:
            pv, lbl = b["pixel_values"].to(device), b["labels"].to(device)
            W, H = b["W"].float().to(device), b["H"].float().to(device)
            xy, _ = decode_heatmaps(model(pixel_values=pv).heatmaps)
            dx = (xy[..., 0] - lbl[..., 0]) * W.unsqueeze(-1)
            dy = (xy[..., 1] - lbl[..., 1]) * H.unsqueeze(-1)
            vpx += torch.sqrt(dx ** 2 + dy ** 2).mean().item() * pv.size(0)
            vn += pv.size(0)
    vpx /= vn
    history.append(dict(epoch=epoch, train_loss=tr, val_px=vpx, lr=sched.get_last_lr()[0]))
    print(f"Epoch {epoch}: train_loss={tr:.5f}  val_px={vpx:.2f}  lr={sched.get_last_lr()[0]:.2e}")
    torch.save(model.state_dict(), f"{args.out}/vitpose_B_mix_ep{epoch}.pt")
    if vpx < best:
        best = vpx
        torch.save(model.state_dict(), f"{args.out}/vitpose_B_mix_best.pt")
    json.dump(history, open(f"{args.out}/history.json", "w"), indent=2)

print(f"Best val_px: {best:.2f}  (note: the val set also selects the checkpoint -> report it as a validation score)")
