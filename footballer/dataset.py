"""PyTorch training dataset: 3DSP crops + CrowdPose person boxes."""
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import config as C
from .data import image_for, load_gt
from .pose import preprocess


class MixedPoseDataset(Dataset):
    """Labels are (17,3) = (x/W, y/H, visibility) in crop coordinates."""

    def __init__(self, dsp_samples, crowd_samples=(), augment=False):
        self.dsp, self.crowd, self.augment = list(dsp_samples), list(crowd_samples), augment

    def __len__(self):
        return len(self.dsp) + len(self.crowd)

    def __getitem__(self, idx):
        if idx < len(self.dsp):
            pp = self.dsp[idx]
            img = Image.open(image_for(pp)).convert("RGB")
            W, H = img.size
            lbl = torch.tensor([[x / W, y / H, 2.0] for x, y in load_gt(pp)], dtype=torch.float32)
        else:
            ip, (x, y, w, h), kps = self.crowd[idx - len(self.dsp)]
            img = Image.open(ip).convert("RGB").crop((int(x), int(y), int(x + w), int(y + h)))
            W, H = float(w), float(h)
            lbl = torch.tensor([[(px - x) / W, (py - y) / H, 2.0] if v > 0 else [0.0, 0.0, 0.0]
                                for px, py, v in kps], dtype=torch.float32)
        pv = preprocess(img)
        if self.augment and torch.rand(1).item() < 0.5:          # horizontal flip with L/R swap
            pv = torch.flip(pv, dims=[-1])
            lbl_f = torch.zeros_like(lbl)
            for i in range(17):
                j = C.FLIP[i]
                lbl_f[j] = lbl[i]
                lbl_f[j, 0] = 1.0 - lbl[i, 0]
            lbl = lbl_f
        return {"pixel_values": pv, "labels": lbl, "W": float(W), "H": float(H)}
