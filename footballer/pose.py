"""Fine-tuned ViTPose-B wrapper: image crop(s) of a player -> 17 keypoints (+ confidence)."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import VitPoseForPoseEstimation

from . import config as C

_MEAN = np.array(C.MEAN, dtype=np.float32)
_STD = np.array(C.STD, dtype=np.float32)


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def repack_extracted_checkpoint(folder, out_path=None):
    """Kaggle datasets unzip a .pt (torch zip format) into a folder; rebuild the .pt file from it."""
    import zipfile
    folder = Path(folder)
    pkl = next(folder.rglob("data.pkl"), None)
    if pkl is None:
        raise FileNotFoundError(f"{folder} is a folder but does not look like an extracted torch checkpoint")
    root = pkl.parent
    out_path = Path(out_path or C.REPO_ROOT / "checkpoints" / f"{root.name}.pt")
    if not out_path.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_STORED) as z:
            for f in root.rglob("*"):
                if f.is_file():
                    z.write(f, f"{root.name}/{f.relative_to(root).as_posix()}")
    return out_path


def resolve_checkpoint(path=None):
    """Explicit path -> $FOOTBALLER_CKPT / checkpoints/ -> download from $FOOTBALLER_HF_REPO.
    A folder (a .pt that Kaggle auto-extracted) is repacked automatically."""
    path = Path(path) if path else C.CHECKPOINT
    if path.is_dir():
        return repack_extracted_checkpoint(path)
    if path.exists():
        return path
    if C.HF_REPO:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(C.HF_REPO, C.HF_FILENAME, local_dir=path.parent))
    raise FileNotFoundError(
        f"Checkpoint not found at {path}. Put vitpose_B_mix_best.pt in checkpoints/, "
        "set FOOTBALLER_CKPT=/path/to/file.pt, or set FOOTBALLER_HF_REPO=user/repo to download it.")


def preprocess(img: Image.Image) -> torch.Tensor:
    arr = np.array(img.convert("RGB").resize((C.INPUT_W, C.INPUT_H), Image.BILINEAR), dtype=np.float32) / 255.0
    arr = (arr - _MEAN) / _STD
    return torch.from_numpy(arr).permute(2, 0, 1).float()


def decode_heatmaps(hm: torch.Tensor):
    """Soft-argmax decoding -> normalised (B,K,2) coords in [0,1] and (B,K) peak confidence."""
    B, K, Hh, Ww = hm.shape
    conf = hm.view(B, K, -1).max(-1).values.clamp(0, 1)
    prob = torch.softmax(hm.view(B, K, -1) * 100.0, dim=-1).view(B, K, Hh, Ww)
    xr = torch.arange(Ww, device=hm.device, dtype=hm.dtype)
    yr = torch.arange(Hh, device=hm.device, dtype=hm.dtype)
    x = (prob.sum(2) * xr).sum(-1) / (Ww - 1)
    y = (prob.sum(3) * yr).sum(-1) / (Hh - 1)
    return torch.stack([x, y], -1), conf


def load_vitpose(ckpt=None, device=None, pretrained_only=False):
    device = device or default_device()
    model = VitPoseForPoseEstimation.from_pretrained(C.MODEL_ID).to(device)
    if not pretrained_only:
        model.load_state_dict(torch.load(resolve_checkpoint(ckpt), map_location=device))
    return model.eval()


class SoccerPose:
    def __init__(self, ckpt_path=None, device=None, model=None):
        self.device = device or default_device()
        self.model = model if model is not None else load_vitpose(ckpt_path, self.device)

    @torch.no_grad()
    def predict_batch(self, images, tta=True, batch_size=16):
        """images: list of PIL crops -> (N,17,2) pixel keypoints, (N,17) confidence."""
        kps, confs = [], []
        for i in range(0, len(images), batch_size):
            chunk = images[i:i + batch_size]
            pv = torch.stack([preprocess(im) for im in chunk]).to(self.device)
            hm = self.model(pixel_values=pv).heatmaps
            if tta:
                hm_f = torch.flip(self.model(pixel_values=torch.flip(pv, dims=[-1])).heatmaps, dims=[-1])
                hm = (hm + hm_f[:, C.FLIP_INV]) / 2.0
            xy, conf = decode_heatmaps(hm)
            sizes = torch.tensor([im.size for im in chunk], dtype=xy.dtype, device=xy.device)  # (B,2) = (W,H)
            kps.append((xy * sizes[:, None, :]).cpu().numpy())
            confs.append(conf.cpu().numpy())
        return np.concatenate(kps), np.concatenate(confs)

    def predict_with_conf(self, image, tta=True):
        k, c = self.predict_batch([image], tta=tta)
        return k[0], c[0]

    def predict(self, image, tta=False):
        """Backward compatible with the original infer.py: (17,2) pixel keypoints."""
        return self.predict_with_conf(image, tta=tta)[0]
