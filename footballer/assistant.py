"""Shot assistant: frames of one player's shot -> biomechanics, pro benchmark, pro twin, coaching."""
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import config as C
from .biomech import analyse_shot, motion_window, smooth_seq
from .coach import coach, coach_text

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class FootballerAssistant:
    def __init__(self, pose_model=None, data_dir=C.ASSISTANT_DATA, ckpt=None, device=None):
        if pose_model is None:
            from .pose import SoccerPose
            pose_model = SoccerPose(ckpt, device)
        self.pose = pose_model
        self.data_dir = Path(data_dir)
        cfg = json.load(open(self.data_dir / "config.json"))
        self.low_conf = cfg["low_conf"]
        self.smooth = cfg["use_smooth"]
        self.smooth_low_conf = cfg["smooth_low_conf"]
        self.pro_db = pd.read_csv(self.data_dir / "pro_db.csv", dtype={"id": str}).set_index("id")
        z = np.load(self.data_dir / "pro_motion.npz")
        self.pro_windows = {k[2:]: z[k] for k in z.files if k.startswith("w_")}
        self.pro_kps = {k[2:]: z[k] for k in z.files if k.startswith("k_")}

    # ---------------- pipeline ----------------
    def track(self, frames):
        if hasattr(self.pose, "predict_batch"):
            raw, conf = self.pose.predict_batch(frames)
        else:
            out = [self.pose.predict_with_conf(f) for f in frames]
            raw, conf = np.array([o[0] for o in out]), np.array([o[1] for o in out])
        seq = smooth_seq(raw, conf, self.smooth_low_conf) if self.smooth else raw
        return raw, seq, conf

    def percentiles(self, metrics, exclude=None):
        db = self.pro_db.drop(index=exclude, errors="ignore") if exclude else self.pro_db
        return {m: float((db[m] < v).mean() * 100) for m, v in metrics.items()}

    def pro_twins(self, seq, kick, strike, k=3, exclude=None):
        w = motion_window(seq, kick, strike)
        d = {sid: float(np.linalg.norm(w - pw, axis=-1).mean())
             for sid, pw in self.pro_windows.items() if sid != exclude}
        return sorted(d.items(), key=lambda x: x[1])[:k]

    def analyse_frames(self, frames, player="Player", fps=C.FPS, exclude_pro_id=None):
        """frames: list of PIL images = consecutive tight crops of ONE player around a shot."""
        frames = [f.convert("RGB") for f in frames]
        if len(frames) < 8:
            raise ValueError(f"Need at least 8 consecutive frames around the shot (got {len(frames)}).")
        raw, seq, conf = self.track(frames)
        a = analyse_shot(seq, fps=fps)
        pct = self.percentiles(a["metrics"], exclude_pro_id)
        tips, strengths = coach(pct)
        st = a["strike"]
        unreliable = [C.KP_NAMES[j] for j in range(17)
                      if conf[max(0, st - 1):st + 2, j].mean() < self.low_conf]
        return dict(player=player, frames=frames, raw=raw, seq=seq, conf=conf, analysis=a, pct=pct,
                    twins=self.pro_twins(seq, a["kick"], st, exclude=exclude_pro_id),
                    tips=tips, strengths=strengths, unreliable=unreliable)

    def analyse_folder(self, folder, player="Player", fps=C.FPS, max_frames=None, exclude_pro_id=None):
        paths = sorted(p for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith(IMG_EXT))
        paths = paths[:max_frames] if max_frames else paths
        return self.analyse_frames([Image.open(p) for p in paths], player, fps, exclude_pro_id)

    def analyse_video(self, video_path, player="Player", crop=True, max_seconds=3.0):
        from .video import load_player_frames
        frames, fps = load_player_frames(video_path, crop=crop, max_seconds=max_seconds)
        return self.analyse_frames(frames, player, fps=fps)

    # ---------------- outputs ----------------
    def coach_text(self, rep):
        return coach_text(rep, self.pro_db)

    def metrics_table(self, rep):
        a = rep["analysis"]
        tip_keys = {k for k, _ in rep["tips"]}
        rows = []
        for m, (label, unit, meaning) in C.METRICS.items():
            q = self.pro_db[m].quantile([.1, .5, .9]).values
            rows.append({"metric": label, "value": round(a["metrics"][m], 1), "unit": unit,
                         "pro p10-p50-p90": f"{q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f}",
                         "your percentile": round(rep["pct"][m]),
                         "status": "work on" if m in tip_keys else "ok"})
        return pd.DataFrame(rows)

    def to_json(self, rep):
        a = rep["analysis"]
        return dict(player=rep["player"], kick=a["kick"], strike_frame=a["strike"] + 1,
                    metrics={k: round(v, 2) for k, v in a["metrics"].items()},
                    percentiles={k: round(v, 1) for k, v in rep["pct"].items()},
                    tips=[t for _, t in rep["tips"]], strengths=rep["strengths"],
                    pro_twins=[dict(id=s, distance=round(d, 3), game=str(self.pro_db.loc[s, "game"]))
                               for s, d in rep["twins"]],
                    low_confidence_joints=rep["unreliable"])

    def report_card(self, rep, save_path=None, show=False):
        from .report import report_card
        return report_card(self, rep, save_path=save_path, show=show)
