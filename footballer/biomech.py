"""Biomechanics: kicking foot, strike frame and joint-angle metrics from a 2D keypoint sequence."""
import numpy as np
from scipy.signal import savgol_filter

from .config import (FPS, FLIP, MOTION_WINDOW, C_HIP, L_HIP, L_KNEE, L_ANK, R_HIP, R_KNEE, R_ANK,
                     C_SH, R_SH, R_EL, L_SH, L_EL)


def angle(a, b, c):
    """Angle ABC in degrees (vectorised over leading dims)."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def normalise(seq):
    """Hip-centred, torso-length-scaled pose: invariant to crop position and zoom."""
    torso = np.linalg.norm(seq[:, C_SH] - seq[:, C_HIP], axis=-1).mean()
    return (seq - seq[:, C_HIP:C_HIP + 1]) / (torso + 1e-9)


def smooth_seq(seq, conf=None, low_conf=None, window=5, order=2):
    """Re-interpolate low-confidence joints from neighbouring frames, then Savitzky-Golay smooth."""
    seq = np.array(seq, dtype=float, copy=True)
    T = len(seq)
    if low_conf is not None and conf is not None:
        t = np.arange(T)
        for j in range(seq.shape[1]):
            good = conf[:, j] >= low_conf
            if 2 <= good.sum() < T:
                for c in range(2):
                    seq[~good, j, c] = np.interp(t[~good], t[good], seq[good, j, c])
    if T >= window:
        seq = savgol_filter(seq, window, order, axis=0, mode="interp")
    return seq


def analyse_shot(seq, fps=FPS):
    """seq: (T,17,2) keypoints of one shot -> dict(kick, strike, metrics, curves)."""
    seq = np.asarray(seq, dtype=float)
    T = len(seq)
    if T < 8:
        raise ValueError("Need at least 8 frames.")
    n = normalise(seq)
    speed = {s: np.r_[0, np.linalg.norm(np.diff(n[:, a], axis=0), axis=-1)]
             for s, a in [("L", L_ANK), ("R", R_ANK)]}
    lo, hi = 2, T - 2                                   # ignore clip edges
    kick = "R" if speed["R"][lo:hi].max() >= speed["L"][lo:hi].max() else "L"
    strike = lo + int(np.argmax(speed[kick][lo:hi]))

    if kick == "R":
        kh, kk, ka, ph, pk, pa, ash, ael = R_HIP, R_KNEE, R_ANK, L_HIP, L_KNEE, L_ANK, L_SH, L_EL
    else:
        kh, kk, ka, ph, pk, pa, ash, ael = L_HIP, L_KNEE, L_ANK, R_HIP, R_KNEE, R_ANK, R_SH, R_EL
    kick_knee = angle(seq[:, kh], seq[:, kk], seq[:, ka])
    plant_knee = angle(seq[:, ph], seq[:, pk], seq[:, pa])
    trunk = seq[:, C_SH] - seq[:, C_HIP]
    lean = np.degrees(np.arctan2(np.abs(trunk[:, 0]), -trunk[:, 1]))
    arm = angle(seq[:, ael], seq[:, ash], seq[:, C_HIP])
    stance = np.linalg.norm(n[:, L_ANK] - n[:, R_ANK], axis=-1)
    pre = slice(max(0, strike - 6), strike + 1)
    at = slice(max(0, strike - 1), strike + 2)         # strike ±1 frame -> robust to jitter

    metrics = dict(
        backswing_knee=float(kick_knee[pre].min()),
        strike_knee=float(kick_knee[at].mean()),
        plant_knee=float(plant_knee[at].mean()),
        trunk_lean=float(lean[at].mean()),
        balance_arm=float(arm[at].mean()),
        stance=float(stance[at].mean()),
        foot_speed=float(speed[kick].max() * fps),
    )
    curves = dict(kick_knee=kick_knee, plant_knee=plant_knee, lean=lean, foot_speed=speed[kick] * fps)
    return dict(kick=kick, strike=strike, metrics=metrics, curves=curves)


def motion_window(seq, kick, strike, win=MOTION_WINDOW):
    """Normalised pose window around the strike, mirrored so every shot is 'right-footed'."""
    n = normalise(np.asarray(seq, dtype=float))
    if kick == "L":
        n = n[:, FLIP].copy()
        n[..., 0] *= -1
    idx = np.clip(np.arange(strike + win[0], strike + win[1]), 0, len(n) - 1)
    return n[idx]
