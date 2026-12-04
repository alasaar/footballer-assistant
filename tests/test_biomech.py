"""Model-free tests:  python -m pytest -q   (or  python tests/test_biomech.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from footballer.biomech import analyse_shot, angle, motion_window, smooth_seq  # noqa: E402
from footballer.coach import coach  # noqa: E402
from footballer.config import METRICS  # noqa: E402


def synthetic_shot(T=20, strike=12, kick="R"):
    base = np.zeros((17, 2))
    base[[0, 7, 8, 9, 10]] = [[50, 50], [50, 40], [50, 30], [50, 26], [50, 20]]
    base[[1, 2, 3]] = [[55, 50], [55, 62], [55, 74]]
    base[[4, 5, 6]] = [[45, 50], [45, 62], [45, 74]]
    base[[11, 12, 13]] = [[44, 30], [40, 38], [38, 45]]
    base[[14, 15, 16]] = [[56, 30], [60, 38], [62, 45]]
    seq = np.repeat(base[None], T, 0)
    ank = 6 if kick == "R" else 3
    seq[:, ank, 0] += 20 * np.tanh((np.arange(T) - strike) / 1.5)   # foot whips through at the strike
    return seq


def test_angle():
    assert np.isclose(angle(np.array([1, 0.]), np.array([0, 0.]), np.array([0, 1.])), 90)


def test_kick_and_strike():
    for kick in "RL":
        a = analyse_shot(synthetic_shot(kick=kick))
        assert a["kick"] == kick
        assert abs(a["strike"] - 12) <= 1
        assert set(a["metrics"]) == set(METRICS)


def test_mirror_window_symmetry():
    r, l = synthetic_shot(kick="R"), synthetic_shot(kick="L")
    l[..., 0] = 100 - l[..., 0]   # mirror image
    w_r = motion_window(r, "R", 12)
    w_l = motion_window(l[:, [0, 4, 5, 6, 1, 2, 3, 7, 8, 9, 10, 14, 15, 16, 11, 12, 13]], "L", 12)
    assert w_r.shape == w_l.shape == (7, 17, 2)


def test_smoothing_keeps_shape():
    s = synthetic_shot()
    assert smooth_seq(s, np.ones((20, 17)), 0.5).shape == s.shape


def test_coach_rules():
    pct = {m: 50 for m in METRICS}
    assert coach(pct)[0] == []
    pct["trunk_lean"] = 95
    assert [k for k, _ in coach(pct)[0]] == ["trunk_lean"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
