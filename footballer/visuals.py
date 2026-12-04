"""Figures for each assistant feature (used by the app and by the report card)."""
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Arc
from PIL import Image

from . import config as C

INK, QUIET, GRID = "#1f2937", "#6b7280", "#e5e7eb"
ACCENT, KICK, PLANT = "#2563eb", "#f97316", "#16a34a"
GOOD, WARN, BAD = "#16a34a", "#d97706", "#dc2626"
CONF_CMAP = LinearSegmentedColormap.from_list("conf", [BAD, "#facc15", GOOD])

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": QUIET, "xtick.color": QUIET,
    "ytick.color": QUIET, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
})


def kick_leg(kick):
    return [(4, 5), (5, 6)] if kick == "R" else [(1, 2), (2, 3)]


def plant_leg(kick):
    return [(1, 2), (2, 3)] if kick == "R" else [(4, 5), (5, 6)]


def draw_pose(ax, img, kps, conf=None, kick=None, low_conf=0.3, title=None, frame_color=None):
    ax.imshow(img)
    kl, pl = kick_leg(kick), plant_leg(kick)
    for i, j in C.SKELETON:
        color = KICK if (i, j) in kl else PLANT if (i, j) in pl else "white"
        ax.plot(kps[[i, j], 0], kps[[i, j], 1], "-", color=color, lw=2.6 if color != "white" else 1.6,
                solid_capstyle="round", alpha=.95)
    if conf is not None:
        ax.scatter(kps[:, 0], kps[:, 1], s=20, c=np.clip((conf - low_conf) / (1 - low_conf), 0, 1),
                   cmap=CONF_CMAP, vmin=0, vmax=1, zorder=3, edgecolors="black", linewidths=.5)
    else:
        ax.scatter(kps[:, 0], kps[:, 1], s=14, c="white", zorder=3, edgecolors="black", linewidths=.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(frame_color is not None)
        if frame_color:
            sp.set_color(frame_color); sp.set_linewidth(3)
    if title:
        ax.set_title(title, fontsize=10, color=INK)


def ms(rep, frame):
    return int(round((frame - rep["analysis"]["strike"]) * 1000 / rep.get("fps", C.FPS)))


# ---------------- F1 tracking ----------------
def tracking_filmstrip(fa, rep):
    """Five frames around the strike with the tracked skeleton."""
    st, T = rep["analysis"]["strike"], len(rep["seq"])
    idx = sorted(set(int(np.clip(st + d, 0, T - 1)) for d in (-6, -3, 0, 3, 6)))
    fig, axes = plt.subplots(1, len(idx), figsize=(2.4 * len(idx), 3.4))
    axes = np.atleast_1d(axes)
    for ax, f in zip(axes, idx):
        t = ms(rep, f)
        title = "CONTACT" if f == st else f"{abs(t) / 1000:.2f} s {'before' if t < 0 else 'after'}"
        draw_pose(ax, rep["frames"][f], rep["seq"][f], rep["conf"][f], rep["analysis"]["kick"], fa.low_conf,
                  title=title, frame_color=ACCENT if f == st else None)
    fig.text(0.5, 0.02, "Orange line = kicking leg   ·   green line = standing leg   ·   "
             "dot colour: green = AI is sure, yellow = fairly sure, red = guessing",
             ha="center", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


# ---------------- F2 biomechanics ----------------
def _angle_arc(ax, a, b, c, color, label, offset):
    v1, v2 = a - b, c - b
    ang1, ang2 = np.degrees(np.arctan2(v1[1], v1[0])), np.degrees(np.arctan2(v2[1], v2[0]))
    lo, hi = sorted([ang1, ang2])
    if hi - lo > 180:
        lo, hi = hi, lo + 360
    r = 0.35 * min(np.linalg.norm(v1), np.linalg.norm(v2))
    ax.add_patch(Arc(b, 2 * r, 2 * r, theta1=lo, theta2=hi, color=color, lw=2))
    ax.annotate(label, b, xytext=offset, textcoords="offset points", fontsize=9, color="white", weight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc=color, ec="none"))


def draw_kinematics(ax_knee, ax_speed, rep):
    a = rep["analysis"]
    st = a["strike"]
    t = np.array([ms(rep, f) for f in range(len(rep["seq"]))]) / 1000
    kk = a["curves"]["kick_knee"]
    ax_knee.plot(t, kk, "-o", ms=3, color=KICK, label="kicking knee")
    ax_knee.plot(t, a["curves"]["plant_knee"], "-o", ms=3, color=PLANT, label="standing knee")
    ax_knee.set_ylabel("knee angle\n(180° = straight)"); ax_knee.set_ylim(0, 200)
    ax_knee.legend(fontsize=8, frameon=False, loc="lower right")
    lo = max(0, st - 6)
    b = lo + int(np.argmin(kk[lo:st + 1]))
    if b != st:
        ax_knee.annotate("knee most bent\n(loading the kick)", (t[b], kk[b]), xytext=(0, -34),
                         textcoords="offset points", ha="center", fontsize=8, color=KICK,
                         arrowprops=dict(arrowstyle="-", color=KICK, lw=.8))
    sp = a["curves"]["foot_speed"]
    ax_speed.fill_between(t, sp, color=KICK, alpha=.25)
    ax_speed.plot(t, sp, color=KICK, lw=1.5)
    ax_speed.set_ylabel("kicking foot\nspeed"); ax_speed.set_xlabel("seconds before (−) and after (+) contact")
    ax_speed.annotate("fastest = contact", (0, sp[st]), xytext=(8, -4), textcoords="offset points",
                      fontsize=8, color=ACCENT, va="top")
    for ax in (ax_knee, ax_speed):
        ax.axvline(0, color=ACCENT, ls="--", lw=1.2)
        ax.axvspan(t[0], 0, color=GRID, alpha=.25, lw=0)
        ax.grid(axis="y", color=GRID)
    ax_knee.text(t[0], 192, " wind-up", fontsize=8, color=QUIET, va="center")
    ax_knee.text(0, 192, " follow-through", fontsize=8, color=QUIET, va="center")
    ax_knee.tick_params(labelbottom=False)


def biomech_figure(fa, rep):
    a, st = rep["analysis"], rep["analysis"]["strike"]
    seq, m = rep["seq"], a["metrics"]
    fig = plt.figure(figsize=(11, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.6], hspace=.15, wspace=.25)
    ax = fig.add_subplot(gs[:, 0])
    k = seq[st]
    draw_pose(ax, rep["frames"][st], k, None, a["kick"], title="Your body at the moment of contact")
    if a["kick"] == "R":
        kh, kk, ka, ph, pk, pa = 4, 5, 6, 1, 2, 3
    else:
        kh, kk, ka, ph, pk, pa = 1, 2, 3, 4, 5, 6
    _angle_arc(ax, k[kh], k[kk], k[ka], KICK, f"kicking knee {m['strike_knee']:.0f}°", (10, 6))
    _angle_arc(ax, k[ph], k[pk], k[pa], PLANT, f"standing knee {m['plant_knee']:.0f}°", (-96, -14))
    ax.annotate(f"body lean {m['trunk_lean']:.0f}°", k[C.C_SH], xytext=(8, 8), textcoords="offset points",
                fontsize=9, color="white", weight="bold", bbox=dict(boxstyle="round,pad=0.25", fc=ACCENT, ec="none"))
    ax.plot(k[[C.C_HIP, C.C_SH], 0], k[[C.C_HIP, C.C_SH], 1], color=ACCENT, lw=2.5)
    draw_kinematics(fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]), rep)
    fig.axes[1].set_title("How your kick unfolded over time", loc="left")
    return fig


# ---------------- F3 benchmark ----------------
def pct_label(p):
    p = int(round(p))
    if p <= 0:
        return "below all pros"
    if p >= 100:
        return "above all pros"
    suf = "th" if 10 <= p % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(p % 10, "th")
    return f"{p}{suf} percentile"


def draw_benchmark(ax, rep, fa, compact=False):
    names = list(C.METRICS)
    tip_keys = {k for k, _ in rep["tips"]}
    n = len(names)
    for y, mkey in enumerate(names[::-1]):
        p = rep["pct"][mkey]
        label, unit, _ = C.METRICS[mkey]
        ax.plot([0, 100], [y, y], color=GRID, lw=6, solid_capstyle="round", zorder=1)
        ax.plot([10, 90], [y, y], color=GOOD, alpha=.25, lw=6, solid_capstyle="butt", zorder=2)
        ax.plot([50], [y], "|", color=GOOD, ms=10, mew=1.5, zorder=2)
        color = BAD if mkey in tip_keys else GOOD if 25 <= p <= 75 else ACCENT
        ax.scatter([p], [y], s=110, color=color, zorder=3, edgecolors="white", linewidths=1.5, clip_on=False)
        v = rep["analysis"]["metrics"][mkey]
        val = f"{v:.0f}°" if unit == "deg" else f"{v:.1f} {unit}"
        from .explain import METRIC_GUIDE
        ax.text(-3, y, METRIC_GUIDE[mkey]["short"], ha="right", va="center", fontsize=9.5, color=INK)
        ax.text(104, y, f"{val}  ·  {pct_label(p)}", ha="left", va="center", fontsize=9, color=color, weight="bold")
    ax.set_xlim(0, 100); ax.set_ylim(-0.7, n - 0.3)
    ax.set_yticks([]); ax.set_xticks([0, 10, 50, 90, 100])
    ax.set_xticklabels(["0", "10", "typical pro", "90", "100"], fontsize=8)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("where you rank among 200 professional shots (0 = lowest value, 100 = highest)\n"
                  "green band = where 80% of pros are", fontsize=8.5)


def benchmark_figure(fa, rep):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    draw_benchmark(ax, rep, fa)
    fig.subplots_adjust(left=0.2, right=0.72, top=0.95, bottom=0.17)
    return fig


# ---------------- F4 pro twin ----------------
def twin_figure(fa, rep):
    a, st = rep["analysis"], rep["analysis"]["strike"]
    tw = rep["twins"][0][0]
    game, date, when = fa.pro_info(tw)
    twin_img = Image.open(fa.data_dir / "pro_frames" / f"{tw}.jpg").convert("RGB")
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    draw_pose(axes[0], rep["frames"][st], rep["seq"][st], None, a["kick"],
              title=f"{rep['player']}  ·  {'right' if a['kick'] == 'R' else 'left'}-footed")
    draw_pose(axes[1], twin_img, fa.pro_kps[tw], None, fa.pro_db.loc[tw, "kick"],
              title="\n".join(textwrap.wrap(game, 34)) + f"\n{date} · {when}")
    fig.tight_layout()
    return fig


# ---------------- one-page report card (download) ----------------
def report_card(fa, rep, save_path=None):
    from .coach import reliability_note
    a, st = rep["analysis"], rep["analysis"]["strike"]
    tw = rep["twins"][0][0]
    game, date, when = fa.pro_info(tw)
    fig = plt.figure(figsize=(16, 9.5))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=.28)
    top = outer[0].subgridspec(1, 4, width_ratios=[1, 1, .55, 2.2], wspace=.12)
    bottom = outer[1].subgridspec(1, 2, width_ratios=[1.15, 1], wspace=.12)
    fig.suptitle(f"Shot report: {rep['player']}  ·  {'right' if a['kick'] == 'R' else 'left'}-footed shot",
                 fontsize=16, weight="bold", color=INK, x=0.02, ha="left")
    draw_pose(fig.add_subplot(top[0]), rep["frames"][st], rep["seq"][st], rep["conf"][st], a["kick"],
              fa.low_conf, title="You at the strike")
    twin_img = Image.open(fa.data_dir / "pro_frames" / f"{tw}.jpg").convert("RGB")
    draw_pose(fig.add_subplot(top[1]), twin_img, fa.pro_kps[tw], None, fa.pro_db.loc[tw, "kick"],
              title="Your pro twin\n" + "\n".join(textwrap.wrap(game, 26)))
    axb = fig.add_subplot(top[3])
    draw_benchmark(axb, rep, fa)
    axb.set_title("You vs 200 pro shots", loc="left")
    kin = bottom[0].subgridspec(2, 1, hspace=.1)
    draw_kinematics(fig.add_subplot(kin[0]), fig.add_subplot(kin[1]), rep)
    fig.axes[-2].set_title("The kick over time", loc="left")
    ax = fig.add_subplot(bottom[1]); ax.axis("off")
    lines = [("AI coach", 13, "bold", INK)]
    if rep["tips"]:
        lines.append(("Work on", 11, "bold", BAD))
        lines += [("• " + t, 10, "normal", INK) for _, t in rep["tips"]]
    if rep["strengths"]:
        lines.append(("In line with the pros", 11, "bold", GOOD))
        lines.append(("• " + ", ".join(C.METRICS[s][0] for s in rep["strengths"]), 10, "normal", INK))
    note = reliability_note(rep)
    if note:
        lines.append(("Reliability", 11, "bold", WARN))
        lines.append((note, 10, "normal", INK))
    y = 1.0
    for text, size, weight, color in lines:
        for k, part in enumerate(textwrap.wrap(text, 80, subsequent_indent="   ")):
            ax.text(0, y, part, fontsize=size, weight=weight, color=color, va="top", transform=ax.transAxes)
            y -= 0.075 if size <= 10 else 0.095
    if save_path:
        fig.savefig(save_path, dpi=110, bbox_inches="tight")
    return fig


def fig_to_image(fig, dpi=110):
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")
