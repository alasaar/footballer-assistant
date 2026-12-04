"""One-page shot report card (matplotlib)."""
import io
import textwrap

import matplotlib
import numpy as np
from PIL import Image

from . import config as C


def _draw_pose(ax, img, kps, conf=None, kick=None, title="", low_conf=0.3):
    ax.imshow(img)
    kick_leg = {(4, 5), (5, 6)} if kick == "R" else {(1, 2), (2, 3)}
    for i, j in C.SKELETON:
        on_leg = (i, j) in kick_leg
        ax.plot([kps[i, 0], kps[j, 0]], [kps[i, 1], kps[j, 1]], "-",
                color="orange" if on_leg else "lime", lw=2.5 if on_leg else 1.5)
    c = conf if conf is not None else np.ones(len(kps))
    ax.scatter(kps[:, 0], kps[:, 1], s=22, c=c, cmap="RdYlGn", vmin=low_conf, vmax=1,
               zorder=3, edgecolors="k", linewidths=.4)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])


def report_card(fa, rep, save_path=None, show=False):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    a, seq = rep["analysis"], rep["seq"]
    st = a["strike"]
    fig = plt.figure(figsize=(16, 9))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.1, 1], hspace=.3, wspace=.3)
    fig.suptitle(f"Shot report: {rep['player']}  |  {'right' if a['kick'] == 'R' else 'left'}-footed",
                 fontsize=15, weight="bold")

    _draw_pose(fig.add_subplot(gs[0, 0]), rep["frames"][st], seq[st], rep["conf"][st], a["kick"],
               f"You, strike frame {st + 1}\n(dot colour = model confidence)", fa.low_conf)
    tw = rep["twins"][0][0]
    twin_img = Image.open(fa.data_dir / "pro_frames" / f"{tw}.jpg").convert("RGB")
    _draw_pose(fig.add_subplot(gs[0, 1]), twin_img, fa.pro_kps[tw], None, fa.pro_db.loc[tw, "kick"],
               f"Pro twin: shot {tw}\n{textwrap.shorten(str(fa.pro_db.loc[tw, 'game']), 38)}", fa.low_conf)

    ax = fig.add_subplot(gs[0, 2:])
    names = list(C.METRICS)[::-1]
    p = [rep["pct"][m] for m in names]
    tip_keys = {k for k, _ in rep["tips"]}
    ax.axvspan(10, 90, color="tab:green", alpha=.08, label="pro 10-90% range")
    ax.barh([C.METRICS[m][0] for m in names], p, color=["tab:red" if m in tip_keys else "tab:blue" for m in names])
    for y, m in enumerate(names):
        inside = p[y] > 80
        ax.text(p[y] - 2 if inside else p[y] + 2, y, f"{a['metrics'][m]:.1f} {C.METRICS[m][1]}", va="center",
                ha="right" if inside else "left", fontsize=9, color="white" if inside else "black")
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"percentile vs {len(fa.pro_db)} professional shots")
    ax.set_title("How you compare with the pros (red = coaching point)", fontsize=11)
    ax.legend(loc="lower right", fontsize=8)

    ax = fig.add_subplot(gs[1, :2])
    t = np.arange(len(seq)) + 1
    ax.plot(t, a["curves"]["kick_knee"], "o-", color="orange", label="kicking knee (deg)")
    ax.plot(t, a["curves"]["plant_knee"], "s-", color="tab:green", label="plant knee (deg)")
    ax.plot(t, a["curves"]["lean"], "^-", color="tab:purple", label="trunk lean (deg)")
    ax.axvline(st + 1, color="red", ls="--", label="strike")
    ax2 = ax.twinx()
    ax2.fill_between(t, a["curves"]["foot_speed"], color="gray", alpha=.2)
    ax2.set_ylabel("foot speed (torso/s)", color="gray")
    ax.set_xlabel("frame"); ax.set_ylabel("degrees"); ax.grid(alpha=.3)
    ax.set_title("Shot kinematics over time", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")

    ax = fig.add_subplot(gs[1, 2:]); ax.axis("off")
    wrapped = "\n".join(textwrap.fill(l, 78, subsequent_indent="    ") for l in fa.coach_text(rep).split("\n"))
    ax.text(0, 1, "AI coach\n\n" + wrapped, va="top", family="monospace", fontsize=9)

    if save_path:
        fig.savefig(save_path, dpi=100, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def fig_to_image(fig, dpi=100):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")
