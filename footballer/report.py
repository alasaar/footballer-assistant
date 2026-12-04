"""One-page shot report card (kept for backward compatibility; drawing lives in visuals.py)."""
from .visuals import fig_to_image, report_card as _report_card  # noqa: F401


def report_card(fa, rep, save_path=None, show=False):
    fig = _report_card(fa, rep, save_path=save_path)
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return fig
