"""Gradio demo: AI Personal Footballer Assistant.

    python app.py                 # local:  http://127.0.0.1:7860
    python app.py --share         # public link (Kaggle / Colab)
"""
import argparse
import os
from pathlib import Path

import gradio as gr
from PIL import Image

from footballer import config as C
from footballer.report import fig_to_image

EXAMPLES_DIR = C.REPO_ROOT / "examples"
_ASSISTANT = None


def get_assistant():
    global _ASSISTANT
    if _ASSISTANT is None:
        from footballer.assistant import FootballerAssistant
        _ASSISTANT = FootballerAssistant(ckpt=os.environ.get("FOOTBALLER_CKPT"))
    return _ASSISTANT


def example_choices():
    return sorted(p.name for p in EXAMPLES_DIR.glob("*") if p.is_dir()) if EXAMPLES_DIR.exists() else []


def _render(rep, fa):
    card = fig_to_image(fa.report_card(rep))
    text = fa.coach_text(rep)
    md = "### AI coach\n" + "\n".join(
        f"- {l.strip()[2:]}" if l.strip().startswith("- ") else f"\n{l}" for l in text.split("\n"))
    return card, md, fa.metrics_table(rep), fa.to_json(rep)


def run_example(name, player):
    if not name:
        raise gr.Error("Pick an example shot first.")
    fa = get_assistant()
    return _render(fa.analyse_folder(str(EXAMPLES_DIR / name), player or "Player"), fa)


def run_frames(files, player, fps):
    if not files:
        raise gr.Error("Upload the frames of one shot (8+ images, in order).")
    paths = sorted(f if isinstance(f, str) else f.name for f in files)
    fa = get_assistant()
    try:
        rep = fa.analyse_frames([Image.open(p) for p in paths], player or "Player", fps=fps)
    except ValueError as e:
        raise gr.Error(str(e))
    return _render(rep, fa)


def run_video(video, player, crop, seconds):
    if not video:
        raise gr.Error("Upload a short video of the shot.")
    fa = get_assistant()
    try:
        rep = fa.analyse_video(video, player or "Player", crop=crop, max_seconds=seconds)
    except ValueError as e:
        raise gr.Error(str(e))
    return _render(rep, fa)


def build_ui():
    with gr.Blocks(title="AI Footballer Assistant") as demo:
        gr.Markdown(
            "# ⚽ AI Personal Footballer Assistant\n"
            "Fine-tuned ViTPose tracks the player through the shot. The assistant then measures shooting "
            "biomechanics, compares them with **200 professional shots**, finds your **pro twin** and gives "
            "coaching tips.\n\n"
            "*Input: about 20 consecutive frames (25 fps) around the shot, each a crop of one player. "
            "Measurements come from a single 2D camera view.*")
        player = gr.Textbox(label="Player name", value="Player", max_lines=1)
        with gr.Tabs():
            with gr.Tab("Example shots"):
                ex = gr.Dropdown(example_choices(), label="Unseen 3DSP test shot",
                                 value=(example_choices() or [None])[0])
                btn_ex = gr.Button("Analyse shot", variant="primary")
            with gr.Tab("Upload frames"):
                files = gr.File(file_count="multiple", file_types=["image"],
                                label="Player crops, in order (file names sort chronologically)")
                fps = gr.Slider(10, 60, value=25, step=1, label="Frame rate (fps)")
                btn_fr = gr.Button("Analyse frames", variant="primary")
            with gr.Tab("Upload video"):
                vid = gr.Video(label="Short clip of the shot (1-3 s)")
                crop = gr.Checkbox(value=True, label="Detect and crop the player automatically (YOLO)")
                secs = gr.Slider(1, 5, value=3, step=0.5, label="Seconds to analyse")
                btn_v = gr.Button("Analyse video", variant="primary")
        card = gr.Image(label="Shot report card", type="pil")
        with gr.Row():
            coach_md = gr.Markdown()
            table = gr.Dataframe(label="Metrics vs professionals", wrap=True)
        js = gr.JSON(label="JSON (for app / API integration)")
        outs = [card, coach_md, table, js]
        btn_ex.click(run_example, [ex, player], outs)
        btn_fr.click(run_frames, [files, player, fps], outs)
        btn_v.click(run_video, [vid, player, crop, secs], outs)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    if a.ckpt:
        os.environ["FOOTBALLER_CKPT"] = a.ckpt
    build_ui().queue().launch(share=a.share, server_name="0.0.0.0", server_port=a.port)
