"""Gradio demo: AI Personal Footballer Assistant.

    python app.py                 # local:  http://127.0.0.1:7860
    python app.py --share         # public link (Kaggle / Colab)
"""
import argparse
import html
import inspect
import os
import tempfile

import gradio as gr
from PIL import Image

from footballer import config as C
from footballer import explain as E
from footballer import visuals as V
from footballer.coach import DRILLS, reliability_note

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


def example_frames(name):
    if not name:
        return []
    return [str(p) for p in sorted((EXAMPLES_DIR / name).glob("*.jpg"))]


# ---------------------------------------------------------------- static text
CSS = """
.fa-hero h1 {margin: 0 0 4px 0; font-size: 28px;}
.fa-hero p {margin: 0; opacity: .8; font-size: 15px;}
.fa-steps {display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-top: 6px;}
.fa-step {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 12px 14px;
          background: var(--block-background-fill);}
.fa-step b {display: block; font-size: 14px; margin-bottom: 4px;}
.fa-step span {font-size: 12.5px; opacity: .85; line-height: 1.35;}
.fa-num {display: inline-block; width: 22px; height: 22px; border-radius: 11px; background: #2563eb; color: white;
         text-align: center; font-size: 12px; line-height: 22px; margin-right: 6px; font-weight: 700;}
.fa-explain {border-left: 4px solid #2563eb; padding: 10px 14px; border-radius: 6px; margin-bottom: 8px;
             background: var(--block-background-fill); font-size: 14px; line-height: 1.5;}
.fa-explain b {color: #2563eb;}
.fa-cards {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px;}
.fa-card {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 12px 14px;
          background: var(--block-background-fill);}
.fa-card .k {font-size: 12px; opacity: .7; text-transform: uppercase; letter-spacing: .03em;}
.fa-card .v {font-size: 20px; font-weight: 700; margin-top: 2px;}
.fa-card .s {font-size: 12.5px; opacity: .8; margin-top: 2px;}
.fa-banner {border-radius: 10px; padding: 10px 14px; margin: 8px 0; font-size: 14px;}
.fa-good {background: rgba(22,163,74,.12); border: 1px solid rgba(22,163,74,.5);}
.fa-fair {background: rgba(217,119,6,.12); border: 1px solid rgba(217,119,6,.5);}
.fa-poor {background: rgba(220,38,38,.12); border: 1px solid rgba(220,38,38,.5);}
.fa-tip {border: 1px solid rgba(220,38,38,.45); border-left: 5px solid #dc2626; border-radius: 10px;
         padding: 10px 14px; margin-bottom: 10px; background: var(--block-background-fill);}
.fa-tip .t {font-weight: 700; font-size: 15px;}
.fa-tip .d {font-size: 13.5px; margin-top: 4px; opacity: .9;}
.fa-chip {display: inline-block; border-radius: 999px; padding: 3px 10px; margin: 3px 4px 3px 0; font-size: 13px;
          background: rgba(22,163,74,.14); border: 1px solid rgba(22,163,74,.45);}
.fa-table {width: 100%; border-collapse: collapse; font-size: 13.5px;}
.fa-table td, .fa-table th {padding: 6px 8px; border-bottom: 1px solid var(--border-color-primary); text-align: left;}
.fa-muted {opacity: .7; font-size: 13px;}
.fa-sub {font-size: 13px; opacity: .75; margin: 4px 0 6px 0;}
.fa-gloss {display: grid; grid-template-columns: 190px 1fr; gap: 6px 14px; margin: 0; font-size: 14px;}
.fa-gloss dt {font-weight: 700;} .fa-gloss dd {margin: 0;}
.fa-start {border: 2px dashed var(--border-color-primary); border-radius: 14px; padding: 16px 20px; font-size: 15px;}
.fa-start h3 {margin-top: 0;} .fa-start li {margin-bottom: 6px;}
.fa-summary {border-radius: 14px; padding: 14px 18px; margin-bottom: 10px; font-size: 15.5px; line-height: 1.55;
             background: rgba(37,99,235,.08); border: 1px solid rgba(37,99,235,.35);}
.fa-summary .h, .fa-explain .h, .fa-result .h {font-weight: 700; font-size: 15px; margin-bottom: 4px;}
.fa-summary p, .fa-result p {margin: 4px 0;}
.fa-next {margin: 10px 0 4px 0; font-size: 14.5px;}
.fa-result {border-radius: 10px; padding: 10px 14px; margin: 8px 0; font-size: 14.5px; line-height: 1.5;
            border: 1px solid var(--border-color-primary); background: var(--block-background-fill);}
.fa-result.fa-good {background: rgba(22,163,74,.10); border-color: rgba(22,163,74,.5);}
.fa-result.fa-fair {background: rgba(217,119,6,.10); border-color: rgba(217,119,6,.5);}
.fa-result.fa-poor {background: rgba(220,38,38,.10); border-color: rgba(220,38,38,.5);}
.fa-explain ul, .fa-result ul {margin: 4px 0 0 0; padding-left: 20px;}
.fa-details {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 8px 12px; margin: 8px 0;
             font-size: 14px; background: var(--block-background-fill);}
.fa-details summary {cursor: pointer; font-weight: 600;}
.fa-details > div {margin-top: 6px; line-height: 1.5;}
.fa-mcards {display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px;}
.fa-mcard {border: 1px solid var(--border-color-primary); border-left-width: 5px; border-radius: 12px; padding: 12px 14px;
           background: var(--block-background-fill); font-size: 14px;}
.fa-mcard .t {font-weight: 700; font-size: 15px;} .fa-mcard .v {font-size: 22px; font-weight: 700; margin: 4px 0;}
.fa-mcard .c {line-height: 1.45;} .fa-mcard .fa-details {margin-bottom: 0; font-size: 13.5px;}
.fa-st-typical {border-left-color: #16a34a;} .fa-st-unusual {border-left-color: #2563eb;} .fa-st-tip {border-left-color: #dc2626;}
.fa-tip .row {font-size: 14px; margin-top: 6px; line-height: 1.5;} .fa-tip .drill {background: rgba(37,99,235,.08);
              border-radius: 8px; padding: 6px 10px;}
.fa-h3 {margin: 6px 0 8px 0;} .fa-h4 {margin: 14px 0 2px 0;}
@media (max-width: 900px) {.fa-steps {grid-template-columns: 1fr 1fr;} .fa-gloss {grid-template-columns: 1fr;}}
"""

HERO = """<div class='fa-hero'><h1>⚽ AI Personal Footballer Assistant</h1>
<p>Your personal shooting coach. Show it a short clip of a player taking a shot: it watches how the body moves,
compares the technique with 200 shots by professional footballers, and tells you in plain words what to work on.</p></div>"""

STEPS = [
    ("Tracking", "The AI finds 17 points on the body (knees, ankles, shoulders…) in every frame of the clip."),
    ("Biomechanics", "It works out which foot kicked, the exact moment of contact, and measures 7 things coaches look at."),
    ("Compare with pros", "Each measurement is compared with 200 shots by professional players."),
    ("Pro twin", "It finds the professional shot whose body movement looks most like yours."),
    ("AI coach", "Anything unusual becomes a tip with a practice drill, in plain language."),
]
HOW = ("<div class='fa-sub'>How it works: five steps, each with its own tab in the results</div><div class='fa-steps'>"
       + "".join(f"<div class='fa-step'><b><span class='fa-num'>{i}</span>{t}</b><span>{d}</span></div>"
                 for i, (t, d) in enumerate(STEPS, 1)) + "</div>")

GLOSSARY_HTML = "<dl class='fa-gloss'>" + "".join(
    f"<dt>{html.escape(t)}</dt><dd>{html.escape(d)}</dd>" for t, d in E.GLOSSARY) + "</dl>"

START_HERE = """<div class='fa-start'><h3>👋 Start here</h3><ol>
<li><b>Choose a shot</b> on the left. The quickest way is an <b>example shot</b>: real match footage the AI has never seen.
You can also upload your own frames or a short video.</li>
<li>Press <b>Analyse</b>. It takes a few seconds; you'll see what the AI is doing while it works.</li>
<li>Read the <b>summary</b> that appears here, then go through tabs <b>① to ⑤</b> in order. Each tab explains one step:
what the AI did, what your result means, and how to read the picture.</li></ol>
<p class='fa-muted'>New words? Open <b>📖 What the words mean</b> above.</p></div>"""

EXPLAIN = {
    "track": ("What the AI does here",
              "It looks at every frame of the clip and places 17 points on the body: head, neck, shoulders, elbows, "
              "wrists, hips, knees and ankles. For each point it also says how <b>sure</b> it is. Points it is unsure "
              "about are filled in from the frames just before and after, and the movement is smoothed so small "
              "errors don't jump around."),
    "bio": ("What the AI does here",
            "It finds your <b>kicking foot</b> (the one that moves fastest) and the <b>moment of contact</b> (when that "
            "foot is at its fastest). Around that moment it measures 7 things a coach would look at: how the knees "
            "bend, how upright you are, where your arm is, how far apart your feet are and how fast your foot moves."),
    "bench": ("What the AI does here",
              "It compares each of your 7 measurements with the same measurements from <b>200 shots by professional "
              "players</b> in real matches. For each one you get a <b>percentile</b>: the percentage of pro shots with "
              "a lower value. 50 means right in the middle of the pros."),
    "twin": ("What the AI does here",
             "It compares the movement of your whole body in the moments around contact with all 200 professional "
             "shots, and picks the one that moves most like you. Left-footed shots are mirrored, so left- and "
             "right-footers can be compared fairly."),
    "coach": ("What the AI does here",
              "It turns the comparison into advice. A measurement outside the range where 80% of pros are becomes a "
              "<b>tip</b>, with why it matters and a drill to practise. Measurements close to the typical pro are listed "
              "as <b>strengths</b>. If the AI could not see the player clearly, it gives no advice rather than guess."),
}

HOW_TO_READ = {
    "track": "<ul><li>Five moments of your kick, from just before contact to just after. The <b>blue frame</b> is the "
             "moment your foot hits the ball.</li><li>The <b style='color:#f97316'>orange</b> line is your kicking leg, the "
             "<b style='color:#16a34a'>green</b> line your standing leg, white lines the rest of the body.</li>"
             "<li>The dots are the body points. <b style='color:#16a34a'>Green</b> = the AI is sure, "
             "<b style='color:#ca8a04'>yellow</b> = fairly sure, <b style='color:#dc2626'>red</b> = it is guessing "
             "(the body part is hidden or blurry).</li><li>If the lines don't follow the body, the clip is too hard for the "
             "AI and the measurements in the next tabs will not be reliable.</li></ul>",
    "bio": "<ul><li><b>Left picture:</b> your body at the moment of contact, with the three most important angles "
           "written on it.</li><li><b>Top graph:</b> how much your knees bend over time. 180° is a straight leg. A good "
           "kick usually shows the orange line dipping (the knee bends to load the kick) and then rising quickly "
           "(the leg straightens through the ball).</li><li><b>Bottom graph:</b> how fast your kicking foot moves. The "
           "peak is the moment of contact.</li><li>The shaded part is the <b>wind-up</b> before contact; after the "
           "dashed line is the <b>follow-through</b>.</li></ul>",
    "bench": "<ul><li>Each row is one measurement. The grey bar runs from the lowest pro value (left) to the highest "
             "(right).</li><li>The <b style='color:#16a34a'>green band</b> is where 80% of professionals are. Your dot "
             "inside it means you are within the normal pro range.</li><li>Dot colours: <b style='color:#16a34a'>green</b> "
             "= like most pros, <b style='color:#2563eb'>blue</b> = unusual but still something pros do, "
             "<b style='color:#dc2626'>red</b> = a coaching point.</li><li>Not every measurement has a \"better\" "
             "direction: a dot on the edge is only a problem when it is red.</li></ul>",
    "twin": "<ul><li>Left: you at the moment of contact. Right: the professional at the same moment.</li>"
            "<li>The match it comes from is shown above the picture. The dataset doesn't name the player.</li>"
            "<li>Use it as a reference: look up that moment of the match to watch a professional with a similar "
            "technique.</li></ul>",
}

TECH = {
    "track": "Fine-tuned ViTPose-B (86M parameters) on 3DSP + CrowdPose; heatmap soft-argmax decoding with flip "
             "test-time augmentation; confidence = heatmap peak; low-confidence joints re-interpolated, then a "
             "Savitzky-Golay filter (window 5). Mean error on 400 held-out frames: 3.4 px (COCO baseline: 6.6 px).",
    "bio": "Keypoints are made hip-centred and scaled by mean torso length. Kicking foot = ankle with the highest peak "
           "speed; strike = its peak-speed frame. Angles are averaged over the strike frame ±1 (±40 ms); backswing = "
           "minimum kicking-knee angle in the 6 frames before contact. All measured in 2D image space.",
    "bench": "Percentile = share of the 200 3DSP ground-truth shots with a lower value. Tips fire below the 10th or "
             "above the 90th percentile, in the direction defined per metric.",
    "twin": "Distance = mean L2 distance between normalised 17-point poses over frames −4…+2 around contact, with "
            "left-footed shots mirrored. Closeness compares your twin's distance with the median distance to all "
            "200 pro shots.",
}

PLACEHOLDER = START_HERE


def section(title, body, cls="fa-explain"):
    return f"<div class='{cls}'><div class='h'>{title}</div>{body}</div>"


def details(summary, body):
    return f"<details class='fa-details'><summary>{summary}</summary><div>{body}</div></details>"


def tab_intro(key):
    t, body = EXPLAIN[key]
    return section("🤖 " + t, body)


def tab_footer(key):
    out = ""
    if key in HOW_TO_READ:
        out += details("📊 How to read the picture", HOW_TO_READ[key])
    if key in TECH:
        out += details("🔬 Technical details (for experts)", f"<p class='fa-muted'>{TECH[key]}</p>")
    return out


# ---------------------------------------------------------------- dynamic html
def _who(rep, start=False):
    if rep["player"] == "The player":
        return "The player" if start else "the player"
    return html.escape(rep["player"])


def _foot(a):
    return "right" if a["kick"] == "R" else "left"


def _counts(rep):
    st = [E.status(m, rep) for m in C.METRICS]
    return st.count("typical"), st.count("unusual"), st.count("tip")


def summary_html(fa, rep):
    a, q = rep["analysis"], rep["quality"]
    game, date, _ = fa.pro_info(rep["twins"][0][0])
    t_sec = a["strike"] / rep.get("fps", C.FPS)
    if q["level"] == "poor":
        head = (f"<p>We could not see <b>{_who(rep)}</b> clearly enough to judge the technique. "
                "See tab ① for what the AI saw, and try a clearer clip (tips in the <b>Upload video</b> tab).</p>")
    else:
        typ, unu, tip = _counts(rep)
        head = (f"<p><b>{_who(rep, True)}</b> kicked with the <b>{_foot(a)} foot</b>, and the foot hit the ball "
                f"<b>{t_sec:.2f} seconds</b> into the clip. Out of 7 measurements, <b>{typ + unu}</b> are within the "
                f"range of professional players and <b>{tip}</b> {'is a coaching point' if tip == 1 else 'are coaching points'}.")
        if rep["tips"]:
            k, t = rep["tips"][0]
            head += f" The main thing to work on: <b>{E.METRIC_GUIDE[k]['short'].lower()}</b>."
        head += (f" Your shot moves most like a professional's shot in <b>{html.escape(game)}</b> ({date}).</p>")
    qword = {"good": ("Clear view", "the AI could see the body well"),
             "fair": ("Partly clear", "some body parts were hard to see"),
             "poor": ("Unclear", "too little of the body was visible")}[q["level"]]
    unsure = " (uncertain: unclear view)" if q["level"] == "poor" else ""
    cards = [
        ("Kicking foot", _foot(a).capitalize(), "the foot that moved fastest" + unsure),
        ("Moment of contact", f"{t_sec:.2f} s", f"frame {a['strike'] + 1} of {len(rep['frames'])} in the clip" + unsure),
        ("How well the AI saw you", qword[0], qword[1]),
        ("Coaching points", "–" if q["level"] == "poor" else str(len(rep["tips"])),
         "measurements outside the pro range"),
    ]
    out = "<div class='fa-summary'><div class='h'>📝 Your shot in a nutshell</div>" + head + "</div>"
    out += "<div class='fa-cards'>" + "".join(
        f"<div class='fa-card'><div class='k'>{k}</div><div class='v'>{html.escape(v)}</div>"
        f"<div class='s'>{html.escape(sub)}</div></div>" for k, v, sub in cards) + "</div>"
    nxt = ("Start with tab <b>①</b> to see what the AI saw." if q["level"] == "poor" else
           "Go through tabs <b>①</b> to <b>⑤</b> below to see how the AI got here, or jump to <b>⑤ AI coach</b> for "
           "your tips and drills.")
    return out + f"<div class='fa-next'>👉 {nxt}</div>"


def tracking_html(fa, rep):
    q, clip = rep["quality"], rep["clip"]
    body = f"<p>{E.quality_sentence(rep)}</p>"
    if clip["total"] > len(rep["frames"]):
        body += (f"<p>Your clip had {clip['total']} frames. We used the {len(rep['frames'])} frames around the kick "
                 f"(frames {clip['first']} to {clip['last']}), the same length as the professional clips.</p>")
    else:
        body += f"<p>We analysed all {clip['total']} frames of the clip ({clip['total'] / rep.get('fps', C.FPS):.1f} seconds).</p>"
    if q["unreliable"]:
        names = ", ".join(n.replace("_", " ").replace("L ", "left ").replace("R ", "right ") for n in q["unreliable"])
        body += f"<p>Hard to see at contact: {html.escape(names)}.</p>"
    return section("📋 Your result in plain words", body, f"fa-result fa-{q['level']}")


def biomech_intro(fa, rep):
    a = rep["analysis"]
    t_sec = a["strike"] / rep.get("fps", C.FPS)
    body = (f"<p>You kicked with your <b>{_foot(a)} foot</b>. Your foot hit the ball <b>{t_sec:.2f} seconds</b> into the clip "
            f"(frame {a['strike'] + 1}). The picture and graphs below show what your body was doing; the cards under them "
            "explain each measurement.</p>")
    return section("📋 Your result in plain words", body, "fa-result")


def metric_card(fa, rep, k):
    g = E.METRIC_GUIDE[k]
    v = rep["analysis"]["metrics"][k]
    st = E.status(k, rep)
    icon, word = E.STATUS_WORDS[st]
    real = E.approx_real(k, v)
    val = E.fmt(k, v) + (f" <span class='fa-muted'>({real})</span>" if real else "")
    return (f"<div class='fa-mcard fa-st-{st}'><div class='t'>{g['icon']} {g['short']}</div>"
            f"<div class='v'>{val}</div><div class='c'>{icon} <b>{word}.</b> {html.escape(E.compare_sentence(k, rep))}</div>"
            + details("What is this, and why does it matter?",
                      f"<p><b>What it is:</b> {html.escape(g['what'])}</p><p><b>Why it matters:</b> {html.escape(g['why'])}</p>"
                      f"<p><b>Professional range:</b> {html.escape(E.pro_range(fa, k))}.</p>")
            + "</div>")


def biomech_html(fa, rep):
    return "<div class='fa-mcards'>" + "".join(metric_card(fa, rep, k) for k in C.METRICS) + "</div>"


def bench_intro(fa, rep):
    typ, unu, tip = _counts(rep)
    body = (f"<p>Out of your 7 measurements, <b>{typ}</b> {'is' if typ == 1 else 'are'} just like most professionals, "
            f"<b>{unu}</b> {'is' if unu == 1 else 'are'} unusual but still something pros do, and <b>{tip}</b> "
            f"{'is a coaching point' if tip == 1 else 'are coaching points'}.</p>"
            "<p><b>What is a percentile?</b> Imagine lining up the 200 professional shots from the lowest value to the "
            "highest. Your percentile is how far along that line you would stand: 10 = near the bottom, 50 = in the "
            "middle, 90 = near the top.</p>")
    return section("📋 Your result in plain words", body, "fa-result")


def bench_list(fa, rep):
    rows = []
    for k in C.METRICS:
        icon, word = E.STATUS_WORDS[E.status(k, rep)]
        rows.append(f"<tr><td>{icon}</td><td><b>{E.METRIC_GUIDE[k]['short']}</b><br>"
                    f"<span class='fa-muted'>{html.escape(E.compare_sentence(k, rep))}</span></td>"
                    f"<td>{E.fmt(k, rep['analysis']['metrics'][k])}</td><td class='fa-muted'>{html.escape(E.pro_range(fa, k))}</td></tr>")
    return ("<h4>Each measurement in words</h4><table class='fa-table'><tr><th></th><th>Measurement</th><th>You</th>"
            "<th>Professionals</th></tr>" + "".join(rows) + "</table>")


def twin_html(fa, rep):
    word, med = E.twin_closeness(fa, rep)
    game, date, when = fa.pro_info(rep["twins"][0][0])
    body = (f"<p>Your shot moves most like a professional's shot from <b>{html.escape(game)}</b> on {date} "
            f"({when}). The two movements are <b>{word}</b>.</p><p><b>Why this is useful:</b> it gives you a real "
            "match moment to watch, where a professional used a technique close to yours. Compare the two pictures: "
            "where the professional's body differs from yours is often where the tips in tab ⑤ come from.</p>")
    rows = []
    for rank, (sid, d) in enumerate(rep["twins"], 1):
        g, dt, w = fa.pro_info(sid)
        ratio = d / med
        close = "very similar" if ratio < 0.5 else "similar" if ratio < 0.75 else "loosely similar"
        foot = "right" if fa.pro_db.loc[sid, "kick"] == "R" else "left"
        rows.append(f"<tr><td>{rank}</td><td>{html.escape(g)}</td><td>{dt}</td><td>{w}</td><td>{foot} foot</td>"
                    f"<td>{close}</td></tr>")
    table = ("<h4>Your three closest professional shots</h4><table class='fa-table'><tr><th>#</th><th>Match</th>"
             "<th>Date</th><th>Moment</th><th>Kicked with</th><th>How similar</th></tr>" + "".join(rows) + "</table>")
    return section("📋 Your result in plain words", body, "fa-result"), table


def coach_html(fa, rep):
    m = rep["analysis"]["metrics"]
    q = rep["quality"]
    who = "this shot" if rep["player"] == "The player" else html.escape(rep["player"])
    out = [f"<h3 class='fa-h3'>Coaching for {who} ({_foot(rep['analysis'])}-footed shot)</h3>"]
    if q["level"] == "poor":
        tips = "".join(f"<li>{html.escape(t)}</li>" for t in E.FILMING_TIPS)
        return "".join(out) + section("⚠️ No coaching for this clip",
                                      f"<p>{E.quality_sentence(rep)}</p><p><b>How to film a clip that works:</b></p><ul>{tips}</ul>",
                                      "fa-result fa-poor")
    if rep["tips"]:
        out.append(f"<p>We found <b>{len(rep['tips'])}</b> thing{'s' if len(rep['tips']) > 1 else ''} to work on. "
                   "Each one explains what we saw, why it matters and a drill to practise.</p>")
        for n, (k, tip) in enumerate(rep["tips"], 1):
            g = E.METRIC_GUIDE[k]
            real = E.approx_real(k, m[k])
            seen = f"{g['short']}: {E.fmt(k, m[k])}" + (f" ({real})" if real else "") + ". " + E.compare_sentence(k, rep)
            out.append(f"<div class='fa-tip'><div class='t'>{n}. {g['icon']} {html.escape(tip.split(':')[0])}</div>"
                       f"<div class='row'><b>What we saw:</b> {html.escape(seen)} Most pros are between the 10th and 90th "
                       f"percentile; you are at the {V.pct_label(rep['pct'][k])}.</div>"
                       f"<div class='row'><b>Why it matters:</b> {html.escape(g['why'])}</div>"
                       f"<div class='row'><b>What to do:</b> {html.escape(tip.split(':', 1)[1].strip() if ':' in tip else tip)}</div>"
                       f"<div class='row drill'><b>🏋️ Practice:</b> {html.escape(DRILLS[k].replace('Drill: ', ''))}</div></div>")
    else:
        out.append(section("🎉 Nothing to fix",
                           "<p>All 7 measurements are inside the range where 80% of professionals are. Keep doing what "
                           "you're doing.</p>", "fa-result fa-good"))
    if rep["strengths"]:
        out.append("<h4>👍 Already like the pros</h4><p class='fa-muted'>These measurements are close to the typical "
                   "professional value:</p>" + "".join(
                       f"<span class='fa-chip'>✓ {E.METRIC_GUIDE[s]['short']}</span>" for s in rep["strengths"]))
    note = reliability_note(rep)
    if note:
        out.append(section("⚠️ Keep in mind", f"<p>{html.escape(note)}</p>", "fa-result fa-fair"))
    out.append(details("ℹ️ How much should I trust this?",
                       "<ul><li>The measurements come from <b>one camera view in 2D</b>, so angles change a little "
                       "with where the camera stands. Film from the side for the best results.</li><li>Tips compare you "
                       "with professionals in real matches. Being different from pros isn't always wrong, so treat tips as "
                       "suggestions, not rules.</li><li>This is a student project, not certified coaching or medical "
                       "advice.</li></ul>"))
    return "".join(out)


# ---------------------------------------------------------------- pipeline
def render(fa, rep, progress=None):
    def step(x, msg):
        if progress is not None:
            progress(x, desc=msg)
    img = lambda f: V.fig_to_image(f(fa, rep))
    step(0.55, "Step 2/5 · Measuring your technique…")
    bio = img(V.biomech_figure)
    step(0.7, "Step 3/5 · Comparing with 200 professional shots…")
    bench = img(V.benchmark_figure)
    step(0.8, "Step 4/5 · Looking for your pro twin…")
    twin = img(V.twin_figure)
    twin_intro, twin_table = twin_html(fa, rep)
    step(0.9, "Step 5/5 · Writing your coaching report…")
    card = V.fig_to_image(V.report_card(fa, rep))
    path = os.path.join(tempfile.mkdtemp(), f"shot_report_{rep['player'].replace(' ', '_')}.png")
    card.save(path)
    return (summary_html(fa, rep),
            img(V.tracking_filmstrip), tracking_html(fa, rep),
            biomech_intro(fa, rep), bio, biomech_html(fa, rep),
            bench_intro(fa, rep), bench, bench_list(fa, rep),
            twin_intro, twin, twin_table,
            coach_html(fa, rep),
            card, path, fa.to_json(rep), gr.update(visible=True))


def _run(fn, progress, *args):
    progress(0.05, desc="Loading the AI model…")
    fa = get_assistant()
    progress(0.2, desc="Step 1/5 · Finding the 17 body points in every frame…")
    try:
        rep = fn(fa, *args)
    except ValueError as e:
        raise gr.Error(str(e))
    return render(fa, rep, progress)


def _name(player):
    return (player or "").strip() or "The player"


def run_example(name, player, progress=gr.Progress()):
    if not name:
        raise gr.Error("Pick an example shot first.")
    return _run(lambda fa: fa.analyse_folder(str(EXAMPLES_DIR / name), _name(player)), progress)


def run_frames(files, player, fps, progress=gr.Progress()):
    if not files:
        raise gr.Error("Upload the frames of one shot (at least 8 images, in order).")
    paths = sorted(f if isinstance(f, str) else f.name for f in files)
    return _run(lambda fa: fa.analyse_frames([Image.open(p) for p in paths], _name(player), fps=fps), progress)


def run_video(video, player, crop, seconds, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a short video of the shot.")
    return _run(lambda fa: fa.analyse_video(video, _name(player), crop=crop, max_seconds=seconds), progress)


# ---------------------------------------------------------------- layout
def build_ui():
    blocks_kw = {} if "css" in inspect.signature(gr.Blocks.launch).parameters else {"css": CSS, "theme": THEME}
    with gr.Blocks(title="AI Footballer Assistant", **blocks_kw) as demo:
        gr.HTML(HERO)
        gr.HTML(HOW)
        with gr.Accordion("📖 New to this? What the words mean", open=False):
            gr.HTML(GLOSSARY_HTML)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=330):
                gr.Markdown("### A · Choose a shot")
                player = gr.Textbox(label="Player name (optional)", value="", placeholder="e.g. Ahmed", max_lines=1,
                                    info="Used in the report so you know whose shot it is.")
                with gr.Tabs():
                    with gr.Tab("Example shots"):
                        choices = example_choices()
                        ex = gr.Dropdown(choices, value=(choices or [None])[0], label="Example shot",
                                         info="Real match footage the AI never saw while it was learning. "
                                              "Best place to start.")
                        preview = gr.Gallery(value=example_frames((choices or [None])[0]), columns=5, height=230,
                                             label="The frames of this clip (25 per second)", allow_preview=False)
                        btn_ex = gr.Button("▶ Analyse this shot", variant="primary", size="lg")
                    with gr.Tab("Upload frames"):
                        gr.Markdown("Upload **8 to 40 images of one shot, in order**. The file names must sort in "
                                    "time order (e.g. `001.jpg`, `002.jpg`…). Each image should show one player with "
                                    "the whole body visible.")
                        files = gr.File(file_count="multiple", file_types=["image"], label="Frames")
                        fps = gr.Slider(10, 60, value=25, step=1, label="Frames per second",
                                        info="How many of these images make one second of video (25 for most cameras).")
                        btn_fr = gr.Button("▶ Analyse frames", variant="primary", size="lg")
                    with gr.Tab("Upload video"):
                        gr.HTML("<div class='fa-explain'><div class='h'>🎥 How to film a clip that works</div><ul>"
                                + "".join(f"<li>{html.escape(t)}</li>" for t in E.FILMING_TIPS) + "</ul></div>")
                        vid = gr.Video(label="Your video")
                        crop = gr.Checkbox(value=True, label="Find and follow the player automatically",
                                           info="Recommended. Turn off only if the player already fills the picture.")
                        secs = gr.Slider(1, 5, value=3, step=0.5, label="How many seconds to analyse",
                                         info="Counted from the start of the video. Trim the video so the kick is in this part.")
                        btn_v = gr.Button("▶ Analyse video", variant="primary", size="lg")
            with gr.Column(scale=2, min_width=520):
                gr.Markdown("### B · Your results")
                summary = gr.HTML(PLACEHOLDER)
                results = gr.Column(visible=False)
                with results, gr.Tabs():
                    with gr.Tab("① Tracking"):
                        gr.HTML(tab_intro("track"))
                        track_info = gr.HTML()
                        track_img = gr.Image(show_label=False, interactive=False, type="pil")
                        gr.HTML(tab_footer("track"))
                    with gr.Tab("② Biomechanics"):
                        gr.HTML(tab_intro("bio"))
                        bio_intro = gr.HTML()
                        bio_img = gr.Image(show_label=False, interactive=False, type="pil")
                        gr.HTML("<h4 class='fa-h4'>Your 7 measurements</h4><p class='fa-muted'>Open "
                                "<b>What is this?</b> on any card for a full explanation.</p>")
                        bio_cards = gr.HTML()
                        gr.HTML(tab_footer("bio"))
                    with gr.Tab("③ vs Pros"):
                        gr.HTML(tab_intro("bench"))
                        bench_intro_box = gr.HTML()
                        bench_img = gr.Image(show_label=False, interactive=False, type="pil")
                        bench_rows = gr.HTML()
                        gr.HTML(tab_footer("bench"))
                    with gr.Tab("④ Pro twin"):
                        gr.HTML(tab_intro("twin"))
                        twin_intro = gr.HTML()
                        twin_img = gr.Image(show_label=False, interactive=False, type="pil")
                        twin_table = gr.HTML()
                        gr.HTML(tab_footer("twin"))
                    with gr.Tab("⑤ AI coach"):
                        gr.HTML(tab_intro("coach"))
                        coach_box = gr.HTML()
                    with gr.Tab("📄 Report & data"):
                        gr.HTML(section("What's here",
                                        "<p>A one-page picture of the whole analysis that you can download and share, "
                                        "plus the raw results as JSON (for developers building a mobile app or "
                                        "website on top of this).</p>"))
                        card = gr.Image(show_label=False, interactive=False, type="pil")
                        card_file = gr.File(label="Download the report (PNG image)")
                        with gr.Accordion("JSON output (for developers)", open=False):
                            js = gr.JSON()
        outs = [summary, track_img, track_info, bio_intro, bio_img, bio_cards, bench_intro_box, bench_img, bench_rows,
                twin_intro, twin_img, twin_table, coach_box, card, card_file, js, results]
        ex.change(example_frames, ex, preview)
        btn_ex.click(run_example, [ex, player], outs)
        btn_fr.click(run_frames, [files, player, fps], outs)
        btn_v.click(run_video, [vid, player, crop, secs], outs)
    return demo


THEME = gr.themes.Soft(primary_hue="blue", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), gr.themes.Font("system-ui"), gr.themes.Font("sans-serif")])


def launch(demo, **kw):
    if "css" in inspect.signature(demo.launch).parameters:      # Gradio 6+
        kw.update(css=CSS, theme=THEME)
    demo.queue().launch(**kw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    if a.ckpt:
        os.environ["FOOTBALLER_CKPT"] = a.ckpt
    launch(build_ui(), share=a.share, server_name="0.0.0.0", server_port=a.port)
