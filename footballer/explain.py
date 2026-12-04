"""Plain-language explanations for non-expert users: what each number means and why it matters."""
import numpy as np

from . import config as C

TORSO_M = 0.5   # rough adult hip-to-shoulder length, only used for approximate real-world units

# For every metric: what it is, why it matters, and what a higher / lower value means in words.
METRIC_GUIDE = {
    "backswing_knee": dict(
        icon="🦵", short="Knee bend in the backswing",
        what="How much you bend your kicking knee when you pull the leg back, just before the kick. "
             "It is the angle at the knee: 180° is a straight leg, smaller numbers mean a deeper bend.",
        why="Bending the knee is like pulling back a spring: the deeper the bend, the more energy you can release "
            "into the ball.",
        higher="bend the knee less", lower="bend the knee more"),
    "strike_knee": dict(
        icon="🎯", short="Kicking leg at contact",
        what="How straight your kicking leg is at the moment your foot hits the ball (180° = fully straight).",
        why="Professionals usually snap the leg almost straight through the ball. A leg that is still bent at contact "
            "has not released all its power yet.",
        higher="have a straighter leg", lower="have a more bent leg"),
    "plant_knee": dict(
        icon="🧍", short="Standing leg at contact",
        what="How bent your standing (non-kicking) leg is when you hit the ball. This leg is called the plant leg.",
        why="A slight bend keeps you balanced and lets you lean over the ball. A very bent leg usually means you "
            "reached for the ball; a locked straight leg makes the body stiff.",
        higher="keep the standing leg straighter", lower="bend the standing leg more"),
    "trunk_lean": dict(
        icon="↗️", short="Upper-body lean",
        what="How far your upper body tilts away from upright at contact (0° = perfectly upright). "
             "From one camera we can see the size of the tilt, but not always whether it is forwards, backwards "
             "or sideways.",
        why="Leaning far back is the classic reason shots fly over the bar. Keeping your chest over the ball keeps "
            "the shot low and controlled.",
        higher="lean more", lower="stay more upright"),
    "balance_arm": dict(
        icon="💪", short="Balance arm",
        what="How far your opposite arm (the arm on the other side from your kicking leg) is swung out from your "
             "body at contact. 0° = arm against the body, 90° = arm straight out to the side.",
        why="The kicking leg makes the body rotate. Throwing the opposite arm out balances that rotation, like a "
            "tightrope walker's pole.",
        higher="hold the arm further out", lower="keep the arm closer to the body"),
    "stance": dict(
        icon="👣", short="Distance between the feet",
        what="How far apart your feet are at contact. We measure it in torso lengths (your hip-to-shoulder "
             "distance), so the result is the same whether the camera is near or far.",
        why="Planting the standing foot next to the ball lets the hips turn into the shot. Feet too close or too far "
            "apart cost balance and power.",
        higher="have the feet further apart", lower="have the feet closer together"),
    "foot_speed": dict(
        icon="⚡", short="Kicking foot speed",
        what="The top speed of your kicking foot, measured relative to your hips. Unit: torso lengths per second "
             "(how many of your own hip-to-shoulder lengths the foot travels in one second).",
        why="Foot speed is the biggest single factor behind how hard the ball is struck.",
        higher="move the foot faster", lower="move the foot slower"),
}

GLOSSARY = [
    ("Pose estimation", "An AI technique that finds a person's body parts in an image. Our model was trained "
                        "specifically on football shots."),
    ("Keypoints / joints", "The 17 body points the model looks for: head, neck, shoulders, elbows, wrists, hips, "
                           "knees and ankles, plus centre points of the hips, body and shoulders."),
    ("Confidence", "How sure the model is about each point, from 0 to 1. Low confidence usually means the body part "
                   "is hidden, blurry or out of the picture."),
    ("Strike", "The moment the foot hits the ball. We find it as the frame where the kicking foot is moving fastest."),
    ("Kicking leg / plant leg", "The kicking leg swings at the ball; the plant (standing) leg stays on the ground "
                                "next to it."),
    ("Torso length", "The distance from the middle of your hips to the middle of your shoulders. We use it as a "
                     "ruler, so results don't depend on how far away the camera was."),
    ("Percentile", "Your position among the 200 professional shots. 70th percentile = your value is higher than "
                   "70% of the pros."),
    ("Pro range", "The values of the middle 80% of professionals (10th to 90th percentile). Inside it = normal for a "
                  "pro; outside it = unusual, and on some measures a coaching point."),
    ("Pro twin", "The professional shot whose body movement around the strike is most similar to yours."),
    ("3DSP dataset", "3D Shot Posture dataset: 200 shots by professional players from Premier League TV broadcasts, "
                     "with every body point labelled by hand. It is what our model learned from and what you are "
                     "compared against."),
    ("Frame", "One still image of a video. Our clips run at 25 frames per second, so one frame = 40 milliseconds."),
]

FILMING_TIPS = [
    "Film from the side, roughly level with the player (not from behind or above).",
    "Keep the whole body in the picture, from head to feet, the whole time.",
    "Only one player near the ball, so the app follows the right person.",
    "Good light and a steady camera; slow motion is fine.",
    "1 to 3 seconds is enough: a moment before the kick until just after.",
]


def fmt(metric, v):
    unit = C.METRICS[metric][1]
    return f"{v:.0f}°" if unit == "deg" else f"{v:.1f} torso lengths" if unit == "torso" else f"{v:.0f} torso lengths/s"


def approx_real(metric, v):
    """Rough real-world translation, clearly labelled as an estimate."""
    if metric == "stance":
        return f"roughly {v * TORSO_M * 100:.0f} cm"
    if metric == "foot_speed":
        return f"roughly {v * TORSO_M:.0f} m/s ({v * TORSO_M * 3.6:.0f} km/h)"
    return None


def status(metric, rep):
    """'tip' | 'typical' | 'unusual' for a metric in this report."""
    if metric in {k for k, _ in rep["tips"]}:
        return "tip"
    p = rep["pct"][metric]
    return "typical" if 25 <= p <= 75 else "unusual"


STATUS_WORDS = {"tip": ("⚠️", "Coaching point"), "typical": ("✅", "Like most pros"),
                "unusual": ("🔵", "Unusual, but still within what pros do")}


def compare_sentence(metric, rep):
    p = rep["pct"][metric]
    g = METRIC_GUIDE[metric]
    if p >= 50:
        share, word = round(p), g["higher"]
    else:
        share, word = round(100 - p), g["lower"]
    share = min(max(share, 1), 100)
    if share >= 100:
        return f"You {word} than every one of the 200 pro shots."
    return f"You {word} than {share}% of the 200 pro shots."


def pro_range(fa, metric):
    q = fa.pro_db[metric].quantile([.1, .5, .9]).values
    return f"most pros: {fmt(metric, q[0])} to {fmt(metric, q[2])} (typical {fmt(metric, q[1])})"


def quality_sentence(rep):
    q = rep["quality"]
    n_ok = len(C.EXACT) - len(q["unreliable"])
    base = f"At the moment of the strike the model could clearly see {n_ok} of the 12 arm and leg joints. "
    if q["level"] == "good":
        return base + "That is a clear view, so the measurements are trustworthy."
    if q["level"] == "fair":
        return base + "Some body parts were hard to see, so treat measurements that use them with care."
    return base + ("That is too few to measure the technique reliably, so we don't give coaching for this clip. "
                   "Try a clip where the whole body is clearly visible.")


def twin_closeness(fa, rep):
    """Share of pro shots that are further from you than your twin (always high) + a word for how close it is."""
    from .biomech import motion_window
    a = rep["analysis"]
    w = motion_window(rep["seq"], a["kick"], a["strike"])
    d = np.array([np.linalg.norm(w - pw, axis=-1).mean() for pw in fa.pro_windows.values()])
    best = rep["twins"][0][1]
    ratio = best / np.median(d)
    word = "very similar" if ratio < 0.5 else "similar" if ratio < 0.75 else "loosely similar"
    return word, float(np.median(d))
