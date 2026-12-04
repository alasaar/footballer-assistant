"""Rule-based coaching: tips fire when a metric is outside the pros' 10th-90th percentile."""
from .config import METRICS

RULES = {   # metric: (which side triggers, message if too LOW, message if too HIGH)
    "backswing_knee": ("low", None,
                       "Short backswing: bend the kicking knee more before you strike to load the leg; it is the main source of power."),
    "strike_knee":    ("low", None,
                       "Kicking leg still bent at contact: extend the knee through the ball for a cleaner, firmer strike."),
    "plant_knee":     ("both", "Plant leg is very bent: you may be over-reaching for the ball; plant closer to it.",
                       "Plant leg is locked straight: keep a slight bend in the support knee for balance and control."),
    "trunk_lean":     ("high", None,
                       "Large trunk lean at contact: keep your chest over the ball. Leaning away is the classic cause of shots flying over the bar."),
    "balance_arm":    ("low", None,
                       "Opposite arm tucked in: swing it out to the side to counter-balance the kicking leg."),
    "stance":         ("both", "Feet very close at contact: plant next to the ball, not behind it, so your hips can rotate.",
                       "Very wide stance at contact: you may be stretching; take a shorter final stride."),
    "foot_speed":     ("low", None,
                       "Foot speed is lower than most pros: work on hip flexor power and a quicker leg whip."),
}


DRILLS = {   # one practice suggestion per metric
    "backswing_knee": "Drill: 10 slow-motion strikes, pausing with the heel high behind you before each kick.",
    "strike_knee": "Drill: volleys off a partner's hand toss, focusing on a straight leg through contact.",
    "plant_knee": "Drill: mark a spot beside the ball with a cone and practise planting there with a soft knee.",
    "trunk_lean": "Drill: shoot at a low target (under a rope or bench) with your chest over the ball.",
    "balance_arm": "Drill: shadow-kick in front of a mirror with your opposite arm out wide.",
    "stance": "Drill: place a cone one foot-width beside the ball and plant on it for 20 shots.",
    "foot_speed": "Drill: resistance-band leg swings, 3 sets of 12, then 10 full-power shots.",
}


def coach(pct, low=10, high=90):
    tips, strengths = [], []
    for m, (side, low_msg, high_msg) in RULES.items():
        p = pct[m]
        if p < low and side in ("low", "both"):
            tips.append((m, low_msg or high_msg))
        elif p > high and side in ("high", "both"):
            tips.append((m, high_msg))
        elif 25 <= p <= 75:
            strengths.append(m)
    return tips, strengths


def fmt_value(metric, value):
    unit = METRICS[metric][1]
    return f"{value:.0f} {unit}" if unit == "deg" else f"{value:.1f} {unit}"


def reliability_note(rep):
    q = rep.get("quality")
    if not q:
        return None
    if q["level"] == "poor":
        return ("The model could not see the player clearly at the strike "
                f"({len(q['unreliable'])} of 12 limb joints uncertain), so no coaching is given. "
                "Use a closer, sharper clip where the whole body is visible.")
    if q["unreliable"]:
        names = ", ".join(n.replace("_", " ") for n in q["unreliable"])
        return f"Less certain joints at the strike: {names}. Advice involving them is less reliable."
    return None


def coach_text(rep, fa):
    a, m = rep["analysis"], rep["analysis"]["metrics"]
    lines = [f"{rep['player']}: {'right' if a['kick'] == 'R' else 'left'}-footed shot, strike at frame {a['strike'] + 1}."]
    note = reliability_note(rep)
    if rep.get("quality", {}).get("level") == "poor":
        return "\n".join(lines + [note])
    if rep["strengths"]:
        lines.append("In line with the pros: " + ", ".join(METRICS[s][0].lower() for s in rep["strengths"]) + ".")
    if rep["tips"]:
        lines.append("Work on:")
        lines += [f"  - {t}  ({METRICS[k][0]} = {fmt_value(k, m[k])}, pro percentile {rep['pct'][k]:.0f})"
                  for k, t in rep["tips"]]
    else:
        lines.append("No metric outside the professional 10-90% range. Solid technique.")
    game, date, when = fa.pro_info(rep["twins"][0][0])
    lines.append(f"Pro twin: {game} ({date}, {when}).")
    if note:
        lines.append("Note: " + note)
    return "\n".join(lines)
