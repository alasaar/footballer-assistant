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


def coach_text(rep, pro_db):
    a, m = rep["analysis"], rep["analysis"]["metrics"]
    lines = [f"{rep['player']}: {'right' if a['kick'] == 'R' else 'left'}-footed shot, strike at frame {a['strike'] + 1}."]
    if rep["strengths"]:
        lines.append("In line with the pros: " + ", ".join(METRICS[s][0].lower() for s in rep["strengths"]) + ".")
    if rep["tips"]:
        lines.append("Work on:")
        lines += [f"  - {t}  ({METRICS[k][0]} = {fmt_value(k, m[k])}, pro percentile {rep['pct'][k]:.0f})"
                  for k, t in rep["tips"]]
    else:
        lines.append("No metric outside the professional 10-90% range. Solid technique.")
    tw = rep["twins"][0][0]
    lines.append(f"Pro twin: shot {tw} ({pro_db.loc[tw, 'game']}, half {pro_db.loc[tw, 'time']}).")
    if rep["unreliable"]:
        lines.append(f"Note: low model confidence at strike for {', '.join(rep['unreliable'])}; "
                     "related advice is less certain.")
    return "\n".join(lines)
