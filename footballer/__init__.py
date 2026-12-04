"""AI-driven Personal Footballer Assistant."""
from .config import KP_NAMES, METRICS
from .biomech import analyse_shot

__all__ = ["KP_NAMES", "METRICS", "analyse_shot", "SoccerPose", "FootballerAssistant"]


def __getattr__(name):            # lazy imports so torch is only loaded when needed
    if name == "SoccerPose":
        from .pose import SoccerPose
        return SoccerPose
    if name == "FootballerAssistant":
        from .assistant import FootballerAssistant
        return FootballerAssistant
    raise AttributeError(name)
