from typing import Dict, List, Tuple

OCCLUDER_CLASSES = {"bus", "truck", "car", "auto", "van"}
PERSON_CLASS = "person"


class RiskEngine:
    def __init__(
        self,
        reaction_time_s: float = 1.5,
        decel_mps2: float = 4.0,
        w_zone: float = 0.4,
        w_context: float = 0.3,
        w_stop: float = 0.3,
        risk_threshold: float = 0.6,
        persistence_frames: int = 3,
    ):
        self.reaction_time_s = reaction_time_s
        self.decel_mps2 = decel_mps2
        self.w_zone = w_zone
        self.w_context = w_context
        self.w_stop = w_stop
        self.risk_threshold = risk_threshold
        self.persistence_frames = persistence_frames
        self._high_risk_streak = 0

    def stopping_distance(self, speed_mps: float) -> float:
        """Estimate stopping-distance proxy: d_stop = v*t_react + v^2/(2a)."""
        if speed_mps is None or speed_mps < 0:
            return 0.0
        return speed_mps * self.reaction_time_s + (speed_mps ** 2) / (2.0 * self.decel_mps2)

    def _emergence_zone(self, bbox: List[int]) -> List[Tuple[int, int]]:
        """Project a schematic emergence zone next to an occluder bounding box."""
        x1, y1, x2, y2 = bbox
        w = max(20, int((x2 - x1) * 0.6))
        h = max(20, int((y2 - y1) * 0.35))
        return [(x2, y2 - h), (x2 + w, y2 - h), (x2 + w, y2), (x2, y2)]
