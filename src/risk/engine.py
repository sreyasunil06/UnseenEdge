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
        
    def evaluate(self, frame_data: Dict, mode: str = "hiddencross") -> Dict:
        frame_id = frame_data.get("frame_id", 0)
        speed_mps = frame_data.get("speed_mps")
        detections = frame_data.get("detections", [])
        quality_ok = frame_data.get("quality_ok", True)

        # Fail-safe: never show a reassuring green state on bad inputs
        if not quality_ok or speed_mps is None:
            self._high_risk_streak = 0
            return {
                "frame_id": frame_id,
                "mode": mode,
                "risk_score": 0.0,
                "d_stop_m": None,
                "emergence_zone": [],
                "alert": False,
                "reason": "risk estimate unavailable",
                "quality_state": "unavailable",
            }

        d_stop = self.stopping_distance(speed_mps)
        occluders = [d for d in detections if d.get("cls") in OCCLUDER_CLASSES]
        persons = [d for d in detections if d.get("cls") == PERSON_CLASS]

        # Baseline 1: Visible-person only
        if mode == "visible_only":
            alert = len(persons) > 0
            return {
                "frame_id": frame_id,
                "mode": mode,
                "risk_score": 1.0 if alert else 0.0,
                "d_stop_m": round(d_stop, 2),
                "emergence_zone": [],
                "alert": alert,
                "reason": "Visible pedestrian detected" if alert else "No visible pedestrian",
                "quality_state": "ok",
            }

        # Baseline 2: Occluder only
        if mode == "occluder_only":
            alert = len(occluders) > 0
            zone = self._emergence_zone(occluders[0]["bbox"]) if occluders else []
            return {
                "frame_id": frame_id,
                "mode": mode,
                "risk_score": 1.0 if alert else 0.0,
                "d_stop_m": round(d_stop, 2),
                "emergence_zone": zone,
                "alert": alert,
                "reason": f"Occluder detected ({occluders[0]['cls']})" if alert else "No occluder",
                "quality_state": "ok",
            }


