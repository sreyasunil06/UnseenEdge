import cv2
import numpy as np
from typing import Dict, List
from ultralytics import YOLO

COCO_TO_LABEL = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
class TrafficDetector:
    def __init__(self, model_path: str = "yolov8n.pt", conf_thresh: float = 0.35):
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh

    def _is_quality_ok(self, frame: np.ndarray) -> bool:
        """Basic fail-safe check for pitch-dark or heavily blurred frames."""
        if frame is None or frame.size == 0:
            return False
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return brightness > 25.0 and blur_score > 15.0

    def detect_frame(
        self,
        frame: np.ndarray,
        frame_id: int,
        timestamp_s: float,
        speed_mps: float,
    ) -> Dict:
        quality_ok = self._is_quality_ok(frame)
        if not quality_ok:
            return {
                "frame_id": frame_id,
                "timestamp_s": round(timestamp_s, 3),
                "speed_mps": speed_mps,
                "road_poly": [],
                "detections": [],
                "quality_ok": False,
            }

        results = self.model.predict(frame, conf=self.conf_thresh, verbose=False)[0]
        detections: List[Dict] = []

        for idx, box in enumerate(results.boxes):
            cls_id = int(box.cls[0])
            if cls_id not in COCO_TO_LABEL:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            conf = float(box.conf[0])
            detections.append(
                {
                    "id": idx + 1,
                    "cls": COCO_TO_LABEL[cls_id],
                    "bbox": [x1, y1, x2, y2],
                    "conf": round(conf, 3),
                }
            )

        return {
            "frame_id": frame_id,
            "timestamp_s": round(timestamp_s, 3),
            "speed_mps": speed_mps,
            "road_poly": [],
            "detections": detections,
            "quality_ok": True,
        }
