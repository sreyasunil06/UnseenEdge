from src.risk.engine import RiskEngine


def test_visible_only_baseline():
    engine = RiskEngine()
    frame = {
        "frame_id": 1,
        "speed_mps": 8.33,
        "detections": [{"id": 1, "cls": "bus", "bbox": [100, 100, 260, 280], "conf": 0.9}],
        "quality_ok": True,
    }
    res = engine.evaluate(frame, mode="visible_only")
    assert res["alert"] is False
    assert res["quality_state"] == "ok"

def test_hiddencross_persistence_and_alert():
    engine = RiskEngine(persistence_frames=3, risk_threshold=0.5)
    frame = {
        "frame_id": 1,
        "speed_mps": 8.33,
        "detections": [{"id": 1, "cls": "bus", "bbox": [100, 100, 300, 350], "conf": 0.9}],
        "quality_ok": True,
    }
    # First 2 frames should monitor, 3rd should trigger alert
    assert engine.evaluate(frame, mode="hiddencross")["alert"] is False
    assert engine.evaluate(frame, mode="hiddencross")["alert"] is False
    res = engine.evaluate(frame, mode="hiddencross")
    assert res["alert"] is True
    assert len(res["emergence_zone"]) == 4

def test_failsafe_unavailable():
    engine = RiskEngine()
    frame = {"frame_id": 1, "speed_mps": None, "detections": [], "quality_ok": False}
    res = engine.evaluate(frame, mode="hiddencross")
    assert res["alert"] is False
    assert res["quality_state"] == "unavailable"
    assert res["reason"] == "risk estimate unavailable"
