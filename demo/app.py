"""UnseenEdge replay dashboard. Run from the repo root: streamlit run demo/app.py"""
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.perception.detector import TrafficDetector
from src.risk.engine import RiskEngine

CLIP_DIR = ROOT / "demo" / "clips"
MANIFEST = ROOT / "data_manifest" / "manifest.csv"
RESULTS = ROOT / "results"
MODES = ["hiddencross", "visible_only", "occluder_only"]
ORANGE, GREEN, RED, WHITE = (0, 140, 255), (0, 200, 0), (0, 0, 255), (255, 255, 255)


@st.cache_resource
def load_detector():
    detector = TrafficDetector()
    detector.model.predict(np.zeros((480, 640, 3), np.uint8), verbose=False)  # warm-up
    return detector


@st.cache_data
def beep_wave(rate=22050):
    t = np.linspace(0, 0.3, int(rate * 0.3), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * 880 * t)).astype(np.float32), rate


def draw_overlay(frame, data, risk):
    img = frame.copy()
    h, w = img.shape[:2]
    scale = max(0.5, w / 1280)
    thick = max(1, int(2 * scale))

    def text(s, org, colour=WHITE, size=0.8):
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, size * scale, (0, 0, 0), thick + 3)
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, size * scale, colour, thick)

    if risk["emergence_zone"]:
        poly = np.array(risk["emergence_zone"], np.int32)
        layer = img.copy()
        cv2.fillPoly(layer, [poly], ORANGE)
        img = cv2.addWeighted(layer, 0.4, img, 0.6, 0)
        cv2.polylines(img, [poly], True, ORANGE, thick)

    for d in data["detections"]:
        x1, y1, x2, y2 = d["bbox"]
        cv2.rectangle(img, (x1, y1), (x2, y2), GREEN, thick)
        text(f'{d["cls"]} {d["conf"]:.2f}', (x1, max(20, y1 - 5)), size=0.6)

    if risk["quality_state"] == "unavailable":
        cv2.rectangle(img, (0, 0), (w, int(60 * scale)), (80, 80, 80), -1)
        text("RISK ESTIMATE UNAVAILABLE", (10, int(42 * scale)), size=1.1)
        return img

    score = risk["risk_score"]
    colour = RED if risk["alert"] else ORANGE
    x, y, bw, bh = 10, int(15 * scale), int(300 * scale), int(22 * scale)
    cv2.rectangle(img, (x, y), (x + int(bw * score), y + bh), colour, -1)
    cv2.rectangle(img, (x, y), (x + bw, y + bh), WHITE, thick)
    text(f"risk {score:.2f}", (x + bw + 10, y + bh))
    reason = risk["reason"].replace("≈", "=")  # OpenCV fonts are ASCII only
    text(reason, (10, y + bh + int(35 * scale)), RED if risk["alert"] else WHITE)
    return img


def save_summary(row):
    """One row per event in results/log_<mode>.csv. Rows not written by this app are dropped."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f'log_{row["mode"]}.csv'
    rows = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        if "source" in old.columns:
            old = old[(old["source"] == "app") & (old["event_id"] != row["event_id"])]
            rows = pd.concat([old, rows], ignore_index=True)
    rows.sort_values("event_id").to_csv(path, index=False)
    return path


st.set_page_config(page_title="UnseenEdge", layout="wide")
st.title("UnseenEdge: occlusion-aware early warning")
st.caption("Recorded-video replay prototype. Not for live driving use.")

manifest = pd.read_csv(MANIFEST) if MANIFEST.exists() else pd.DataFrame()

with st.sidebar:
    clips = sorted(p.name for p in CLIP_DIR.glob("*.mp4"))
    choice = st.selectbox("Clip", clips) if clips else None
    upload = st.file_uploader("Or upload a clip", type=["mp4"])
    mode = st.selectbox("Mode", MODES)

    name = upload.name if upload else choice
    meta = None
    if name and not manifest.empty:
        match = manifest[manifest["clip_path"].map(lambda p: Path(p).name) == name]
        meta = match.iloc[0] if len(match) else None

    default_speed = float(meta["speed_mps"]) if meta is not None else 8.33
    speed = st.number_input("Speed (m/s)", 0.0, 40.0, default_speed, key=f"speed_{name}")
    drop_speed = st.checkbox("Simulate missing speed (fault demo)")
    sound = st.checkbox("Beep on alert", value=True)
    run = st.button("Run", type="primary", disabled=name is None)

if name is None:
    st.info("Put .mp4 files in demo/clips/ or upload one in the sidebar.")

frame_box = st.empty()
c1, c2 = st.columns(2)
fps_box, lat_box = c1.empty(), c2.empty()
audio_box = st.empty()

if run:
    st.session_state.pop("run", None)
    if upload:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(upload.getvalue())
        tmp.close()
        video_path = tmp.name
    else:
        video_path = str(CLIP_DIR / choice)

    detector = load_detector()
    engine = RiskEngine()  # fresh each run so the persistence streak resets
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    log, latencies, alert_count, first_alert, was_alert = [], [], 0, None, False
    started = time.perf_counter()
    frame_id = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = frame_id / src_fps
        t0 = time.perf_counter()
        data = detector.detect_frame(frame, frame_id, ts, None if drop_speed else speed)
        risk = engine.evaluate(data, mode=mode)
        latency = (time.perf_counter() - t0) * 1000
        latencies.append(latency)

        if risk["alert"] and not was_alert:  # one event per continuous alert
            alert_count += 1
            if first_alert is None:
                first_alert = round(ts, 2)
            if sound:
                wave, rate = beep_wave()
                audio_box.audio(wave, sample_rate=rate, autoplay=True)
        was_alert = risk["alert"]

        fps = (frame_id + 1) / (time.perf_counter() - started)
        frame_box.image(draw_overlay(frame, data, risk), channels="BGR")
        fps_box.metric("FPS (incl. display)", f"{fps:.1f}")
        lat_box.metric("Processing latency (ms)", f"{latency:.0f}")

        log.append({
            "frame_id": frame_id, "timestamp_s": round(ts, 3), "mode": mode,
            "risk_score": risk["risk_score"], "d_stop_m": risk["d_stop_m"],
            "alert": risk["alert"], "reason": risk["reason"],
            "quality_state": risk["quality_state"], "latency_ms": round(latency, 1),
        })
        frame_id += 1
    cap.release()

    if not log:
        st.error("Could not read any frames from this video.")
        st.stop()

    unavailable = sum(r["quality_state"] == "unavailable" for r in log)
    saved = None
    if meta is not None and not drop_speed:  # fault demos never overwrite results
        saved = save_summary({
            "event_id": meta["event_id"], "scenario_id": meta["scenario_id"], "mode": mode,
            "first_alert": first_alert, "alert_count": alert_count,
            "latency_ms": round(float(np.median(latencies)), 1), "fps": round(fps, 1),
            "quality_state": "unavailable" if unavailable > len(log) / 2 else "ok",
            "source": "app",
        })
    st.session_state["run"] = {
        "csv": pd.DataFrame(log).to_csv(index=False),
        "file": f"{Path(name).stem}_{mode}_frames.csv",
        "summary": f"{len(log)} frames, {alert_count} alert event(s), first alert: "
                   f"{first_alert if first_alert is not None else 'none'} s, "
                   f"{unavailable} unavailable frames",
        "saved": str(saved.relative_to(ROOT)) if saved else None,
    }

if "run" in st.session_state:
    r = st.session_state["run"]
    st.success(r["summary"])
    if r["saved"]:
        st.write(f"Evaluation row saved to `{r['saved']}`")
    else:
        st.write("No evaluation row saved (clip not in manifest.csv, or fault demo).")
    st.download_button("Export event log (CSV)", r["csv"], r["file"], "text/csv")
