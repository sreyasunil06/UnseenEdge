# UnseenEdge: Occlusion-Aware Pedestrian Warning

A prototype that warns a driver that someone *could* step out from behind a parked vehicle, before that person is visible. It runs on recorded video only and is not for live driving use.

## 1. Theme and problem
**Theme:** Protecting Two-Wheeler Riders and Pedestrians.

On mixed Indian roads, a pedestrian can step out from behind a parked bus, truck or car with little warning. A detector that reacts only to visible people can alert only after the person has appeared, which may be too late to brake.

## 2. Solution overview
UnseenEdge finds large vehicles in the video, marks a possible emergence zone beside the largest one, and raises an alert when a simple risk score stays high. The intended user is a driver; fleet operators (school or city buses, delivery fleets) are possible deployers.

## 3. How it works
```
Video + speed -> Perception (YOLOv8n) -> Emergence zone -> Risk engine -> Alert / CSV log
```

| Component | File | What it does |
| :--- | :--- | :--- |
| Perception | `src/perception/detector.py` | Detects person, car, motorcycle, bus and truck; rejects very dark or blurred frames |
| Risk engine | `src/risk/engine.py` | Emergence zone, stopping distance, risk score, alert persistence, fail-safe |
| Dashboard | `demo/app.py` | Video overlay, beep, FPS and latency, CSV export |
| Evaluation | `src/eval/evaluate.py` | Recall, false alerts, lead-time gain, latency, chart |

- Stopping distance: `d = v*t + v^2/(2a)`, assuming `t` = 1.5 s and `a` = 4 m/s².
- Risk score: `0.4*zone_proximity + 0.3*crossing_context + 0.3*stopping_risk`, where proximity comes from the vehicle's height in the image.
- An alert needs a score of at least 0.6 for 3 consecutive frames.
- If speed is missing or the frame is unusable, it shows **"risk estimate unavailable"**.

**Modes:** `visible_only` (alerts on a visible person), `occluder_only` (alerts on any car, bus or truck), `hiddencross` (the risk score above).

**Related work:** predicting pedestrian emergence from occlusion is not new ([Koç et al., 2021](https://arxiv.org/abs/2107.02326); [Gangadhar et al., 2023](https://doi.org/10.1016/j.ifacol.2023.10.315)). Our narrower aim is a low-compute, warning-only version for Indian mixed traffic, with an explicit "unavailable" state.

## 4. Setup and run
Needs Python 3. The first run downloads the `yolov8n.pt` weights, so an internet connection is required.

```bash
git clone https://github.com/sreyasunil06/UnseenEdge.git
cd UnseenEdge
python -m pip install -r src/perception/requirements.txt
python -m streamlit run demo/app.py
```

Upload an `.mp4` in the sidebar, or put clips in `demo/clips/`. Run the tests with `python -m pytest`.

## 5. Data, components and cost
- **Model:** [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics), pretrained on COCO (AGPL-3.0).
- **Libraries:** OpenCV, Streamlit, NumPy, pandas, Matplotlib, pytest.
- **Clips:** listed in `data_manifest/manifest.csv`. Video files are not stored in this repository.
- **Cost:** an existing laptop, so ₹0 extra for the replay prototype. In-vehicle hardware has not been costed.

## 6. Results and limitations
**Tested:** 3 unit tests pass (visible-only baseline, alert persistence, fail-safe), and the dashboard runs on recorded video.

**Not yet measured:** recall, false alerts and lead time on real clips. The files in `results/` were produced by `src/eval/generate_dummy_logs.py` to test the evaluation script. **They are placeholder data, not performance results.**

**Known limitations**
- The zone is always drawn on the right of the vehicle, which can be the wrong side.
- No distance estimate: stopping distance is not compared with the real distance to the hazard.
- No road-edge detection, so vehicles far from the driving path can be scored.
- No tracking across frames; the persistence filter does not check it is the same vehicle.
- Auto-rickshaws are not a class in the COCO model, so they may be missed or mislabelled.
- Night, rain and glare are untested; the quality check only looks at brightness and blur.
- A large parked vehicle can trigger an alert with nobody there.

**Privacy and safety:** processing is local. Blur faces and number plates before sharing footage. Never stage crossings in live traffic.

## 7. Demo and pitch links
- Demo video: _add Google Drive link_
- Pitch deck: _add Google Drive link_

## 8. Team
| Member | Built |
| :--- | :--- |
| Sreya | Risk engine, tests, detector |
| Gayatri | Streamlit dashboard, detector update |
| Adwaith | Data manifest, evaluation script |
| Parthiv | Documentation, pitch deck |
