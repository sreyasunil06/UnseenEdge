# UnseenEdge — Pitch Deck Outline (6 Slides)

## Slide 1: Title
- **Title:** UnseenEdge — Hidden-Hazard Detection for Indian Traffic
- **Subtitle:** Predicting occluded pedestrian crossings before they step into view
- **Team:** Adwaith, Sreya, Gayatri, Parthiv

## Slide 2: The Problem
- In Indian traffic, pedestrians frequently step out from behind parked buses, auto-rickshaws, cars, and trucks.
- Standard `visible_only` detectors react only *after* the pedestrian is fully visible—leaving too little braking time.
- Naive `occluder_only` alerts fire constantly whenever any parked vehicle is nearby (alert fatigue).

## Slide 3: Our Solution (`hiddencross`)
- Combines **occlusion-edge detection** with **risk filtering** so the system alerts earlier without spamming false positives.
- Built with a **fail-safe state** (`risk estimate unavailable`) for heavy rain, night glare, or blurry/covered camera feeds.

## Slide 4: Evaluation Setup
- `manifest.csv`-driven pipeline evaluating **3 modes** across identical clips:
  1. `visible_only` (baseline)
  2. `occluder_only` (naive)
  3. `hiddencross` (ours)
- Test set covers positive crossings, negative parked-vehicle scenes, and low-visibility fault clips.
- Key metrics: **Hazard Recall (%)**, **False Alerts / 10 Negatives**, **Paired Median Lead-Time Gain (s)**, **Latency (ms)**, and **FPS**.

## Slide 5: Results (Insert `results/comparison_chart.png` here)
- *(Placeholder — swap in final numbers after real detector logs are merged)*
- `visible_only`: 66.7% recall | 1.67 false alerts/10 neg | 0.0s lead gain | 20.3 FPS
- `occluder_only`: 100.0% recall | 6.67 false alerts/10 neg | +2.3s lead gain | 18.7 FPS
- `hiddencross`: **100.0% recall** | **1.67 false alerts/10 neg** | **+1.7s lead gain** | **16.8 FPS**

## Slide 6: Demo & Next Steps
- Live Streamlit demo + side-by-side clip playback (`demo/clips/`).
- Next: Expand Indian dashcam dataset, optimize edge inference speed, and run field testing.
- 
