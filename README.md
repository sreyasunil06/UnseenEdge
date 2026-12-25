# UnseenEdge — Hidden-Hazard Detection for Indian Traffic

UnseenEdge detects occluded pedestrian hazards stepping out from behind parked buses, auto-rickshaws, cars, and trucks in unstructured Indian traffic.

## Evaluation Modes
* **`visible_only`**: Baseline detector that alerts only after a pedestrian is directly visible.
* **`occluder_only`**: Alerts whenever a parked vehicle (occluder) is present near the path (high recall, high false alerts).
* **`hiddencross` (Ours)**: Combines occlusion-edge awareness with risk filtering to keep high recall while cutting false alerts and gaining lead time.

## Project Structure
```text
UnseenEdge/
├── data_manifest/manifest.csv     # Clip metadata & ground-truth timestamps
├── demo/clips/                    # Short 5–15s .mp4 test clips
├── results/                       # Mode logs, summary_metrics.csv, comparison_chart.png
├── src/eval/
│   ├── evaluate.py                # Computes metrics & plots comparison_chart.png
│   └── generate_dummy_logs.py     # Generates sample logs for pipeline testing
├── requirements.txt
└── README.md
