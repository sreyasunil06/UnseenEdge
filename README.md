# UnseenEdge — Hidden-Hazard Detection for Indian Traffic

UnseenEdge detects occluded pedestrian hazards stepping out from behind parked buses, auto-rickshaws, cars, and trucks in unstructured Indian traffic.

## Evaluation Modes
* **`visible_only`**: Baseline detector that alerts only after a pedestrian is directly visible.
* **`occluder_only`**: Alerts whenever a parked vehicle (occluder) is present near the path (high recall, high false alerts).
* **`hiddencross` (Ours)**: Combines occlusion-edge awareness with risk filtering to keep high recall while cutting false alerts and gaining lead time.
## Evaluation Results (11-Clip Manifest: E02–E12)
> **Note:** Generated using `src/eval/generate_dummy_logs.py` + `src/eval/evaluate.py` (no real video inference script in repo yet).

| Mode | TP | FN | FP | Recall (%) | FP / 10 Neg | Median Lead Gain (s) | Median Latency (ms) | p95 Latency (ms) | Avg FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `visible_only` | 3 | 2 | 1 | 60.0 | 1.67 | 0.0 | 48.0 | 65.5 | 20.6 |
| `occluder_only` | 5 | 0 | 4 | 100.0 | 6.67 | 2.3 | 52.0 | 69.5 | 19.0 |
| `hiddencross` | 5 | 0 | 1 | 100.0 | 1.67 | 1.7 | 58.0 | 75.5 | 17.0 |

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
```
