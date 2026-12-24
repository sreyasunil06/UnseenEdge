import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

MANIFEST_PATH = "data_manifest/manifest.csv"
MODES = ["visible_only", "occluder_only", "hiddencross"]

manifest = pd.read_csv(MANIFEST_PATH)
summary = []
lead_times_by_mode = {}

for mode in MODES:
    log_path = f"results/log_{mode}.csv"
    if not os.path.exists(log_path):
        print(f"Skipping missing log: {log_path}")
        continue

    log = pd.read_csv(log_path)
    df = manifest.merge(log, on=["event_id", "scenario_id"], how="inner")

    pos = df[df["ground_truth"] == 1]
    neg = df[df["ground_truth"] == 0]

    tp = int((pos["alert_count"] > 0).sum())
    fn = int((pos["alert_count"] == 0).sum())
    fp = int((neg["alert_count"] > 0).sum())

    recall = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0
    fp_per_10_neg = (fp / len(neg) * 10) if len(neg) > 0 else 0.0

    lt_map = {}
    for _, row in pos.iterrows():
        if row["alert_count"] > 0 and pd.notna(row["first_alert"]) and pd.notna(row["conflict_time_s"]):
            lt_map[row["event_id"]] = float(row["conflict_time_s"]) - float(row["first_alert"])
    lead_times_by_mode[mode] = lt_map

    med_lat = float(df["latency_ms"].median())
    p95_lat = float(np.percentile(df["latency_ms"], 95))
    avg_fps = float(df["fps"].mean())

    summary.append({
        "mode": mode,
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "recall_pct": round(recall, 1),
        "fp_per_10_neg": round(fp_per_10_neg, 2),
        "median_lead_gain_s": 0.0,
        "median_latency_ms": round(med_lat, 1),
        "p95_latency_ms": round(p95_lat, 1),
        "avg_fps": round(avg_fps, 1),
    })

vis_lt = lead_times_by_mode.get("visible_only", {})
for row in summary:
    m = row["mode"]
    if m != "visible_only" and vis_lt:
        paired_gains = [
            lead_times_by_mode[m][eid] - vis_lt[eid]
            for eid in vis_lt
            if eid in lead_times_by_mode.get(m, {})
        ]
        row["median_lead_gain_s"] = round(float(np.median(paired_gains)), 2) if paired_gains else 0.0

res_df = pd.DataFrame(summary)
res_df.to_csv("results/summary_metrics.csv", index=False)
print("\n=== Evaluation Summary ===")
print(res_df.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
colors = ["#6c757d", "#f0ad4e", "#2b8a3e"][:len(res_df)]

axes[0].bar(res_df["mode"], res_df["recall_pct"], color=colors)
axes[0].set_title("Hazard Recall (%)")
axes[0].set_ylim(0, 105)

axes[1].bar(res_df["mode"], res_df["fp_per_10_neg"], color=colors)
axes[1].set_title("False Alerts / 10 Negatives")

axes[2].bar(res_df["mode"], res_df["median_lead_gain_s"], color=colors)
axes[2].set_title("Median Lead-Time Gain (s)")

for ax in axes:
    ax.tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig("results/comparison_chart.png", dpi=150)
print("\nSaved results/summary_metrics.csv and results/comparison_chart.png")
