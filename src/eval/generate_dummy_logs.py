import pandas as pd
import os

os.makedirs("results", exist_ok=True)
manifest = pd.read_csv("data_manifest/manifest.csv")

modes = {
    "visible_only":  {"lead_offset": 0.1,  "fn_rate": 0.35, "fp_count": 1, "lat_base": 38},
    "occluder_only": {"lead_offset": 2.4,  "fn_rate": 0.05, "fp_count": 4, "lat_base": 42},
    "hiddencross":   {"lead_offset": 1.8,  "fn_rate": 0.10, "fp_count": 1, "lat_base": 48},
}

for mode, cfg in modes.items():
    rows = []
    fp_added = 0
    for i, r in manifest.iterrows():
        gt = int(r["ground_truth"])
        if gt == 1:
            missed = (i % 4 == 0) if cfg["fn_rate"] >= 0.3 else False
            first_alert = "" if missed else round(max(0.1, float(r["conflict_time_s"]) - cfg["lead_offset"]), 2)
            alert_count = 0 if missed else 1
        else:
            if fp_added < cfg["fp_count"]:
                first_alert, alert_count = 2.0, 1
                fp_added += 1
            else:
                first_alert, alert_count = "", 0

        rows.append({
            "event_id": r["event_id"],
            "scenario_id": r["scenario_id"],
            "mode": mode,
            "first_alert": first_alert,
            "alert_count": alert_count,
            "latency_ms": cfg["lat_base"] + (i % 7) * 5,
            "fps": round(1000.0 / (cfg["lat_base"] + (i % 7) * 5), 1),
            "quality_state": "unavailable" if "fault" in str(r["clip_path"]) else "ok",
        })

    pd.DataFrame(rows).to_csv(f"results/log_{mode}.csv", index=False)

print("Dummy logs created in results/")
