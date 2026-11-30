"""Offline smoke test: synthetic BTS + weather -> train -> save -> inference handlers.

Run:  python tests/smoke_test.py
Needs: pandas, scikit-learn, joblib (no AWS access).
"""
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))

import inference  # noqa: E402
import train  # noqa: E402

rng = np.random.default_rng(0)

# ---- synthetic hourly weather (UTC), IEM-shaped
hours = pd.date_range("2026-01-01", "2026-03-01", freq="h", tz="UTC")
vis = rng.choice([0.5, 2, 5, 10], size=len(hours), p=[0.1, 0.1, 0.2, 0.6])
raw_wx = pd.DataFrame({
    "valid": hours.strftime("%Y-%m-%d %H:%M"),
    "tmpf": rng.normal(50, 15, len(hours)), "dwpf": rng.normal(40, 12, len(hours)),
    "sknt": rng.integers(0, 25, len(hours)), "gust": np.where(rng.random(len(hours)) < 0.2, 30, np.nan),
    "vsby": vis, "alti": rng.normal(29.9, 0.2, len(hours)),
    "wxcodes": np.where(vis < 3, "BR", ""),
})
weather = train.iem_to_standard(raw_wx)

# ---- synthetic BTS rows (local times, M/D/YYYY strings like the real export)
n = 4000
dates = pd.to_datetime("2026-01-02") + pd.to_timedelta(rng.integers(0, 55, n), unit="D")
crs = rng.choice([600, 845, 1210, 1555, 1930, 2400], n)
flight_vis = weather.set_index("obs_time")["visibility_sm"].reindex(
    (dates + pd.to_timedelta(crs // 100 * 60 + crs % 100 + 300, unit="m")).tz_localize("UTC"), method="ffill"
).values
dep_delay = np.where(flight_vis < 3, rng.normal(30, 20, n), rng.normal(2, 12, n))
bts = pd.DataFrame({
    "FL_DATE": dates.strftime("%-m/%-d/%Y 12:00:00 AM"), "ORIGIN": "CLT",
    "CRS_DEP_TIME": crs, "DEP_DELAY": dep_delay,
})
bts.loc[:20, "DEP_DELAY"] = np.nan  # cancelled flights

with tempfile.TemporaryDirectory() as d:
    bts.to_csv(os.path.join(d, "T_ONTIME_REPORTING_test.csv"), index=False)
    flights = train.load_flights(d, "CLT", 15)
    assert flights["scheduled_dep_ts"].dt.tz is not None and len(flights) > 3000

    # timezone fix: 06:00 local in January == 11:00 UTC
    first_0600 = flights[flights["scheduled_dep_ts"].dt.hour == 11]
    assert len(first_0600) > 0, "local->UTC conversion looks wrong"

    dataset = train.build_dataset(flights, weather)
    assert len(dataset) > 3000, len(dataset)
    bundle, cand, test = train.fit_and_evaluate(dataset)
    print("candidate:", json.dumps(cand, indent=2))
    assert cand["roc_auc"] > 0.7, "model should pick up the visibility signal"

    # same-holdout comparison path used when a model is already deployed
    cur = train.score(bundle, test)
    assert abs(cur["roc_auc"] - cand["roc_auc"]) < 1e-9

    model_dir = os.path.join(d, "model")
    train.save_artifacts(bundle, model_dir)
    assert os.path.exists(os.path.join(model_dir, "model.joblib"))
    assert os.path.exists(os.path.join(model_dir, "code", "inference.py"))
    assert os.path.exists(os.path.join(model_dir, "code", "features.py"))

    # ---- inference handler, exactly as SageMaker would call it
    loaded = inference.model_fn(model_dir)
    body = json.dumps({"instances": [
        {"temp_c": 22, "dewpoint_c": 12, "wind_speed_kt": 6, "visibility_sm": "10+", "altimeter_hpa": 1015},
        {"temp_c": 8, "dewpoint_c": 7.5, "wind_speed_kt": 14, "wind_gust_kt": 28,
         "visibility_sm": 0.5, "altimeter_hpa": 1004, "weather_string": "BR"},
        {},  # all-missing weather must still work (medians)
    ]})
    out, ctype = inference.output_fn(
        inference.predict_fn(inference.input_fn(body, "application/json"), loaded), "application/json")
    probs = json.loads(out)["probabilities"]
    print("probabilities (clear, foggy, empty):", [round(p, 3) for p in probs])
    assert len(probs) == 3 and probs[1] > probs[0], "foggy should be riskier than clear"

print("SMOKE TEST PASSED")
