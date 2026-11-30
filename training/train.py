"""SageMaker training entry point (script mode, scikit-learn container).

Pipeline inside the job:
  1. load BTS on-time CSVs from the `bts` input channel
  2. pull matching historical weather from the Iowa Mesonet (IEM) archive
  3. join each flight to the latest METAR observed BEFORE scheduled departure
  4. time-ordered split (train on the past, validate on the most recent 20%)
  5. fit RandomForest, and score the CURRENTLY DEPLOYED model on the same
     holdout so promotion is an apples-to-apples comparison (this doubles as
     the monitoring step: it measures how the live model does on new data)
  6. save model + inference code to /opt/ml/model, metrics.json to S3
"""
import argparse
import glob
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import FEATURE_COLS, add_features  # noqa: E402


# ---------------------------------------------------------------- data loading
def load_flights(data_dir: str, station: str = "CLT", threshold: int = 15) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not files:
        raise SystemExit(f"No BTS CSV files found in {data_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates()
    print(f"Loaded {len(df)} rows from {len(files)} file(s)")

    df = df[df["ORIGIN"] == station]
    # cancelled flights have no DEP_DELAY -> separate problem, dropped here
    df = df.dropna(subset=["DEP_DELAY", "CRS_DEP_TIME", "FL_DATE"]).copy()

    date = pd.to_datetime(df["FL_DATE"], errors="coerce").dt.normalize()
    t = df["CRS_DEP_TIME"].astype(int)  # HHMM; 2400 rolls to next-day 00:00
    local = date + pd.to_timedelta((t // 100) * 60 + (t % 100), unit="m")

    # BTS scheduled times are LOCAL airport time. The weather archive is UTC,
    # so convert properly (the original notebook treated local times as UTC,
    # misaligning every join by 4-5 hours).
    df["scheduled_dep_ts"] = (
        local.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward")
        .dt.tz_convert("UTC")
    )
    df = df.dropna(subset=["scheduled_dep_ts"])
    df["delayed"] = (df["DEP_DELAY"] >= threshold).astype(int)
    print(f"{len(df)} {station}-origin flights usable")
    return df[["scheduled_dep_ts", "delayed"]]


def fetch_iem_weather(start: str, end: str, station: str = "CLT") -> pd.DataFrame:
    params = [("station", station)]
    params += [("data", d) for d in ("tmpf", "dwpf", "sknt", "gust", "vsby", "alti", "wxcodes")]
    params += [("sts", f"{start}T00:00Z"), ("ets", f"{end}T00:00Z"), ("tz", "UTC"),
               ("format", "onlycomma"), ("missing", "empty"), ("trace", "empty")]
    url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=120) as r:
        raw = pd.read_csv(io.StringIO(r.read().decode()))
    return iem_to_standard(raw)


def iem_to_standard(raw: pd.DataFrame) -> pd.DataFrame:
    num = lambda c: pd.to_numeric(raw[c], errors="coerce")  # noqa: E731
    out = pd.DataFrame({
        "obs_time": pd.to_datetime(raw["valid"], utc=True),
        "temp_c": (num("tmpf") - 32) * 5 / 9,
        "dewpoint_c": (num("dwpf") - 32) * 5 / 9,
        "altimeter_hpa": num("alti") * 33.8639,
        "wind_speed_kt": num("sknt"),
        "wind_gust_kt": num("gust"),
        "visibility_sm": num("vsby"),
        "weather_string": raw["wxcodes"].replace("", np.nan),
    })
    return out.sort_values("obs_time").reset_index(drop=True)


def build_dataset(flights: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Join each flight to the latest observation at/before scheduled departure."""
    flights = flights.sort_values("scheduled_dep_ts").copy()
    weather = weather.sort_values("obs_time").copy()
    flights["scheduled_dep_ts"] = flights["scheduled_dep_ts"].astype("datetime64[ns, UTC]")
    weather["obs_time"] = weather["obs_time"].astype("datetime64[ns, UTC]")
    merged = pd.merge_asof(
        flights, weather, left_on="scheduled_dep_ts", right_on="obs_time",
        direction="backward", tolerance=pd.Timedelta("2h"),
    )
    merged = merged.dropna(subset=["temp_c", "wind_speed_kt"])
    return add_features(merged).reset_index(drop=True)


# ------------------------------------------------------------ train / evaluate
def score(bundle: dict, df: pd.DataFrame) -> dict:
    X = df[bundle["feature_cols"]].fillna(bundle["medians"])
    y = df["delayed"]
    preds = bundle["model"].predict(X)
    proba = bundle["model"].predict_proba(X)[:, 1]
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        # accuracy alone is misleading when most flights are on time
        "roc_auc": float(roc_auc_score(y, proba)) if y.nunique() > 1 else float("nan"),
        "n_samples": int(len(y)),
        "delay_rate": float(y.mean()),
    }


def fit_and_evaluate(dataset: pd.DataFrame, holdout_frac: float = 0.2):
    cut = int(len(dataset) * (1 - holdout_frac))
    train, test = dataset.iloc[:cut], dataset.iloc[cut:]
    if train["delayed"].nunique() < 2:
        raise SystemExit("Training data has only one class; need more months of data.")
    medians = train[FEATURE_COLS].median().fillna(0).to_dict()
    model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1)
    model.fit(train[FEATURE_COLS].fillna(medians), train["delayed"])
    bundle = {"model": model, "medians": medians, "feature_cols": FEATURE_COLS,
              "trained_at": datetime.now(timezone.utc).isoformat(), "n_train": int(len(train))}
    return bundle, score(bundle, test), test


def load_current_model(bucket: str):
    """Fetch the currently promoted model (if any) so it can be scored on the same holdout."""
    if not bucket:
        return None
    try:
        import boto3
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "model.tar.gz")
            boto3.client("s3").download_file(bucket, "models/current/model.tar.gz", path)
            with tarfile.open(path) as t:
                t.extractall(d)
            return joblib.load(os.path.join(d, "model.joblib"))
    except Exception as e:  # first run: nothing promoted yet
        print(f"No current model to compare against ({type(e).__name__}).")
        return None


def save_artifacts(bundle: dict, model_dir: str):
    os.makedirs(os.path.join(model_dir, "code"), exist_ok=True)
    joblib.dump(bundle, os.path.join(model_dir, "model.joblib"))
    for f in ("inference.py", "features.py"):
        shutil.copy(os.path.join(HERE, f), os.path.join(model_dir, "code", f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", default="")
    p.add_argument("--station", default="CLT")
    p.add_argument("--delay_threshold", type=int, default=15)
    args, _ = p.parse_known_args()

    data_dir = os.environ.get("SM_CHANNEL_BTS", "/opt/ml/input/data/bts")
    model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")

    flights = load_flights(data_dir, args.station, args.delay_threshold)
    start = (flights["scheduled_dep_ts"].min() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    end = (flights["scheduled_dep_ts"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    print(f"Fetching IEM weather {start} -> {end}")
    dataset = build_dataset(flights, fetch_iem_weather(start, end, args.station))
    print(f"{len(dataset)} flights joined to weather")

    bundle, cand, test = fit_and_evaluate(dataset)
    current_bundle = load_current_model(args.bucket)
    current = None
    if current_bundle is not None:
        try:
            current = score(current_bundle, test)
        except Exception as e:
            print(f"Could not score current model ({e}); treating as absent.")

    metrics = {"candidate": cand, "current": current}
    print(json.dumps(metrics, indent=2))
    # Lines picked up by the MetricDefinitions regexes (SageMaker console graphs)
    for k in ("auc", "accuracy", "precision", "recall"):
        print(f"validation_{k}={cand['roc_auc' if k == 'auc' else k]:.6f}")
    if current:
        print(f"current_auc={current['roc_auc']:.6f}")

    save_artifacts(bundle, model_dir)

    job = os.environ.get("TRAINING_JOB_NAME")
    if job and args.bucket:
        import boto3
        boto3.client("s3").put_object(
            Bucket=args.bucket, Key=f"models/jobs/{job}/metrics.json",
            Body=json.dumps(metrics).encode(), ContentType="application/json")


if __name__ == "__main__":
    main()
