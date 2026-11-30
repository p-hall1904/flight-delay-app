"""SageMaker inference handler (packaged into model.tar.gz under code/).

Request : POST application/json  {"instances": [{"temp_c": 22, "wind_speed_kt": 12, ...}]}
Response: {"probabilities": [0.18]}
"""
import json
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import add_features  # noqa: E402


def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(body, content_type="application/json"):
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")
    payload = json.loads(body)
    records = payload.get("instances", payload) if isinstance(payload, dict) else payload
    if isinstance(records, dict):
        records = [records]
    return pd.DataFrame(records)


def predict_fn(df, bundle):
    feats = add_features(df)
    X = feats[bundle["feature_cols"]].fillna(bundle["medians"])
    return bundle["model"].predict_proba(X)[:, 1]


def output_fn(prediction, accept="application/json"):
    return json.dumps({"probabilities": [float(p) for p in prediction]}), "application/json"
