"""HTTP API handler: probability that a KCLT departure is delayed.

GET  /predict                      -> uses the latest live METAR for KCLT
POST /predict  {"temp_c": 22, ...} -> uses the weather you supply

Replaces notebook predict_delay(). Feature engineering and missing-value
handling live inside the SageMaker endpoint (inference.py), so this function
only fetches/forwards raw weather and stays tiny (stdlib + boto3).
"""
import json
import os
import urllib.request
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

ENDPOINT_NAME = os.environ["ENDPOINT_NAME"]
STATION = os.environ.get("STATION_ID", "KCLT")
runtime = boto3.client("sagemaker-runtime")

ALLOWED = {"temp_c", "dewpoint_c", "wind_speed_kt", "wind_gust_kt", "visibility_sm",
           "altimeter_hpa", "weather_string", "low_visibility", "has_gusts", "bad_weather_string"}


def _response(status, body):
    return {"statusCode": status, "headers": {"Content-Type": "application/json"},
            "body": json.dumps(body)}


def _latest_metar():
    url = f"https://aviationweather.gov/api/data/metar?ids={STATION}&format=json"
    req = urllib.request.Request(url, headers={"User-Agent": "flight-delay-serverless/1.0"})
    with urllib.request.urlopen(req, timeout=10) as r:
        text = r.read().decode().strip()
    obs = json.loads(text) if text else []
    if not obs:
        raise RuntimeError("No current METAR observation available")
    o = max(obs, key=lambda x: x.get("obsTime", 0))
    record = {
        "temp_c": o.get("temp"), "dewpoint_c": o.get("dewp"),
        "wind_speed_kt": o.get("wspd"), "wind_gust_kt": o.get("wgst"),
        "visibility_sm": o.get("visib"), "altimeter_hpa": o.get("altim"),
        "weather_string": o.get("wxString"),
    }
    observed_at = datetime.fromtimestamp(o["obsTime"], tz=timezone.utc).isoformat()
    return record, observed_at


def lambda_handler(event, context):
    raw = event.get("body")
    try:
        body = json.loads(raw) if isinstance(raw, str) and raw else (raw or {})
    except json.JSONDecodeError:
        return _response(400, {"error": "Body must be valid JSON"})

    supplied = {k: v for k, v in body.items() if k in ALLOWED}
    try:
        if supplied:
            record, source, observed_at = supplied, "request", None
        else:
            (record, observed_at), source = _latest_metar(), "live_metar"
    except Exception as e:
        return _response(502, {"error": f"Could not fetch live weather: {e}"})

    try:
        resp = runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME, ContentType="application/json",
            Body=json.dumps({"instances": [record]}))
    except ClientError as e:
        msg = str(e)
        if "Could not find endpoint" in msg or "not in service" in msg.lower():
            return _response(503, {"error": "No model deployed yet. Run the training pipeline first."})
        raise

    prob = json.loads(resp["Body"].read())["probabilities"][0]
    return _response(200, {
        "delay_probability": round(prob, 4),
        "predicted_delayed": prob >= 0.5,
        "weather_source": source,
        "observed_at": observed_at,
        "weather": record,
    })
