"""Hourly: pull recent METARs for KCLT and archive the raw JSON to S3.

Replaces notebook steps collect_weather_data() + store_data_s3().
Standard library + boto3 only, so no layers or packaging needed.
Overlapping pulls (hours=2 every hour) can contain duplicate observations;
they are harmless and can be de-duplicated on obsTime downstream.
"""
import json
import os
import urllib.request
from datetime import datetime, timezone

import boto3

BUCKET = os.environ["BUCKET"]
STATION = os.environ.get("STATION_ID", "KCLT")
s3 = boto3.client("s3")


def lambda_handler(event, context):
    url = f"https://aviationweather.gov/api/data/metar?ids={STATION}&format=json&hours=2"
    req = urllib.request.Request(url, headers={"User-Agent": "flight-delay-serverless/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        body = resp.read().decode().strip()

    records = json.loads(body) if body else []  # API returns 204/empty when nothing to report
    if not records:
        print("No observations returned.")
        return {"stored": 0}

    now = datetime.now(timezone.utc)
    key = f"raw/weather/live/{now:%Y/%m/%d}/metar_{now:%Y%m%dT%H%M%SZ}.json"
    s3.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(records).encode(),
                  ContentType="application/json")
    print(f"Stored {len(records)} observations at s3://{BUCKET}/{key}")
    return {"stored": len(records), "key": key}
