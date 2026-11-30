"""Feature engineering shared by training (train.py) and serving (inference.py).

Keeping this in ONE file means the model sees identical features at training
and prediction time (the notebook had two copies that could drift apart).
"""
import numpy as np
import pandas as pd

NUMERIC_RAW = ["temp_c", "dewpoint_c", "wind_speed_kt", "wind_gust_kt",
               "visibility_sm", "altimeter_hpa"]
RAW_COLS = NUMERIC_RAW + ["weather_string"]

FEATURE_COLS = ["temp_c", "dewpoint_c", "wind_speed_kt", "visibility_sm",
                "altimeter_hpa", "low_visibility", "has_gusts", "bad_weather_string"]


def _to_number(series: pd.Series) -> pd.Series:
    # METAR sometimes returns "10+" for visibility; strip non-numeric chars.
    return pd.to_numeric(
        series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce"
    )


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the derived model features added.

    Derived columns that are already present are left alone, so callers may
    pass pre-computed flags (like the notebook's calm_day / stormy_day dicts).
    """
    df = df.copy()
    for c in RAW_COLS:
        if c not in df.columns:
            df[c] = np.nan
    for c in NUMERIC_RAW:
        df[c] = _to_number(df[c])

    if "low_visibility" not in df.columns:
        df["low_visibility"] = (df["visibility_sm"].fillna(10) < 3).astype(int)
    if "has_gusts" not in df.columns:
        df["has_gusts"] = df["wind_gust_kt"].notna().astype(int)
    if "bad_weather_string" not in df.columns:
        ws = df["weather_string"]
        df["bad_weather_string"] = (ws.notna() & (ws.astype(str).str.strip() != "")).astype(int)
    return df
