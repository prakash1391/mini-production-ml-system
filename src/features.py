"""Stateless request-time feature engineering shared by training, batch CLI and API.

Every feature is computable from a single incoming transaction payload, so the
exact same code path is used offline (training) and online (serving).
"""
import numpy as np
import pandas as pd

TARGET_COL = "is_fraud"
ID_COL = "trans_num"
TIME_COL = "trans_date_trans_time"

NUMERIC_FEATURES = ["amt", "city_pop", "trans_hour", "trans_dayofweek", "cardholder_age", "geo_distance_km"]
BINARY_FEATURES = ["is_night_tx"]
CATEGORICAL_FEATURES = ["category", "gender", "state"]
FEATURE_COLS = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

NIGHT_HOURS = (0, 1, 2, 3, 4, 5)
HIGH_RISK_CATEGORIES = {"shopping_net", "misc_net", "grocery_pos", "shopping_pos"}

# Raw columns that are removed after feature extraction (PII, high-cardinality IDs, raw coordinates)
DROP_COLS = [
    "Unnamed: 0", "cc_num", "first", "last", "street", "city", "zip", "dob", "unix_time",
    "lat", "long", "merch_lat", "merch_long", "merchant", "job",
]


def engineer_transaction_features(data: pd.DataFrame) -> pd.DataFrame:
    """Derive hour / weekday / night flag / cardholder age / Haversine distance; purge raw PII."""
    out = data.copy()
    out[TIME_COL] = pd.to_datetime(out[TIME_COL])

    out["trans_hour"] = out[TIME_COL].dt.hour.astype(int)
    out["trans_dayofweek"] = out[TIME_COL].dt.dayofweek.astype(int)
    out["is_night_tx"] = out["trans_hour"].isin(NIGHT_HOURS).astype(int)

    dob = pd.to_datetime(out["dob"], errors="coerce")
    out["cardholder_age"] = ((out[TIME_COL] - dob).dt.days / 365.25).clip(lower=18.0, upper=100.0)

    lat1, lon1 = np.radians(out["lat"]), np.radians(out["long"])
    lat2, lon2 = np.radians(out["merch_lat"]), np.radians(out["merch_long"])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    out["geo_distance_km"] = 6371.0 * 2.0 * np.arcsin(np.sqrt(a))

    return out.drop(columns=[c for c in DROP_COLS if c in out.columns])
