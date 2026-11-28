"""Ingestion, cleaning and leak-free chronological splitting."""
import urllib.request
from pathlib import Path
from typing import Iterable, Tuple

import pandas as pd

from src.features import ID_COL, TARGET_COL, TIME_COL, FEATURE_COLS, engineer_transaction_features


def load_raw_transactions(local_candidates: Iterable, drive_file_id: str, cache_path: Path) -> Tuple[pd.DataFrame, str]:
    """Load the raw CSV from the first existing local path; otherwise download from Google Drive once and cache it."""
    for cand in local_candidates:
        if cand and Path(str(cand)).is_file():
            return pd.read_csv(cand), f"local file: {cand}"

    if not drive_file_id:
        tried = [str(c) for c in local_candidates if c]
        raise FileNotFoundError(
            "Raw data file not found. Looked for: " + (", ".join(tried) or "(no paths given)") + ".\n"
            "Download fraudTrain.csv from https://www.kaggle.com/datasets/kartik2112/fraud-detection "
            "into data/raw/ (or pass --data <path>), or use the 15k extract made by scripts/make_15k_sample.py."
        )

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?export=download&id={drive_file_id}"
    try:
        urllib.request.urlretrieve(url, cache_path)
    except Exception as exc:  # network / permission failure
        raise RuntimeError(
            "Could not download the dataset from Google Drive. Place the CSV next to the notebook as "
            "'fraudTrain.csv' (or set the FRAUD_CSV environment variable) and re-run."
        ) from exc

    head = cache_path.read_text(errors="ignore")[:200].lower()
    if "<!doctype html" in head or "<html" in head:
        cache_path.unlink(missing_ok=True)
        raise ValueError(
            "Google Drive returned an HTML page instead of CSV data. Check that link sharing is "
            "'Anyone with the link', or place the CSV locally as 'fraudTrain.csv'."
        )
    return pd.read_csv(cache_path), f"Google Drive download (cached at {cache_path})"


def prepare_dataset(df_raw: pd.DataFrame, max_records: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sort strictly by time, keep the earliest `max_records` rows, return (raw_sorted, engineered)."""
    df_raw = df_raw.copy()
    df_raw[TIME_COL] = pd.to_datetime(df_raw[TIME_COL])
    df_raw = df_raw.sort_values(TIME_COL, kind="stable").reset_index(drop=True)
    if len(df_raw) > max_records:
        df_raw = df_raw.iloc[:max_records].copy().reset_index(drop=True)
    return df_raw, engineer_transaction_features(df_raw)


def chronological_split(df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15):
    """Zero-shuffle split on a time-sorted frame: earliest -> train, middle -> validation, latest -> test."""
    n = len(df)
    train_end = int(train_frac * n)
    val_end = int((train_frac + val_frac) * n)
    train = df.iloc[:train_end].copy().reset_index(drop=True)
    val = df.iloc[train_end:val_end].copy().reset_index(drop=True)
    test = df.iloc[val_end:].copy().reset_index(drop=True)
    return train, val, test, train_end, val_end


def leakage_audit(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, full: pd.DataFrame) -> dict:
    """Automated leakage assertions. Raises AssertionError on any violation; returns the evidence on success."""
    assert train[TIME_COL].max() <= val[TIME_COL].min(), "Temporal leakage between Train and Val!"
    assert val[TIME_COL].max() <= test[TIME_COL].min(), "Temporal leakage between Val and Test!"
    assert not set(train[ID_COL]) & set(val[ID_COL]), "ID overlap Train/Val!"
    assert not set(val[ID_COL]) & set(test[ID_COL]), "ID overlap Val/Test!"
    assert not set(train[ID_COL]) & set(test[ID_COL]), "ID overlap Train/Test!"
    assert TARGET_COL not in FEATURE_COLS and ID_COL not in FEATURE_COLS and TIME_COL not in FEATURE_COLS
    assert len(train) + len(val) + len(test) == len(full)
    return {
        "train_max": train[TIME_COL].max(), "val_min": val[TIME_COL].min(),
        "val_max": val[TIME_COL].max(), "test_min": test[TIME_COL].min(),
        "checks_passed": 7,
    }
