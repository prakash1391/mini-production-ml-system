"""Production-style batch scoring CLI.

Examples (from the repository root):
    python serving/predict_batch.py --input-csv data/holdout_test_unseen.csv --output-csv outputs/scored.csv --artifact-dir artifacts
    python serving/predict_batch.py --raw-input --input-csv new_raw_transactions.csv --output-csv outputs/scored.csv --artifact-dir artifacts

Exit codes: 0 success | 2 invalid input (missing columns / ID) | 3 artifact load or integrity failure.
"""
import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("predict_batch")


def load_artifacts(art_dir: Path):
    try:
        manifest = json.loads((art_dir / "model_manifest_v1.json").read_text())
        pipe_path = art_dir / "fraud_pipeline_v1.joblib"
        if hashlib.sha256(pipe_path.read_bytes()).hexdigest() != manifest["artifact_sha256"]:
            raise RuntimeError("SHA-256 mismatch between pipeline file and manifest")
        return manifest, joblib.load(pipe_path)
    except Exception as exc:
        log.error("Artifact load failed: %s", exc)
        sys.exit(3)


def main():
    ap = argparse.ArgumentParser(description="Batch fraud scoring CLI")
    ap.add_argument("--input-csv", required=True, help="Unseen transactions CSV")
    ap.add_argument("--output-csv", required=True, help="Where to write scored records")
    ap.add_argument("--artifact-dir", required=True, help="Directory with serialised artifacts")
    ap.add_argument("--raw-input", action="store_true",
                    help="Input is the RAW schema (dob, lat/long, timestamp...); features are engineered first")
    ap.add_argument("--chunk-size", type=int, default=50_000, help="Rows per chunk (bounds memory use)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    manifest, pipeline = load_artifacts(Path(args.artifact_dir))
    tau, block = float(manifest["optimal_threshold"]), float(manifest["high_risk_block_threshold"])
    guard = float(manifest["amt_guardrail"])
    feature_cols, id_col = manifest["feature_columns"], manifest["id_column"]
    numeric_cols = manifest["numeric_features"] + manifest["binary_features"]

    if args.raw_input:
        sys.path.insert(0, str(ROOT))
        from src.features import engineer_transaction_features

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total, flagged, first = 0, 0, True
    for chunk in pd.read_csv(args.input_csv, chunksize=args.chunk_size):
        if first:
            required = (["trans_date_trans_time", "dob", "lat", "long", "merch_lat", "merch_long", "amt",
                         "city_pop", "category", "gender", "state", id_col] if args.raw_input
                        else feature_cols + [id_col])
            missing = [c for c in required if c not in chunk.columns]
            if missing:
                log.error("Input is missing required columns: %s", missing)
                sys.exit(2)
        feats = engineer_transaction_features(chunk) if args.raw_input else chunk
        if feats[id_col].isna().any():
            log.error("Found %d rows with a missing %s; refusing to score", int(feats[id_col].isna().sum()), id_col)
            sys.exit(2)
        X = feats[feature_cols].copy()
        for c in numeric_cols:
            coerced = pd.to_numeric(X[c], errors="coerce")
            bad = int(coerced.isna().sum() - X[c].isna().sum())
            if bad:
                log.warning("Column %s: %d non-numeric values coerced to NaN (imputed by the pipeline)", c, bad)
            X[c] = coerced
        probs = pipeline.predict_proba(X)[:, 1]
        tiers = np.where(probs >= block, "HIGH_AUTO_BLOCK", np.where(probs >= tau, "MEDIUM_STEP_UP_OTP", "LOW_APPROVE"))
        over = (pd.to_numeric(feats["amt"], errors="coerce").fillna(0).to_numpy() > guard) & (tiers == "LOW_APPROVE")
        tiers = np.where(over, "MEDIUM_STEP_UP_OTP", tiers)          # out-of-support amount guardrail
        res = pd.DataFrame({
            id_col: feats[id_col].values, "fraud_probability": np.round(probs, 6), "decision_threshold": tau,
            "is_flagged": (tiers != "LOW_APPROVE").astype(int), "risk_tier": tiers,
            "model_version": manifest["model_version"],
        })
        res.to_csv(out_path, mode="w" if first else "a", header=first, index=False)
        first = False
        total += len(res)
        flagged += int(res["is_flagged"].sum())

    elapsed = time.perf_counter() - t0
    log.info("Scored %s records in %.3fs (%s records/sec incl. startup) | flagged=%d (%.2f%%) | output=%s",
             f"{total:,}", elapsed, f"{total / max(elapsed, 1e-9):,.0f}", flagged, 100.0 * flagged / max(total, 1), out_path)


if __name__ == "__main__":
    main()
