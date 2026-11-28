"""Model definitions, leak-free preprocessing, training, threshold tuning, champion selection and export.

Run end-to-end from the repository root:
    python -m src.train --data data/raw/fraudTrain.csv --artifact-dir artifacts
"""
import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.evaluate import (THRESHOLD_GRID, expected_financial_loss, no_model_loss, select_threshold,
                          sweep_thresholds)
from src.features import (BINARY_FEATURES, CATEGORICAL_FEATURES, FEATURE_COLS, HIGH_RISK_CATEGORIES,
                          ID_COL, NUMERIC_FEATURES, TARGET_COL, TIME_COL)

SEED = 42
BLOCK_THRESHOLD = 0.85          # probability above which a transaction is auto-blocked (HIGH tier)
CHAMPION_RULE = "val_cost"      # "val_cost" (default) or "val_pr_auc" -- decided on VALIDATION data only


class DomainHeuristicClassifier(BaseEstimator, ClassifierMixin):
    """Interpretable rule engine: scores in [0, 1] from raw request-time features, no learned parameters."""

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        amt = pd.to_numeric(X["amt"], errors="coerce").fillna(0.0).to_numpy()
        night = pd.to_numeric(X["is_night_tx"], errors="coerce").fillna(0).to_numpy()
        dist = pd.to_numeric(X["geo_distance_km"], errors="coerce").fillna(0.0).to_numpy()
        risky = X["category"].fillna("").astype(str).isin(HIGH_RISK_CATEGORIES).to_numpy()
        score = (
            0.30 * (amt > 250.0) + 0.25 * (amt > 750.0)
            + 0.25 * ((night == 1) & (amt > 150.0))
            + 0.20 * (risky & (amt > 200.0)) + 0.15 * (dist > 85.0)
        ).astype(float)
        p1 = np.clip(score, 0.001, 0.999)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.45).astype(int)


def build_preprocessor() -> ColumnTransformer:
    """Imputer -> scaler / encoder per column group. Fit on TRAIN only; transform everywhere else."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())])
    binary = Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, NUMERIC_FEATURES), ("bin", binary, BINARY_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)],
        remainder="drop", n_jobs=1, verbose_feature_names_out=False,
    )


def build_models(seed: int = SEED) -> dict:
    """Registry of the five candidates. `baseline=True` models are not eligible to be champion."""
    return {
        "DummyPrior": {"estimator": DummyClassifier(strategy="prior", random_state=seed),
                       "uses_raw": False, "baseline": True},
        "DomainHeuristic": {"estimator": DomainHeuristicClassifier(), "uses_raw": True, "baseline": True},
        "LogisticRegression": {"estimator": LogisticRegression(C=1.0, class_weight="balanced", max_iter=500,
                                                              solver="lbfgs", random_state=seed),
                               "uses_raw": False, "baseline": False},
        "RandomForest": {"estimator": RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=10,
                                                            max_features="sqrt", class_weight="balanced_subsample",
                                                            n_jobs=2, random_state=seed),
                         "uses_raw": False, "baseline": False},
        "HistGradientBoosting": {"estimator": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=23, min_samples_leaf=20, l2_regularization=2.0,
            class_weight="balanced", random_state=seed), "uses_raw": False, "baseline": False},
    }


def train_and_score(registry: dict, y_train, splits: dict) -> dict:
    """Fit every candidate on TRAIN and score validation + test.

    splits = {"train": (X_raw, X_proc), "val": (X_raw, X_proc), "test": (X_raw, X_proc)}
    """
    for name, spec in registry.items():
        est = spec["estimator"]
        pick = (lambda s: splits[s][0]) if spec["uses_raw"] else (lambda s: splits[s][1])
        t0 = time.perf_counter()
        est.fit(pick("train"), y_train)
        spec["train_sec"] = time.perf_counter() - t0
        if hasattr(est, "n_jobs"):          # single-record serving must not pay thread-dispatch overhead
            est.n_jobs = 1
        t1 = time.perf_counter()
        spec["test_probs"] = est.predict_proba(pick("test"))[:, 1]
        spec["infer_ms_per_1k"] = (time.perf_counter() - t1) * 1000.0 / (len(spec["test_probs"]) / 1000.0)
        spec["val_probs"] = est.predict_proba(pick("val"))[:, 1]
    return registry


def tune_thresholds(registry: dict, y_val, grid=THRESHOLD_GRID, c_fn=None, c_fp=None) -> dict:
    """Pick the cost-minimising threshold per model on VALIDATION data only."""
    kw = {k: v for k, v in (("c_fn", c_fn), ("c_fp", c_fp)) if v is not None}
    for name, spec in registry.items():
        losses = sweep_thresholds(y_val, spec["val_probs"], grid, **kw)
        spec["val_loss_curve"] = losses
        if name == "DummyPrior":
            spec["optimal_tau"] = 0.50
            spec["val_min_loss"] = float(expected_financial_loss(y_val, (spec["val_probs"] >= 0.5).astype(int), **kw))
        else:
            spec["optimal_tau"] = select_threshold(losses, grid)
            spec["val_min_loss"] = float(losses.min())
    return registry


def select_champion(registry: dict, y_val, rule: str = CHAMPION_RULE) -> str:
    """Champion = best non-baseline model by a rule that uses VALIDATION data only (never the test set)."""
    eligible = {n: s for n, s in registry.items() if not s["baseline"]}
    val_ap = {n: average_precision_score(y_val, s["val_probs"]) for n, s in eligible.items()}
    if rule == "val_cost":
        return min(eligible, key=lambda n: (eligible[n]["val_min_loss"], -val_ap[n]))
    if rule == "val_pr_auc":
        return max(eligible, key=lambda n: val_ap[n])
    raise ValueError(f"Unknown champion rule: {rule}")


def export_artifacts(artifact_dir, preprocessor, champion_name, registry, X_train, y_test, extra_metrics=None) -> dict:
    """Serialise the fitted pipeline, drift-reference distributions and a governance manifest."""
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    champ = registry[champion_name]
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", champ["estimator"])])

    pipeline_path = artifact_dir / "fraud_pipeline_v1.joblib"
    joblib.dump(pipeline, pipeline_path, compress=3)
    sha = hashlib.sha256(pipeline_path.read_bytes()).hexdigest()

    drift_reference = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_train_records": int(len(X_train)),
        "numeric_samples": {c: X_train[c].dropna().to_numpy()
                            for c in ["amt", "city_pop", "trans_hour", "cardholder_age", "geo_distance_km"]},
        # Out-of-sample (validation-period) scores: training scores are over-fitted and would be a biased reference
        "score_sample": np.asarray(champ["val_probs"]),
        "categorical_priors": {c: X_train[c].fillna("MISSING").value_counts(normalize=True).to_dict()
                               for c in CATEGORICAL_FEATURES},
        "null_rates": X_train[FEATURE_COLS].isna().mean().to_dict(),
    }
    joblib.dump(drift_reference, artifact_dir / "drift_reference_v1.joblib", compress=3)

    p_test = champ["test_probs"]
    pred = (p_test >= champ["optimal_tau"]).astype(int)
    manifest = {
        "model_name": f"bfsi_realtime_fraud_{champion_name.lower()}",
        "champion": champion_name,
        "model_version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "champion_selection_rule": CHAMPION_RULE,
        "optimal_threshold": round(float(champ["optimal_tau"]), 6),
        "fallback_threshold": round(float(registry["DomainHeuristic"]["optimal_tau"]), 6),
        "high_risk_block_threshold": BLOCK_THRESHOLD,
        # Amounts above 1.5x the largest training amount are outside the model's support -> force step-up
        "amt_guardrail": round(float(X_train["amt"].max()) * 1.5, 2),
        "id_column": ID_COL,
        "feature_columns": FEATURE_COLS,
        "numeric_features": NUMERIC_FEATURES,
        "binary_features": BINARY_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "artifact_sha256": sha,
        "holdout_test_metrics": {
            "pr_auc": round(float(average_precision_score(y_test, p_test)), 5),
            "roc_auc": round(float(roc_auc_score(y_test, p_test)), 5),
            "f1_macro": round(float(f1_score(y_test, pred, average="macro")), 5),
            "loss_saved_pct": round(float((no_model_loss(y_test) - expected_financial_loss(y_test, pred))
                                          / no_model_loss(y_test) * 100.0), 2),
        },
        "library_versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
    }
    if extra_metrics:
        manifest.update(extra_metrics)
    (artifact_dir / "model_manifest_v1.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    """Reproducible command-line training run (no plots): load -> split -> fit -> tune -> select -> export."""
    from src.data_pipeline import chronological_split, leakage_audit, load_raw_transactions, prepare_dataset

    ap = argparse.ArgumentParser(description="Train the fraud model and export production artifacts")
    ap.add_argument("--data", required=True, help="Path to the raw transactions CSV")
    ap.add_argument("--artifact-dir", default="artifacts")
    ap.add_argument("--max-records", type=int, default=15_000)
    args = ap.parse_args()

    df_raw, _ = load_raw_transactions([args.data], "", Path("data/raw/_unused.csv"))
    _, df = prepare_dataset(df_raw, args.max_records)
    train, val, test, _, _ = chronological_split(df)
    leakage_audit(train, val, test, df)

    X_tr, X_va, X_te = train[FEATURE_COLS], val[FEATURE_COLS], test[FEATURE_COLS]
    y_tr, y_va, y_te = train[TARGET_COL].values, val[TARGET_COL].values, test[TARGET_COL].values

    pre = build_preprocessor()
    splits = {"train": (X_tr, pre.fit_transform(X_tr)), "val": (X_va, pre.transform(X_va)), "test": (X_te, pre.transform(X_te))}
    registry = train_and_score(build_models(), y_tr, splits)
    tune_thresholds(registry, y_va)
    champion = select_champion(registry, y_va)
    manifest = export_artifacts(args.artifact_dir, pre, champion, registry, X_tr, y_te)
    print(json.dumps({k: manifest[k] for k in ("champion", "optimal_threshold", "holdout_test_metrics")}, indent=2))


if __name__ == "__main__":
    main()
