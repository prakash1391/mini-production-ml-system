# Mini Production ML System - Real-Time & Batch Fraud Detection

BITS Pilani WILP - ML Model Engineering, Graded Assignment 1 (Option B: financial transaction fraud detection).
End-to-end system: leak-free temporal pipeline -> cost-sensitive model -> serialized artifacts -> **FastAPI** service + **batch CLI** -> latency profiling -> PSI/KS drift monitoring -> circuit-breaker fallback.

**Champion model:** `HistGradientBoosting` (selected on validation data) | tau* = 0.014849 | holdout PR-AUC 0.65642 | holdout loss saved 88.88% | API latency p50 / p95 / p99 = 15.1 / 24.1 / 25.9 ms (sequential, 500 requests)

## Results snapshot (holdout test, thresholds tuned on validation)
| Model | PR-AUC | ROC-AUC | F1-macro | Loss saved vs no model (95% CI) |
|---|---|---|---|---|
| DummyPrior | 0.010 | 0.500 | 0.497 | 0.0% [0, 0] |
| DomainHeuristic | 0.496 | 0.984 | 0.736 | 84.0% [67, 97] |
| LogisticRegression | 0.055 | 0.806 | 0.529 | 10.3% [-4, 26] |
| RandomForest | 0.464 | 0.993 | 0.742 | 88.5% [72, 98] |
| HistGradientBoosting (champion) | 0.656 | 0.993 | 0.763 | 88.9% [76, 98] |

Only 22 fraud cases exist in the holdout, so intervals are wide; see the report for the full discussion and limitations.

## Repository layout
```
README.md  requirements.txt  .gitignore
notebooks/   executed notebook that generated and exercised this repository (with all outputs)
data/        engineered data and small holdout samples; raw CSV goes in data/raw/ (git-ignored)
artifacts/   fraud_pipeline_v1.joblib · drift_reference_v1.joblib · model_manifest_v1.json
src/         features.py (shared stateless features) · data_pipeline.py · train.py · evaluate.py
serving/     app.py (FastAPI) · schemas.py (Pydantic v2) · inference.py (engine + breaker) · predict_batch.py · benchmark.py
tests/       test_serving.py
examples/    valid_request.json · invalid_request.json
outputs/     figures (PNG) and scored CSV examples
```

## Requirements
Python 3.13.18 (the version used to produce the results) and the exact package versions in `requirements.txt`.
The serialized pipeline is a scikit-learn pickle, so install the **pinned** versions before loading `artifacts/`.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quickstart
```bash
# 0) Run the tests (schema contracts, inference integrity, API round-trip)
pytest -q tests

# 1) Online service (FastAPI)
uvicorn serving.app:app --host 0.0.0.0 --port 8000
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d @examples/valid_request.json
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d @examples/invalid_request.json      # HTTP 422
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -H "X-Simulate-Fault: true" -d @examples/valid_request.json   # rule fallback
curl -s localhost:8000/metrics

# 2) Batch scoring (feature schema, or raw schema with --raw-input)
python serving/predict_batch.py --input-csv data/holdout_test_unseen.csv --output-csv outputs/scored.csv --artifact-dir artifacts
python serving/predict_batch.py --raw-input --input-csv data/holdout_test_unseen_raw.csv --output-csv outputs/scored_raw.csv --artifact-dir artifacts

# 3) Latency / throughput benchmark (service must be running)
python serving/benchmark.py --base-url http://127.0.0.1:8000 --input-csv data/holdout_test_unseen.csv --n 500 --workers 1 8

# 4) Retrain from the raw CSV and re-export artifacts
python -m src.train --data data/raw/fraud_transactions_15k.csv --artifact-dir artifacts
```
Environment variables for the API: `ARTIFACT_DIR`, `MODEL_TIMEOUT_MS` (default 100), `BREAKER_COOLDOWN_S` (default 15).
Windows without curl: use `curl.exe` in PowerShell, Git Bash, or send the same JSON files with any HTTP client.

## Data
Shenoy, K. (2020). *Credit Card Transactions Fraud Detection Dataset*. Kaggle. https://www.kaggle.com/datasets/kartik2112/fraud-detection
(simulated card transactions generated with the Sparkov Data Generation tool; January 2019 - December 2020).
Download `fraudTrain.csv` from Kaggle into `data/raw/`. The pipeline sorts by timestamp and keeps the earliest 15,000 transactions (`--max-records`). The raw file is not committed.

To recreate the 15k extract from the full Kaggle file:
python scripts/make_15k_sample.py --input data/raw/fraudTrain.csv --output data/raw/fraud_transactions_15k.csv

## Design notes
Chronological 70/15/15 split; preprocessing fit on train only; class-weighted models + cost-optimal threshold on validation; champion chosen on validation only; SHA-256 artifact integrity check; strict Pydantic v2 contracts (HTTP 422); out-of-support amount guardrail; real model deadline + rule fallback + circuit breaker; PSI/KS drift monitors.
