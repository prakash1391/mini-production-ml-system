"""FastAPI online scoring service.

Run from the repository root:
    uvicorn serving.app:app --host 0.0.0.0 --port 8000
Environment: ARTIFACT_DIR (default ./artifacts), MODEL_TIMEOUT_MS (default 100), BREAKER_COOLDOWN_S (default 15).
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse

from serving.inference import FraudInferenceEngine
from serving.schemas import HealthResponse, PredictionResponse, TransactionRequest

ARTIFACT_DIR = Path(os.environ.get("ARTIFACT_DIR", Path(__file__).resolve().parents[1] / "artifacts"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = FraudInferenceEngine(
        ARTIFACT_DIR,
        timeout_ms=float(os.environ.get("MODEL_TIMEOUT_MS", 100)),
        cooldown_s=float(os.environ.get("BREAKER_COOLDOWN_S", 15)),
    )
    yield


app = FastAPI(title="Fraud Scoring API", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    eng = app.state.engine
    state = eng.breaker.state
    return HealthResponse(
        status="ok" if state == "CLOSED" else "degraded",
        model_version=eng.manifest["model_version"],
        artifact_sha256_prefix=eng.manifest["artifact_sha256"][:16],
        optimal_threshold=eng.tau,
        circuit_breaker=state,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(req: TransactionRequest, x_simulate_fault: Optional[str] = Header(default=None)):
    eng = app.state.engine
    try:
        return eng.score_one(req.model_dump(), simulate_fault=(x_simulate_fault or "").lower() == "true")
    except Exception as exc:                        # last-resort guard: never leak a stack trace
        eng.record_error()
        return JSONResponse(status_code=500, content={"detail": "Internal server error", "error": type(exc).__name__})


@app.get("/metrics")
def metrics():
    return app.state.engine.metrics()
