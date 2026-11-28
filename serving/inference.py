"""Decoupled, latency-guarded inference engine with a heuristic fallback and a circuit breaker.

Loads only serialised artifacts (joblib pipeline + JSON manifest); it never imports training code.
"""
import hashlib
import json
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from src.features import HIGH_RISK_CATEGORIES


def fallback_score(record: dict) -> float:
    """Zero-dependency rule score used when the model is unavailable (same rules as DomainHeuristic)."""
    amt = float(record.get("amt") or 0.0)
    night = int(record.get("is_night_tx") or 0)
    dist = float(record.get("geo_distance_km") or 0.0)
    risky = str(record.get("category") or "") in HIGH_RISK_CATEGORIES
    score = (0.30 * float(amt > 250.0) + 0.25 * float(amt > 750.0) + 0.25 * float(night == 1 and amt > 150.0)
             + 0.20 * float(risky and amt > 200.0) + 0.15 * float(dist > 85.0))
    return float(np.clip(score, 0.001, 0.999))


def assign_risk_tier(prob: float, tau: float, block_threshold: float) -> str:
    if prob >= block_threshold:
        return "HIGH_AUTO_BLOCK"
    if prob >= tau:
        return "MEDIUM_STEP_UP_OTP"
    return "LOW_APPROVE"


class CircuitBreaker:
    """CLOSED -> (N consecutive failures) -> OPEN -> (cooldown) -> HALF_OPEN -> (1 success) -> CLOSED."""

    def __init__(self, failure_threshold: int = 5, cooldown_s: float = 15.0):
        self.failure_threshold, self.cooldown_s = failure_threshold, cooldown_s
        self._failures, self._opened_at = 0, None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "CLOSED"
            return "HALF_OPEN" if time.monotonic() - self._opened_at >= self.cooldown_s else "OPEN"

    def allow(self) -> bool:
        return self.state != "OPEN"

    def record_success(self):
        with self._lock:
            self._failures, self._opened_at = 0, None

    def record_failure(self):
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_at = time.monotonic()


class FraudInferenceEngine:
    def __init__(self, artifact_dir, timeout_ms: float = 100.0, failure_threshold: int = 5,
                 cooldown_s: float = 15.0, workers: int = 4):
        artifact_dir = Path(artifact_dir)
        self.manifest = json.loads((artifact_dir / "model_manifest_v1.json").read_text())
        pipeline_path = artifact_dir / "fraud_pipeline_v1.joblib"
        digest = hashlib.sha256(pipeline_path.read_bytes()).hexdigest()
        if digest != self.manifest["artifact_sha256"]:
            raise RuntimeError("Artifact integrity check failed: SHA-256 does not match the manifest")
        self.pipeline = joblib.load(pipeline_path)
        self.tau = float(self.manifest["optimal_threshold"])
        self.fallback_tau = float(self.manifest["fallback_threshold"])
        self.block_thr = float(self.manifest["high_risk_block_threshold"])
        self.amt_guardrail = float(self.manifest["amt_guardrail"])
        self.feature_cols = self.manifest["feature_columns"]
        self.timeout_s = timeout_ms / 1000.0
        self.breaker = CircuitBreaker(failure_threshold, cooldown_s)
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="model")
        self._lock = threading.Lock()
        self._counters = {"requests": 0, "fallbacks": 0, "guardrails": 0, "errors": 0}
        self._latencies = deque(maxlen=5000)
        warm = {c: 0 for c in self.feature_cols}
        for c in self.manifest["categorical_features"]:
            warm[c] = "MISSING"
        self.pipeline.predict_proba(pd.DataFrame([warm]))      # remove first-request cold-start spike

    def _predict(self, row: pd.DataFrame) -> float:
        return float(self.pipeline.predict_proba(row)[0, 1])

    def score_one(self, payload: dict, simulate_fault: bool = False) -> dict:
        t0 = time.perf_counter()
        status, reason, prob, guardrail = "HEALTHY_PRIMARY", None, None, False
        try:
            if not self.breaker.allow():
                raise RuntimeError("circuit_open")
            if simulate_fault:
                raise RuntimeError("simulated_model_fault")
            row = pd.DataFrame([payload])[self.feature_cols]
            prob = self._pool.submit(self._predict, row).result(timeout=self.timeout_s)
            if not np.isfinite(prob):
                raise ValueError("non_finite_probability")
            self.breaker.record_success()
        except Exception as exc:
            reason = "timeout" if isinstance(exc, FutureTimeout) else str(exc) or type(exc).__name__
            if reason != "circuit_open":
                self.breaker.record_failure()
            prob, status = fallback_score(payload), "DEGRADED_FALLBACK"

        tau = self.tau if status == "HEALTHY_PRIMARY" else self.fallback_tau
        tier = assign_risk_tier(prob, tau, self.block_thr)
        if status == "HEALTHY_PRIMARY" and float(payload.get("amt") or 0.0) > self.amt_guardrail and tier == "LOW_APPROVE":
            tier, guardrail = "MEDIUM_STEP_UP_OTP", True       # outside training support -> never silently approve

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._counters["requests"] += 1
            self._counters["fallbacks"] += int(status == "DEGRADED_FALLBACK")
            self._counters["guardrails"] += int(guardrail)
            self._latencies.append(elapsed_ms)
        return {
            "trans_num": payload["trans_num"], "fraud_probability": round(prob, 6),
            "decision_threshold": tau, "is_flagged": tier != "LOW_APPROVE", "risk_tier": tier,
            "model_version": self.manifest["model_version"], "model_status": status,
            "fallback_reason": reason, "guardrail_applied": guardrail,
            "inference_latency_ms": round(elapsed_ms, 3),
        }

    def record_error(self):
        with self._lock:
            self._counters["errors"] += 1

    def metrics(self) -> dict:
        with self._lock:
            lat = np.array(self._latencies) if self._latencies else np.array([0.0])
            c = dict(self._counters)
        n = max(c["requests"], 1)
        return {**c, "fallback_rate": c["fallbacks"] / n, "error_rate": c["errors"] / n,
                "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                               "p99": float(np.percentile(lat, 99))},
                "circuit_breaker": self.breaker.state}
