"""Unit tests for schema contracts and inference integrity. Run from the repo root:  pytest -q tests"""
import os
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("ARTIFACT_DIR", str(ROOT / "artifacts"))

from serving.schemas import TransactionRequest  # noqa: E402

VALID = {"trans_num": "TXN_TEST_001", "amt": 42.5, "city_pop": 151785, "trans_hour": 14, "trans_dayofweek": 2,
         "is_night_tx": 0, "cardholder_age": 38.5, "geo_distance_km": 18.4, "category": "grocery_pos",
         "gender": "F", "state": "CA"}
HAVE_ARTIFACTS = (ROOT / "artifacts" / "model_manifest_v1.json").exists()


def test_valid_payload_accepted():
    assert TransactionRequest(**VALID).amt == 42.5


def test_optional_fields_may_be_null():
    TransactionRequest(**{**VALID, "city_pop": None, "cardholder_age": None, "geo_distance_km": None, "state": None})


@pytest.mark.parametrize("bad", [
    {"amt": -5.0}, {"amt": 0.0}, {"trans_hour": 27}, {"trans_dayofweek": 9},
    {"is_night_tx": 1},                    # inconsistent with trans_hour=14
    {"category": "   "}, {"unexpected_field": 1},
])
def test_invalid_payload_rejected(bad):
    with pytest.raises(ValidationError):
        TransactionRequest(**{**VALID, **bad})


def test_missing_required_field_rejected():
    payload = dict(VALID)
    payload.pop("amt")
    with pytest.raises(ValidationError):
        TransactionRequest(**payload)


@pytest.fixture(scope="module")
def engine():
    if not HAVE_ARTIFACTS:
        pytest.skip("artifacts not built yet - run the notebook or `python -m src.train` first")
    from serving.inference import FraudInferenceEngine
    return FraudInferenceEngine(ROOT / "artifacts", cooldown_s=0.2)


@pytest.mark.skipif(not HAVE_ARTIFACTS, reason="artifacts not built")
def test_primary_scoring_returns_valid_probability(engine):
    out = engine.score_one(TransactionRequest(**VALID).model_dump())
    assert out["model_status"] == "HEALTHY_PRIMARY" and 0.0 <= out["fraud_probability"] <= 1.0


@pytest.mark.skipif(not HAVE_ARTIFACTS, reason="artifacts not built")
def test_unseen_category_and_nulls_do_not_crash(engine):
    p = TransactionRequest(**{**VALID, "category": "crypto_exchange", "state": None, "geo_distance_km": None}).model_dump()
    assert engine.score_one(p)["model_status"] == "HEALTHY_PRIMARY"


@pytest.mark.skipif(not HAVE_ARTIFACTS, reason="artifacts not built")
def test_fault_injection_uses_fallback(engine):
    out = engine.score_one(TransactionRequest(**VALID).model_dump(), simulate_fault=True)
    assert out["model_status"] == "DEGRADED_FALLBACK" and out["fallback_reason"] == "simulated_model_fault"


@pytest.mark.skipif(not HAVE_ARTIFACTS, reason="artifacts not built")
def test_extreme_amount_is_never_silently_approved(engine):
    huge = TransactionRequest(**{**VALID, "amt": 900_000.0}).model_dump()
    assert engine.score_one(huge)["risk_tier"] != "LOW_APPROVE"


@pytest.mark.skipif(not HAVE_ARTIFACTS, reason="artifacts not built")
def test_api_roundtrip_and_422():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from serving.app import app
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] in ("ok", "degraded")
        assert client.post("/predict", json=VALID).status_code == 200
        assert client.post("/predict", json={**VALID, "amt": -1}).status_code == 422
