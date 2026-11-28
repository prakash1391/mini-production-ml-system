"""Empirical latency / throughput profiling for the online API.

    python serving/benchmark.py --base-url http://127.0.0.1:8000 --input-csv data/holdout_test_unseen.csv --n 500 --workers 1 8
"""
import argparse
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

PAYLOAD_FIELDS = ["trans_num", "amt", "city_pop", "trans_hour", "trans_dayofweek", "is_night_tx",
                  "cardholder_age", "geo_distance_km", "category", "gender", "state"]


def make_payloads(df: pd.DataFrame, n: int) -> list:
    rows = df[PAYLOAD_FIELDS].head(n).to_dict(orient="records")
    return [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in rows]


def post(base_url: str, payload: dict, headers: dict = None, timeout: float = 10.0):
    req = urllib.request.Request(f"{base_url}/predict", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read())
            status = r.status
    except urllib.error.HTTPError as e:
        body, status = {}, e.code
    except Exception:
        body, status = {}, -1
    return (time.perf_counter() - t0) * 1000.0, status, body.get("model_status")


def run(base_url: str, payloads: list, workers: int = 1, warmup: int = 50) -> dict:
    """Fire `warmup` un-timed requests, then time every remaining payload with `workers` concurrent clients."""
    for p in payloads[:warmup]:
        post(base_url, p)
    measured = payloads[warmup:]
    t0 = time.perf_counter()
    if workers == 1:
        results = [post(base_url, p) for p in measured]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(lambda p: post(base_url, p), measured))
    wall = time.perf_counter() - t0
    lat = np.array([r[0] for r in results])
    p50, p90, p95, p99 = np.percentile(lat, [50, 90, 95, 99])
    return {"workers": workers, "n": len(results), "p50_ms": p50, "p90_ms": p90, "p95_ms": p95, "p99_ms": p99,
            "max_ms": float(lat.max()), "mean_ms": float(lat.mean()), "throughput_rps": len(results) / wall,
            "errors": int(sum(r[1] != 200 for r in results)),
            "fallbacks": int(sum(r[2] == "DEGRADED_FALLBACK" for r in results)), "latencies_ms": lat}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--input-csv", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--workers", type=int, nargs="+", default=[1])
    a = ap.parse_args()
    pay = make_payloads(pd.read_csv(a.input_csv), a.n + 50)
    for w in a.workers:
        r = run(a.base_url, pay, workers=w)
        r.pop("latencies_ms")
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}))
