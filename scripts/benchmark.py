"""Measured latency, throughput and scaling. Writes docs/benchmarks.json.

Usage: python scripts/benchmark.py            (needs trained artifacts)
"""
import json
import os
import platform
import statistics as st
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx  # noqa: E402

from src.config import settings as s  # noqa: E402
from src.datagen.synthetic import generate  # noqa: E402
from src.models.prediction import ModelBundle  # noqa: E402
from src.models.training import train  # noqa: E402
from src.valuation.valuation_engine import ValuationEngine  # noqa: E402

PORT = 8765


def pct(values):
    v = sorted(values)
    return {"n": len(v), "p50_ms": round(st.median(v), 2), "p95_ms": round(v[int(0.95 * (len(v) - 1))], 2)}


def timed(fn, n):
    out = []
    for i in range(n):
        t = time.perf_counter()
        fn(i)
        out.append((time.perf_counter() - t) * 1000)
    return out


def main():
    import pandas as pd

    from src.preprocessing.cleaning import load_and_validate
    from src.api.services import to_records
    result = {"environment": {"cpus": os.cpu_count(), "machine": platform.machine(), "python": platform.python_version(),
                              "os": platform.platform()}, "seed": s.SEED}
    engine = ValuationEngine(ModelBundle.load(s.BUNDLE_PATH))
    clean = load_and_validate(s.BONDS_CSV).clean
    last = clean[clean.observation_date == clean.observation_date.max()]
    bonds = to_records(last.head(300))
    engine.value(bonds[0])
    result["engine_single_valuation"] = pct(timed(lambda i: engine.value(bonds[i % len(bonds)]), 300))
    t = time.perf_counter()
    engine.value_many(bonds)
    result["engine_batch"] = {"bonds": len(bonds), "bonds_per_second": round(len(bonds) / (time.perf_counter() - t), 1)}

    tmp = Path(tempfile.mkdtemp())
    env = {**os.environ, "DATABASE_URL": f"sqlite:///{tmp / 'bench.db'}", "LOG_LEVEL": "WARNING", "OMP_NUM_THREADS": "1"}
    start = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.api.main:app", "--port", str(PORT), "--no-access-log"],
                            cwd=s.ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{PORT}/api/v1", timeout=60, trust_env=False) as c:
            while True:
                try:
                    c.get("health").raise_for_status()
                    break
                except httpx.HTTPError:
                    if proc.poll() is not None or time.perf_counter() - start > 120:
                        raise SystemExit("API failed to start")
                    time.sleep(0.2)
            result["api_startup_seconds"] = round(time.perf_counter() - start, 1)
            body = lambda i: {"bond": {k: v for k, v in bonds[i % len(bonds)].items() if v is not None}}
            post = lambda path: lambda i: c.post(path, json=body(i)).raise_for_status()
            result["api_predict"] = pct(timed(post("valuation/predict"), 200))
            result["api_explain"] = pct(timed(post("explain"), 50))
            result["api_stress"] = pct(timed(post("stress-test"), 50))
            for workers in (1, 8):
                t = time.perf_counter()
                with ThreadPoolExecutor(workers) as ex:
                    list(ex.map(post("valuation/predict"), range(200)))
                result[f"api_throughput_rps_{workers}_clients"] = round(200 / (time.perf_counter() - t), 1)
    finally:
        proc.terminate()
        proc.wait()

    previous = s.ROOT / "docs" / "benchmarks.json"
    scaling = json.loads(previous.read_text())["scaling"] if "--skip-scaling" in sys.argv else []
    for mult in (() if scaling else (1, 10)):
        obs, curves = generate(s.SEED, 220 * mult, 1400 * mult)
        obs.to_csv(tmp / "o.csv", index=False)
        curves.to_csv(tmp / "c.csv", index=False)
        m = train(tmp / "o.csv", tmp / "c.csv", tmp / "b.joblib", tmp / "m.json")
        scaling.append({"multiplier": mult, "observations": len(obs), **m["timings_seconds"],
                        "bundle_mb": round((tmp / "b.joblib").stat().st_size / 1e6, 1),
                        "test_seen_spread_mae_bps": round(m["comparison"]["hist_gb_monotone"]["test_seen"]["spread_bps"]["mae"], 2)})
        print(scaling[-1], flush=True)
    result["scaling"] = scaling
    out = s.ROOT / "docs" / "benchmarks.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
