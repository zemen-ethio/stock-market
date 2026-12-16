"""Throughput benchmark on synthetic series.  python -m pipeline.benchmark"""
import json
import os
import platform
import time
import numpy as np
from pipeline.model import build_model, forecast_batch, synthetic_walks, H, CTX


def main():
    t0 = time.time()
    model = build_model()
    load_s = time.time() - t0

    # warm-up (first call can include lazy initialisation)
    forecast_batch(model, synthetic_walks(4, seed=99), chunk=4)

    results = []
    for n in (8, 32, 64):
        series = synthetic_walks(n, seed=n)
        t = time.time()
        forecast_batch(model, series, chunk=n)
        dt = time.time() - t
        results.append({"batch": n, "seconds": round(dt, 2), "sec_per_series": round(dt / n, 3)})
        print(results[-1], flush=True)

    best = min(r["sec_per_series"] for r in results)
    est = {str(u): round(u * best / 60, 1) for u in (100, 500, 1000)}
    out = {
        "model_load_seconds": round(load_s, 1),
        "context": CTX, "horizon": H,
        "cpu_count": os.cpu_count(), "platform": platform.platform(),
        "results": results,
        "estimated_minutes_for_universe_at_best_rate": est,
    }
    os.makedirs("out", exist_ok=True)
    with open("out/benchmark.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write("## Phase 0 benchmark\n\n```json\n" + json.dumps(out, indent=2) + "\n```\n")


if __name__ == "__main__":
    main()
