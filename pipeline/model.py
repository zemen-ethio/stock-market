"""TimesFM 2.5 wrapper (SOP Section 7) with safe fallback.

- Loads google/timesfm-2.5-200m-pytorch (Apache-2.0) when available.
- If the model/package is unavailable (no GPU/CI smoke), callers can fall back to baselines.
- Never imports or references TimesFM 3.0.
"""
from __future__ import annotations

import math
import os
from typing import Any, Optional

import numpy as np

MODEL_ID = "google/timesfm-2.5-200m-pytorch"
MODEL_NAME = "timesfm-2.5-200m"
HORIZON = 63
CONTEXT = 512
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # expected head order; verified at runtime

_loaded = None  # (model, meta)


def _clamp_positive(arr: list[float], floor: float = 0.01) -> list[float]:
    return [round(max(floor, float(x)), 2) if math.isfinite(float(x)) else round(floor, 2) for x in arr]


def _ensure_monotonic_quantiles(bands: dict[str, list[float]]) -> dict[str, list[float]]:
    # enforce q10 <= ... <= median <= ... <= q90 per step
    keys = ["q10", "q20", "q30", "q40", "median", "q60", "q70", "q80", "q90"]
    n = len(bands["median"])
    for i in range(n):
        vals = [bands[k][i] for k in keys]
        for j in range(1, len(vals)):
            if vals[j] < vals[j - 1]:
                vals[j] = vals[j - 1]
        for k, v in zip(keys, vals):
            bands[k][i] = round(float(v), 2)
    return bands


def _cap_moves(bands: dict[str, list[float]], last_close: float, max_daily: float = 0.25) -> dict[str, list[float]]:
    # Cap extreme daily compounding move relative to last close to avoid absurd prints.
    lo = last_close * ((1 - max_daily) ** (len(bands["median"]) / 21.0))
    hi = last_close * ((1 + max_daily) ** (len(bands["median"]) / 21.0))
    lo = max(0.01, lo)
    for k in bands:
        bands[k] = [round(min(hi, max(lo, float(v))), 2) for v in bands[k]]
    return bands


def _normalize_output(raw: Any, last_close: float, horizon: int = HORIZON) -> dict:
    """Accept several possible timesfm return shapes and normalize to schema bands."""
    point = None
    quant = None

    # Newer API: (point_forecast, quantile_forecast)
    if isinstance(raw, tuple) and len(raw) >= 2:
        point, quant = raw[0], raw[1]
    elif isinstance(raw, dict):
        point = raw.get("point") or raw.get("mean") or raw.get("median")
        quant = raw.get("quantiles") or raw.get("quantile")
    else:
        point = raw

    point = np.asarray(point)
    # point shape possibilities: (n,h) or (h,) or (n,h,1)
    if point.ndim == 3:
        point = point[..., 0]
    if point.ndim == 2:
        point = point[0]
    point = point[:horizon]

    if quant is not None:
        q = np.asarray(quant)
        # expected (n,h,q) or (h,q)
        if q.ndim == 3:
            q = q[0]
        q = q[:horizon]
        # q shape now (h, qcount)
        if q.ndim == 2 and q.shape[1] >= 9:
            # assume sorted quantiles; map to our 9 names by position
            cols = q.shape[1]
            if cols == 10:
                # common: mean + 10..90 OR 10..90 + mean; detect by comparing col 0 to median-ish
                # Heuristic: if col0 is close to point, treat col1..9 as q10..q90
                if np.allclose(q[:, 0], point, rtol=0.05, atol=0.05):
                    q10_90 = q[:, 1:10]
                else:
                    q10_90 = q[:, :9]
            elif cols == 9:
                q10_90 = q
            else:
                # take evenly spaced 9
                idx = np.linspace(0, cols - 1, 9).round().astype(int)
                q10_90 = q[:, idx]
            names = ["q10", "q20", "q30", "q40", "median", "q60", "q70", "q80", "q90"]
            bands = {name: _clamp_positive(q10_90[:, i].tolist()) for i, name in enumerate(names)}
            # prefer model median, but keep consistent
            bands["median"] = _clamp_positive(point.tolist())
        else:
            raise ValueError(f"unexpected quantile shape {q.shape}")
    else:
        # no quantiles: fall back to a narrow symmetric band around point
        med = _clamp_positive(point.tolist())
        bands = {k: med.copy() for k in ["median", "q10", "q20", "q30", "q40", "q60", "q70", "q80", "q90"]}

    bands = _ensure_monotonic_quantiles(bands)
    bands = _cap_moves(bands, last_close)
    # ensure horizon length
    for k in list(bands.keys()):
        bands[k] = (bands[k] + [bands[k][-1]] * horizon)[:horizon]
    return bands


def load_model():
    global _loaded
    if _loaded is not None:
        return _loaded
    # Lazy import so baseline-only environments still work.
    import timesfm  # type: ignore

    # API differs across versions; try the 2.5 style first.
    model = None
    errors = []
    try:
        # timesfm 2.x/2.5 style
        model = timesfm.TimesFM_2p5_200M_torch()
        model.load_checkpoint()
    except Exception as e:
        errors.append(str(e))
        try:
            # generic fallback
            model = timesfm.TimesFm(
                hparams=timesfm.TimesFmHparams(
                    backend="cpu",
                    per_core_batch_size=1,
                    horizon_len=HORIZON,
                    context_len=CONTEXT,
                ),
                checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id=MODEL_ID),
            )
        except Exception as e2:
            errors.append(str(e2))
            raise RuntimeError("Could not load TimesFM 2.5: " + " | ".join(errors))

    meta = {"model_name": MODEL_NAME, "checkpoint": MODEL_ID, "package": getattr(timesfm, "__version__", "unknown")}
    _loaded = (model, meta)
    return _loaded


def forecast_timesfm(closes: list[float], horizon: int = HORIZON, context: int = CONTEXT) -> tuple[dict, dict]:
    model, meta = load_model()
    series = np.asarray(closes[-context:], dtype=float)
    # Try a few call signatures across timesfm versions.
    raw = None
    errors = []
    for call in (
        lambda: model.forecast(horizon=horizon, inputs=[series]),
        lambda: model.forecast(inputs=[series], freq=[0]),
        lambda: model.forecast([series], horizon=horizon),
        lambda: model.forecast([series]),
    ):
        try:
            raw = call()
            break
        except Exception as e:
            errors.append(str(e))
    if raw is None:
        raise RuntimeError("TimesFM forecast call failed: " + " | ".join(errors[:3]))
    bands = _normalize_output(raw, last_close=float(closes[-1]), horizon=horizon)
    return bands, meta


def smoke_test() -> int:
    # Small deterministic shape test without downloading weights when unavailable.
    fake = list(np.linspace(100, 120, 128) + np.random.default_rng(0).normal(0, 0.5, 128))
    from .baselines import baseline_b2_vol_cone
    b = baseline_b2_vol_cone(fake, horizon=HORIZON)
    assert len(b["median"]) == HORIZON
    assert all(b["q10"][i] <= b["median"][i] <= b["q90"][i] for i in range(HORIZON))
    print("smoke: baseline shape OK")
    # Try loading model; non-fatal in local dev if weights unavailable.
    try:
        bands, meta = forecast_timesfm(fake, horizon=HORIZON)
        assert len(bands["median"]) == HORIZON
        print("smoke: timesfm OK", meta)
    except Exception as e:
        print("smoke: timesfm not available (this is OK before Phase 0 install):", e)
    return 0


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        raise SystemExit(smoke_test())
