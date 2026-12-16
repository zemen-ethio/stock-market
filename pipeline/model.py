"""TimesFM 2.5 wrapper (SOP Section 7) with safe fallback.

- Loads google/timesfm-2.5-200m-pytorch (Apache-2.0) when available.
- If the model/package is unavailable, callers can fall back to baselines.
- Never imports or references TimesFM 3.0.
"""
from __future__ import annotations

import math
import traceback
from typing import Any

import numpy as np

MODEL_ID = "google/timesfm-2.5-200m-pytorch"
MODEL_NAME = "timesfm-2.5-200m"
HORIZON = 63
CONTEXT = 512
# q array last axis (2.5 API): [mean, q10, q20, q30, q40, q50, q60, q70, q80, q90]
Q50 = 5

_loaded = None  # (model, meta)
_last_error: str | None = None


def get_last_error() -> str | None:
    return _last_error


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
    # Cap extreme compounding move relative to last close to avoid absurd prints.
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
            cols = q.shape[1]
            if cols == 10:
                # 2.5 API: [mean, q10,q20,q30,q40,q50,q60,q70,q80,q90]
                # Heuristic: if col0 is close to point, treat col1..9 as q10..q90
                if np.allclose(q[:, 0], point, rtol=0.05, atol=0.05):
                    q10_90 = q[:, 1:10]
                elif np.allclose(q[:, Q50], point, rtol=0.05, atol=0.05):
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
    global _loaded, _last_error
    if _loaded is not None:
        return _loaded
    # Lazy import so baseline-only environments still work.
    import timesfm  # type: ignore

    errors: list[str] = []
    model = None

    # Preferred: TimesFM 2.5 PyTorch API (google-research/timesfm 2.5)
    try:
        if hasattr(timesfm, "TimesFM_2p5_200M_torch"):
            # from_pretrained may return a wrapper/module depending on version.
            loader = timesfm.TimesFM_2p5_200M_torch
            model = loader.from_pretrained(MODEL_ID) if hasattr(loader, "from_pretrained") else loader()
            # compile/configure if supported
            if hasattr(model, "compile") and hasattr(timesfm, "ForecastConfig"):
                try:
                    import torch  # noqa: F401
                    try:
                        import torch as _torch
                        _torch.set_float32_matmul_precision("high")
                    except Exception:
                        pass
                except Exception:
                    pass
                cfg_kwargs = dict(
                    max_context=1024,
                    max_horizon=256,
                    normalize_inputs=True,
                    use_continuous_quantile_head=True,
                    force_flip_invariance=True,
                    infer_is_positive=True,
                    fix_quantile_crossing=True,
                )
                # filter kwargs to what ForecastConfig accepts (API may evolve)
                try:
                    import inspect
                    params = set(inspect.signature(timesfm.ForecastConfig).parameters.keys())
                    cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in params}
                except Exception:
                    pass
                model.compile(timesfm.ForecastConfig(**cfg_kwargs))
            elif hasattr(model, "load_checkpoint"):
                model.load_checkpoint()
        else:
            errors.append(f"timesfm.TimesFM_2p5_200M_torch not found (attrs={[n for n in dir(timesfm) if 'TimesFM' in n or 'timesfm' in n.lower()][:12]})")
    except Exception as e:
        errors.append(f"2p5_load: {type(e).__name__}: {e}")
        model = None

    # Fallback: older TimesFm API
    if model is None:
        try:
            hparams = timesfm.TimesFmHparams(
                backend="cpu",
                per_core_batch_size=1,
                horizon_len=HORIZON,
                context_len=CONTEXT,
            )
            ckpt = timesfm.TimesFmCheckpoint(huggingface_repo_id=MODEL_ID)
            model = timesfm.TimesFm(hparams=hparams, checkpoint=ckpt)
        except Exception as e:
            errors.append(f"legacy_load: {type(e).__name__}: {e}")

    if model is None:
        _last_error = " | ".join(errors)[-1200:]
        raise RuntimeError("Could not load TimesFM 2.5: " + _last_error)

    meta = {
        "model_name": MODEL_NAME,
        "checkpoint": MODEL_ID,
        "package": getattr(timesfm, "__version__", "unknown"),
    }
    _loaded = (model, meta)
    _last_error = None
    return _loaded


def forecast_timesfm(closes: list[float], horizon: int = HORIZON, context: int = CONTEXT) -> tuple[dict, dict]:
    model, meta = load_model()
    series = np.asarray(closes[-context:], dtype=np.float32)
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
            errors.append(f"{type(e).__name__}: {e}")
    if raw is None:
        raise RuntimeError("TimesFM forecast call failed: " + " | ".join(errors[:4])[:1200])
    bands = _normalize_output(raw, last_close=float(closes[-1]), horizon=horizon)
    return bands, meta


def smoke_test(strict: bool = True) -> int:
    # Small deterministic shape test without downloading weights when unavailable.
    fake = list(np.linspace(100, 120, 128) + np.random.default_rng(0).normal(0, 0.5, 128))
    from .baselines import baseline_b2_vol_cone
    b = baseline_b2_vol_cone(fake, horizon=HORIZON)
    assert len(b["median"]) == HORIZON
    assert all(b["q10"][i] <= b["median"][i] <= b["q90"][i] for i in range(HORIZON))
    print("smoke: baseline shape OK")
    try:
        bands, meta = forecast_timesfm(fake, horizon=HORIZON)
        assert len(bands["median"]) == HORIZON
        for i in (0, HORIZON // 2, HORIZON - 1):
            assert float(bands["q10"][i]) <= float(bands["median"][i]) <= float(bands["q90"][i])
        print("smoke: timesfm OK", meta)
        return 0
    except Exception as e:
        print("smoke: timesfm FAILED:", type(e).__name__, str(e)[:800])
        traceback.print_exc(limit=2)
        return 1 if strict else 0


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-strict", action="store_true", help="Do not fail process when timesfm unavailable")
    args = p.parse_args()
    if args.smoke:
        raise SystemExit(smoke_test(strict=not args.no_strict))
