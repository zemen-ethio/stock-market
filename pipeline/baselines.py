"""Baselines (champion fallback). B1 flat median, B2 volatility cone."""
from __future__ import annotations

import math
import numpy as np


def _log_returns(closes: list[float]) -> np.ndarray:
    a = np.asarray(closes, dtype=float)
    a = a[np.isfinite(a) & (a > 0)]
    if len(a) < 3:
        raise ValueError("need at least 3 positive closes")
    return np.diff(np.log(a))


def baseline_b1_flat(closes: list[float], horizon: int = 63) -> dict:
    last = float(closes[-1])
    med = [round(last, 2) for _ in range(horizon)]
    # flat band: zero width (honest baseline)
    return {
        "median": med,
        "q10": med.copy(),
        "q20": med.copy(),
        "q30": med.copy(),
        "q40": med.copy(),
        "q60": med.copy(),
        "q70": med.copy(),
        "q80": med.copy(),
        "q90": med.copy(),
    }


def baseline_b2_vol_cone(closes: list[float], horizon: int = 63, window: int = 60) -> dict:
    r = _log_returns(closes)
    w = r[-window:] if len(r) >= window else r
    sigma = float(np.std(w, ddof=1)) if len(w) > 1 else 0.0
    last = float(closes[-1])
    # normal quantiles
    z = {
        "q10": -1.2815515655446004,
        "q20": -0.8416212335729143,
        "q30": -0.5244005127080409,
        "q40": -0.2533471031357997,
        "q50": 0.0,
        "q60": 0.2533471031357997,
        "q70": 0.5244005127080409,
        "q80": 0.8416212335729143,
        "q90": 1.2815515655446004,
    }
    out = {k: [] for k in ["median", "q10", "q20", "q30", "q40", "q60", "q70", "q80", "q90"]}
    for h in range(1, horizon + 1):
        scale = sigma * math.sqrt(h)
        for name, zz in z.items():
            val = last * math.exp(zz * scale)
            key = "median" if name == "q50" else name
            out[key].append(round(val, 2))
    return out


def project_baseline(name: str, closes: list[float], horizon: int = 63) -> dict:
    if name in ("b1", "flat"):
        return baseline_b1_flat(closes, horizon)
    return baseline_b2_vol_cone(closes, horizon)
