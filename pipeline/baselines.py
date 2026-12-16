"""Baseline forecasts. B1 naive, B2 volatility cone (zero-drift lognormal)."""
from statistics import NormalDist
import numpy as np

H = 63
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def naive(closes: np.ndarray, h: int = H) -> np.ndarray:
    """B1: median = last close for every step. Shape (h,)."""
    return np.full(h, float(closes[-1]))


def vol_cone(closes: np.ndarray, h: int = H) -> np.ndarray:
    """B2: quantiles q10..q90, shape (h, 9). Sigma from trailing 252 daily log returns."""
    closes = np.asarray(closes, dtype=np.float64)
    if len(closes) < 30:
        raise ValueError("need at least 30 closes")
    r = np.diff(np.log(closes[-253:]))
    sigma = r.std(ddof=1)
    z = np.array([NormalDist().inv_cdf(p) for p in LEVELS])
    steps = np.arange(1, h + 1)[:, None]
    return closes[-1] * np.exp(z[None, :] * sigma * np.sqrt(steps))
