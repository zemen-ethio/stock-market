"""TimesFM 2.5 wrapper, guard-rails and smoke test.

Run:  python -m pipeline.model --smoke
"""
import argparse
import sys
import numpy as np

H = 63          # forecast steps (trading days)
CTX = 512       # context length used
# q array last axis: [mean, q10, q20, q30, q40, q50, q60, q70, q80, q90]
Q50 = 5


def build_model():
    import torch
    import timesfm

    if not hasattr(timesfm, "TimesFM_2p5_200M_torch"):
        names = [n for n in dir(timesfm) if not n.startswith("_")]
        print("ERROR: timesfm.TimesFM_2p5_200M_torch not found in installed package.")
        print("Available names:", names)
        print("Try the 'git' install_source in the workflow, or pin another version.")
        sys.exit(2)

    torch.set_float32_matmul_precision("high")
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(
        timesfm.ForecastConfig(
            max_context=1024,
            max_horizon=256,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
        )
    )
    return model


def forecast_batch(model, series: dict, chunk: int = 64) -> dict:
    """series: {symbol: 1D array of closes}. Returns {symbol: {'point': (H,), 'q': (H,10)}}."""
    out, keys = {}, list(series)
    for i in range(0, len(keys), chunk):
        ks = keys[i:i + chunk]
        inputs = [np.asarray(series[k][-CTX:], dtype=np.float32) for k in ks]
        point, q = model.forecast(horizon=H, inputs=inputs)
        point, q = np.asarray(point), np.asarray(q)
        for j, k in enumerate(ks):
            out[k] = {"point": point[j], "q": q[j]}
    return out


def passes_guards(last_close: float, q: np.ndarray) -> bool:
    """Reject non-finite, non-positive, non-monotonic or implausible forecasts."""
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 10:
        return False
    if not np.isfinite(q).all() or (q <= 0).any():
        return False
    if (np.diff(q[:, 1:], axis=1) < -1e-9).any():
        return False
    med = q[-1, Q50]
    return 0.5 * last_close <= med <= 2.0 * last_close


def synthetic_walks(n: int, length: int = CTX, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    walks = {}
    for i in range(n):
        r = rng.normal(0.0003, 0.015, length)
        walks[f"SYN{i:03d}"] = (100.0 * np.exp(np.cumsum(r))).astype(np.float32)
    return walks


def smoke() -> int:
    series = synthetic_walks(3)
    model = build_model()
    res = forecast_batch(model, series)
    ok = True
    for k, v in res.items():
        shape_ok = v["point"].shape == (H,) and v["q"].shape == (H, 10)
        guard_ok = passes_guards(float(series[k][-1]), v["q"])
        print(f"{k}: point{v['point'].shape} q{v['q'].shape} shape_ok={shape_ok} guards_ok={guard_ok}")
        ok = ok and shape_ok and guard_ok
    print("SMOKE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        sys.exit(smoke())
    ap.print_help()
