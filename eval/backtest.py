"""Walk-forward backtest skeleton (SOP 8.2 / Appendix D). Run offline.

Example:
  python -m eval.backtest --universe universe/sample.txt --folds 3
"""
from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np
import pandas as pd

from pipeline.data import load_closes
from pipeline.baselines import baseline_b2_vol_cone


def mae(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.mean(np.abs(a - b)))


def coverage(actual, lo, hi):
    a, lo, hi = np.asarray(a:=actual, float), np.asarray(lo, float), np.asarray(hi, float)
    return float(np.mean((a >= lo) & (a <= hi)))


def walk_forward(closes: list[float], horizon: int = 63, context: int = 512, step: int = 21):
    rows = []
    # need context + horizon
    for end in range(context, len(closes) - horizon, step):
        ctx = closes[:end]
        actual = closes[end:end + horizon]
        b2 = baseline_b2_vol_cone(ctx, horizon=horizon)
        rows.append({
            "end": end,
            "mae_21": mae(actual[:21], b2["median"][:21]),
            "mae_63": mae(actual, b2["median"]),
            "cov80_21": coverage(actual[:21], b2["q10"][:21], b2["q90"][:21]),
            "cov80_63": coverage(actual, b2["q10"], b2["q90"]),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe/sample.txt")
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()
    from pathlib import Path
    syms = [s.strip().upper() for s in Path(args.universe).read_text().splitlines() if s.strip() and not s.startswith('#')][:args.limit]
    all_rows = []
    for sym in syms:
        try:
            s = load_closes(sym, limit=900)
            for r in walk_forward(s.closes):
                r["symbol"] = sym
                all_rows.append(r)
            print("ok", sym, len(s.closes))
        except Exception as e:
            print("fail", sym, e)
    if not all_rows:
        print("no rows"); return
    df = pd.DataFrame(all_rows)
    print(df.groupby("symbol")[["mae_21","mae_63","cov80_21","cov80_63"]].mean().round(4).to_string())
    print("\nOVERALL")
    print(df[["mae_21","mae_63","cov80_21","cov80_63"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
