"""Walk-forward backtest (SOP 8.2 / 8.4). Run offline.

Examples:
  python -m eval.backtest --universe universe/sample.txt --limit 10
  python -m eval.backtest --universe universe/sample.txt --limit 10 --include-timesfm
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.baselines import baseline_b2_vol_cone
from pipeline.data import load_closes


def mae(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.mean(np.abs(a - b)))


def rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def smape(actual, pred):
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    den = (np.abs(a) + np.abs(p)) / 2.0
    den = np.where(den == 0, 1.0, den)
    return float(np.mean(np.abs(a - p) / den))


def coverage(actual, lo, hi):
    a, lo, hi = np.asarray(actual, float), np.asarray(lo, float), np.asarray(hi, float)
    return float(np.mean((a >= lo) & (a <= hi)))


def interval_width(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return float(np.mean(hi - lo))


def quantile_loss(actual, pred_q, q):
    a, p = np.asarray(actual, float), np.asarray(pred_q, float)
    e = a - p
    return float(np.mean(np.maximum(q * e, (q - 1) * e)))


def wis80(actual, q10, median, q90):
    # Simple WIS approximation using median + 80% interval (SOP mentions WIS).
    # WIS = (|y-m| + 0.5*IS80) / 1.5  (common 2-interval simplification with median)
    a = np.asarray(actual, float)
    q10, m, q90 = np.asarray(q10, float), np.asarray(median, float), np.asarray(q90, float)
    alpha = 0.2
    is80 = (q90 - q10) + (2 / alpha) * np.maximum(q10 - a, 0) + (2 / alpha) * np.maximum(a - q90, 0)
    return float(np.mean((0.5 * np.abs(a - m) + 0.5 * (alpha / 2) * is80) / 1.5))


def _band_metrics(actual, band, prefix):
    out = {}
    for hname, n in [("21", 21), ("63", 63)]:
        a = actual[:n]
        med = band["median"][:n]
        q10 = band["q10"][:n]
        q90 = band["q90"][:n]
        out[f"{prefix}mae_{hname}"] = mae(a, med)
        out[f"{prefix}rmse_{hname}"] = rmse(a, med)
        out[f"{prefix}smape_{hname}"] = smape(a, med)
        out[f"{prefix}cov80_{hname}"] = coverage(a, q10, q90)
        out[f"{prefix}width80_{hname}"] = interval_width(q10, q90)
        out[f"{prefix}wis80_{hname}"] = wis80(a, q10, med, q90)
        out[f"{prefix}pinball50_{hname}"] = quantile_loss(a, med, 0.5)
    return out


def walk_forward(closes: list[float], horizon: int = 63, context: int = 512, step: int = 21, include_timesfm: bool = False):
    rows = []
    timesfm_ok = False
    timesfm_err = None
    tf = None
    if include_timesfm:
        try:
            from pipeline.model import forecast_timesfm as tf
            # quick probe
            tf(closes[: max(context + 5, 256)], horizon=min(7, horizon), context=min(context, len(closes) - horizon - 1))
            timesfm_ok = True
        except Exception as e:
            timesfm_err = f"{type(e).__name__}: {e}"[:400]
            timesfm_ok = False
            tf = None

    for end in range(context, len(closes) - horizon, step):
        ctx = closes[:end]
        actual = closes[end:end + horizon]
        row = {"end": end, "context": len(ctx)}
        b2 = baseline_b2_vol_cone(ctx, horizon=horizon)
        row.update(_band_metrics(actual, b2, "b2_"))

        if include_timesfm and timesfm_ok and tf is not None:
            try:
                tf_band, _meta = tf(ctx, horizon=horizon, context=context)
                row.update(_band_metrics(actual, tf_band, "tf_"))
                row["tf_status"] = "ok"
            except Exception as e:
                row["tf_status"] = f"error:{type(e).__name__}"
        elif include_timesfm:
            row["tf_status"] = "unavailable"
        rows.append(row)
    return rows, {"timesfm_included": include_timesfm, "timesfm_ok": timesfm_ok, "timesfm_error": timesfm_err}


def _pct_improvement(baseline, challenger):
    # positive means challenger better when lower-is-better
    if baseline == 0:
        return None
    return float((baseline - challenger) / abs(baseline) * 100.0)


def evaluate_gate(summary: dict, gate_cfg: dict, n_symbols: int):
    reasons = []
    primary = int(gate_cfg.get("horizon_primary_days", 21))
    suf = "21" if primary == 21 else "63"
    b2_cov = summary.get(f"b2_cov80_{suf}")
    tf_cov = summary.get(f"tf_cov80_{suf}")
    b2_wis = summary.get(f"b2_wis80_{suf}")
    tf_wis = summary.get(f"tf_wis80_{suf}")
    b2_mae = summary.get(f"b2_mae_{suf}")
    tf_mae = summary.get(f"tf_mae_{suf}")

    min_tickers = int(gate_cfg.get("universe_min_tickers", 100))
    if n_symbols < min_tickers:
        reasons.append(f"insufficient_universe: {n_symbols} < {min_tickers}")

    if tf_cov is None or tf_wis is None or tf_mae is None:
        reasons.append("timesfm_not_evaluated")
        return {"pass": False, "default": "vol_cone_b2", "reasons": reasons, "primary_horizon_days": primary}

    cov_abs_err = abs(tf_cov - 0.80)
    cov_max = float(gate_cfg["gate"]["coverage80_abs_error_max"])
    wis_imp = _pct_improvement(b2_wis, tf_wis)
    mae_imp = _pct_improvement(b2_mae, tf_mae)
    wis_min = float(gate_cfg["gate"]["wis_improvement_min_pct"])
    mae_min = float(gate_cfg["gate"]["mae_improvement_min_pct"])
    floor = float(gate_cfg["gate"]["coverage80_hard_floor"])
    ceil = float(gate_cfg["gate"]["coverage80_hard_ceiling"])

    if cov_abs_err > cov_max:
        reasons.append(f"coverage80_abs_error {cov_abs_err:.4f} > {cov_max}")
    if wis_imp is None or wis_imp < wis_min:
        reasons.append(f"wis_improvement {wis_imp} < {wis_min}%")
    if mae_imp is None or mae_imp < mae_min:
        reasons.append(f"mae_improvement {mae_imp} < {mae_min}%")
    if tf_cov < floor or tf_cov > ceil:
        reasons.append(f"coverage80_hard_bounds [{floor},{ceil}] violated by {tf_cov:.4f}")

    passed = len(reasons) == 0
    return {
        "pass": passed,
        "default": "timesfm" if passed else "vol_cone_b2",
        "reasons": reasons,
        "primary_horizon_days": primary,
        "metrics": {
            "coverage80_abs_error": cov_abs_err,
            "wis_improvement_pct": wis_imp,
            "mae_improvement_pct": mae_imp,
            "tf_coverage80": tf_cov,
            "b2_coverage80": b2_cov,
        },
    }


def load_gate_cfg():
    # minimal YAML-like parse for known structure; avoid PyYAML dependency
    # We'll read key numbers directly from eval/GATE.md by simple scanning.
    text = Path("eval/GATE.md").read_text(encoding="utf-8")
    def grab(key, cast=float):
        import re
        m = re.search(rf"^\s*{re.escape(key)}\s*:\s*([0-9.]+)\s*$", text, re.MULTILINE)
        return cast(m.group(1)) if m else None
    return {
        "horizon_primary_days": int(grab("horizon_primary_days", int) or 21),
        "universe_min_tickers": int(grab("universe_min_tickers", int) or 100),
        "gate": {
            "coverage80_abs_error_max": grab("coverage80_abs_error_max", float) or 0.05,
            "wis_improvement_min_pct": grab("wis_improvement_min_pct", float) or 5,
            "mae_improvement_min_pct": grab("mae_improvement_min_pct", float) or 2,
            "coverage80_hard_floor": grab("coverage80_hard_floor", float) or 0.70,
            "coverage80_hard_ceiling": grab("coverage80_hard_ceiling", float) or 0.90,
        }
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe/sample.txt")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--step", type=int, default=21)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--include-timesfm", action="store_true")
    args = ap.parse_args()

    syms = [s.strip().upper() for s in Path(args.universe).read_text().splitlines() if s.strip() and not s.startswith('#')][:args.limit]
    all_rows = []
    meta = {}
    for sym in syms:
        try:
            s = load_closes(sym, limit=900)
            rows, meta = walk_forward(s.closes, context=min(args.context, max(128, len(s.closes)//2)), step=args.step, include_timesfm=args.include_timesfm)
            for r in rows:
                r["symbol"] = sym
                all_rows.append(r)
            print(f"ok {sym} closes={len(s.closes)} rows={len(rows)}")
        except Exception as e:
            print(f"fail {sym}: {e}")

    out = {
        "schema": "1.0",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "universe": args.universe,
        "symbols_requested": syms,
        "rows": len(all_rows),
        "timesfm": meta,
        "summary": {},
        "per_symbol": {},
        "gate_decision": None,
    }

    if not all_rows:
        print("no rows")
        Path("eval/report").mkdir(parents=True, exist_ok=True)
        Path("eval/report/backtest-summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        return

    df = pd.DataFrame(all_rows)
    metric_cols = [c for c in df.columns if (c.startswith("b2_") or c.startswith("tf_")) and pd.api.types.is_numeric_dtype(df[c])]
    out["summary"] = {k: float(df[k].mean()) for k in metric_cols}
    for sym, g in df.groupby("symbol"):
        out["per_symbol"][sym] = {k: float(g[k].mean()) for k in metric_cols}
    out["gate_decision"] = evaluate_gate(out["summary"], load_gate_cfg(), n_symbols=df["symbol"].nunique())
    # Also write a standalone gate decision file for pipeline consumption.
    Path("eval/report/gate_decision.json").write_text(json.dumps(out["gate_decision"], indent=2), encoding="utf-8")

    Path("eval/report").mkdir(parents=True, exist_ok=True)
    Path("eval/report/backtest-summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    # Human-readable markdown
    lines = []
    lines.append(f"# Backtest Summary ({out['generated_at']})")
    lines.append("")
    lines.append(f"- Universe: `{args.universe}` ({df['symbol'].nunique()} symbols, {len(df)} windows)")
    lines.append(f"- TimesFM included: {meta.get('timesfm_included')} / ok: {meta.get('timesfm_ok')} / error: {meta.get('timesfm_error')}")
    lines.append("")
    lines.append("## Overall (mean)")
    for k,v in out["summary"].items():
        lines.append(f"- {k}: {v:.6f}")
    lines.append("")
    lines.append("## Gate decision")
    gd = out["gate_decision"]
    lines.append(f"- pass: **{gd['pass']}**")
    lines.append(f"- default: **{gd['default']}**")
    lines.append(f"- reasons: {gd.get('reasons')}")
    Path("eval/report/backtest-summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(df.groupby("symbol")[metric_cols].mean().round(4).to_string())
    print("\nOVERALL")
    print(df[metric_cols].mean().round(4).to_string())
    print("\nGATE")
    print(json.dumps(out["gate_decision"], indent=2))
    print("\nWrote eval/report/backtest-summary.json and .md")


if __name__ == "__main__":
    main()
