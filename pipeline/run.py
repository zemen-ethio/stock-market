"""Orchestration: load -> forecast -> write JSON -> publish (SOP 4/6/9/12)."""
from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .baselines import baseline_b2_vol_cone
from .data import load_closes
from .model import CONTEXT, HORIZON, MODEL_ID, MODEL_NAME, forecast_timesfm, get_last_error
from .publish import get_json, put_json
from .score import score_matured


def trading_days(start_date: str, n: int) -> list[str]:
    # Approximate business days (Mon-Fri). Good enough for labeling; actual market holidays are minor.
    d = datetime.strptime(start_date, "%Y-%m-%d")
    out = []
    cur = d
    while len(out) < n:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            out.append(cur.strftime("%Y-%m-%d"))
    return out


def build_forecast(symbol: str, closes: list[float], as_of: str, last_close: float, source: str) -> dict[str, Any]:
    flags = []
    ctx = closes[-CONTEXT:]
    if len(ctx) < 128:
        flags.append("short_history")
    if len(ctx) < 60:
        flags.append("very_short_history")

    # Baseline always available
    b2 = baseline_b2_vol_cone(closes, horizon=HORIZON)

    # Model (challenger) - may fail; then we publish baseline only
    model_bands = None
    model_meta = {"checkpoint_revision": MODEL_ID, "package": "unavailable"}
    published = "vol-cone-b2"
    gate = "fail"
    try:
        model_bands, meta = forecast_timesfm(closes, horizon=HORIZON, context=CONTEXT)
        model_meta = {
            "checkpoint_revision": meta.get("checkpoint", MODEL_ID),
            "package": str(meta.get("package", "unknown")),
        }
        # Gate is conservative by default until backtest marks pass (SOP 8.4/12).
        gate = "pending_backtest"
        published = "vol-cone-b2"  # keep B2 as default until gate passes
        flags.append("model_pending_gate")
    except Exception as e:
        flags.append("model_unavailable")
        msg = str(e).replace("\n", " ")[:280]
        flags.append(f"model_error:{type(e).__name__}:{msg}")
        model_bands = None

    bands = {"vol_cone": {"median": b2["median"], "q10": b2["q10"], "q90": b2["q90"]}}
    if model_bands:
        bands["timesfm"] = model_bands

    # If a backtest record declares pass, honor it (meta/gate_decision.json).
    # Default remains b2 unless gate explicitly passes.
    gate_decision = get_json("meta/gate_decision.json") or {}
    if model_bands and gate_decision.get("pass") is True and gate_decision.get("default") == "timesfm":
        published = "timesfm"
        gate = "pass"
        flags = [f for f in flags if f != "model_pending_gate"] + ["gate_pass"]
    elif model_bands:
        # keep challenger only
        published = "vol-cone-b2"
        gate = "pending_backtest" if gate != "fail" else gate
    fc = {
        "schema": "1.0",
        "symbol": symbol.upper(),
        "as_of": as_of,
        "last_close": round(float(last_close), 2),
        "currency": "USD",
        "model": {
            "published": published,
            "challenger": "timesfm-2.5-200m" if model_bands else "none",
            "checkpoint_revision": model_meta["checkpoint_revision"],
            "package": model_meta["package"],
        },
        "context_days": len(ctx),
        "dates": trading_days(as_of, HORIZON),
        "bands": bands,
        "quality": {
            "gate": gate,
            "default": published,
            "coverage80_21d": None,
            "coverage80_63d": None,
            "n_scored": 0,
            "evaluated_at": as_of,
        },
        "flags": flags,
        "source": source,
    }
    return fc


def validate_forecast(fc: dict) -> None:
    assert fc["schema"] == "1.0"
    assert len(fc["dates"]) == HORIZON
    for name, b in fc["bands"].items():
        for k in ("median", "q10", "q90"):
            assert k in b and len(b[k]) == HORIZON
            assert all(math.isfinite(float(v)) and float(v) > 0 for v in b[k])
        # monotonic at a few sample points
        for i in (0, HORIZON // 2, HORIZON - 1):
            assert float(b["q10"][i]) <= float(b["median"][i]) <= float(b["q90"][i])


def run(universe_path: str, dry_run: bool = False, limit: int | None = None) -> dict:
    symbols = [s.strip().upper() for s in Path(universe_path).read_text(encoding="utf-8").splitlines() if s.strip() and not s.strip().startswith("#")]
    if limit:
        symbols = symbols[:limit]
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    ok, fail = [], []
    results = []
    for sym in symbols:
        try:
            series = load_closes(sym, limit=CONTEXT + 64)
            fc = build_forecast(sym, series.closes, series.as_of, series.closes[-1], series.source)
            validate_forecast(fc)
            # atomic-ish: write archive then latest
            archive_key = f"archive/{series.as_of}/{sym}.json"
            latest_key = f"latest/{sym}.json"
            put_json(fc, archive_key, dry_run=dry_run)
            put_json(fc, latest_key, dry_run=dry_run)
            ok.append(sym)
            results.append({"symbol": sym, "status": "ok", "as_of": series.as_of})
            print(f"ok {sym} as_of={series.as_of} close={series.closes[-1]:.2f} flags={fc['flags']}")
        except Exception as e:
            fail.append({"symbol": sym, "error": str(e)[:300]})
            print(f"fail {sym}: {e}")

    # track record (structure; real scoring matures over time)
    def archive_loader(symbol, as_of):
        return get_json(f"archive/{as_of}/{symbol}.json")
    track = score_matured(archive_loader, symbols, today, horizon=HORIZON)
    put_json(track, "meta/track_record.json", dry_run=dry_run)

    status = {
        "schema": "1.0",
        "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of": today,
        "universe": universe_path,
        "ok": len(ok),
        "failed": len(fail),
        "symbols_ok": ok,
        "failures": fail,
        "model": MODEL_NAME,
        "dry_run": dry_run,
    }
    put_json(status, "meta/status.json", dry_run=dry_run)
    # also write locally for CI artifact/debug
    Path("out/meta").mkdir(parents=True, exist_ok=True)
    Path("out/meta/status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps({"ok": len(ok), "failed": len(fail)}, indent=2))
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe/sample.txt")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    dry = args.dry_run or os.environ.get("DRY_RUN", "").lower() == "true"
    run(args.universe, dry_run=dry, limit=args.limit)


if __name__ == "__main__":
    main()
