"""Score matured forecasts (SOP 8.5) into meta/track_record.json."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np


def _parse(d: str):
    return datetime.strptime(d, "%Y-%m-%d")


def score_matured(archive_loader, symbols: list[str], today: str, horizon: int = 63) -> dict[str, Any]:
    """archive_loader(symbol, as_of_date)->forecast json or None."""
    # Score forecasts whose horizon has matured (as_of + horizon <= today)
    today_dt = _parse(today)
    per_symbol = []
    cov80_hits = []
    abs_errs = []
    for sym in symbols:
        # look back ~90 days for matured forecasts
        for back in range(horizon + 5, horizon + 120):
            as_of = (today_dt - timedelta(days=back)).strftime("%Y-%m-%d")
            f = archive_loader(sym, as_of)
            if not f:
                continue
            dates = f.get("dates", [])
            bands = (f.get("bands") or {}).get((f.get("quality") or {}).get("default") or "vol_cone") or {}
            q10 = bands.get("q10")
            q90 = bands.get("q90")
            median = bands.get("median")
            if not (dates and q10 and q90 and median):
                continue
            # we can only score points whose date <= today; need actual closes - left for Phase 2 real impl
            # Here we record structure; actual scoring is wired in run.py when actuals are available.
            per_symbol.append({"symbol": sym, "as_of": as_of, "status": "pending_actuals"})
            break

    return {
        "schema": "1.0",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "horizon_days": horizon,
        "summary": {
            "n_scored": len(abs_errs),
            "coverage80": float(np.mean(cov80_hits)) if cov80_hits else None,
            "mae_median": float(np.mean(abs_errs)) if abs_errs else None,
        },
        "items": per_symbol[:500],
        "note": "Full walk-forward scoring is computed by eval/backtest.py; nightly scoring fills as archives mature."
    }
