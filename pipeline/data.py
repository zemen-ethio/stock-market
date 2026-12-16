"""Data loading: fetch adjusted daily closes for a symbol.

Primary: Stooq daily CSV (free, no key). Fallback: Nasdaq chart API (used by existing site).
This is intentionally simple for Phase 1; swap/extend per SOP Section 6.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import requests

UA = {"User-Agent": "livemereja-forecast/1.0 (+https://stock.livemereja.uk)"}


@dataclass
class PriceSeries:
    symbol: str
    closes: list[float]
    dates: list[str]          # YYYY-MM-DD ascending
    as_of: str                # last date
    source: str
    currency: str = "USD"


def _stooq_symbol(symbol: str) -> str:
    s = symbol.strip().lower()
    if not s.endswith(".us") and "." not in s:
        s = s + ".us"
    return s


def load_closes_stooq(symbol: str, limit: int = 1024) -> PriceSeries:
    url = f"https://stooq.com/q/d/l/?s={_stooq_symbol(symbol)}&i=d"
    r = requests.get(url, headers=UA, timeout=20)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    if df.empty or "Close" not in df.columns or "Date" not in df.columns:
        raise ValueError(f"stooq: no data for {symbol}")
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date")
    df = df.tail(limit)
    closes = [float(x) for x in df["Close"].tolist()]
    dates = [str(x)[:10] for x in df["Date"].tolist()]
    if len(closes) < 60:
        raise ValueError(f"stooq: insufficient history for {symbol} ({len(closes)} rows)")
    return PriceSeries(symbol=symbol.upper(), closes=closes, dates=dates, as_of=dates[-1], source="stooq")


def load_closes_nasdaq(symbol: str, limit: int = 1024) -> PriceSeries:
    # Best-effort fallback using Nasdaq chart endpoint. Not a formal public API (SOP notes this).
    url = f"https://api.nasdaq.com/api/quote/{symbol.upper()}/chart?assetclass=stocks&fromdate=2020-01-01&todate=2030-12-31"
    r = requests.get(url, headers={**UA, "Accept": "application/json"}, timeout=20)
    r.raise_for_status()
    j = r.json()
    rows = (((j or {}).get("data") or {}).get("chart")) or []
    if not rows:
        raise ValueError(f"nasdaq: no data for {symbol}")
    # rows are newest-first in some responses; normalize
    parsed = []
    for row in rows:
        d = row.get("z", {}).get("dateTime") or row.get("x")
        c = row.get("y")
        if d is None or c is None:
            continue
        try:
            # Nasdaq returns MM/DD/YYYY
            dt = datetime.strptime(str(d), "%m/%d/%Y")
            parsed.append((dt.strftime("%Y-%m-%d"), float(c)))
        except Exception:
            continue
    parsed.sort(key=lambda x: x[0])
    parsed = parsed[-limit:]
    if len(parsed) < 60:
        raise ValueError(f"nasdaq: insufficient history for {symbol} ({len(parsed)} rows)")
    dates = [d for d, _ in parsed]
    closes = [c for _, c in parsed]
    return PriceSeries(symbol=symbol.upper(), closes=closes, dates=dates, as_of=dates[-1], source="nasdaq")


def load_closes(symbol: str, limit: int = 1024) -> PriceSeries:
    errors = []
    for fn in (load_closes_stooq, load_closes_nasdaq):
        try:
            return fn(symbol, limit=limit)
        except Exception as e:
            errors.append(f"{fn.__name__}: {e}")
    raise RuntimeError(f"all providers failed for {symbol}: {' | '.join(errors)}")
