"""Data loading: fetch adjusted daily closes for a symbol.

Primary: Stooq daily CSV (free, no key). Fallbacks: Yahoo chart, Nasdaq chart API.
SOP notes Nasdaq is not a formal public API; treat as convenience fallback.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (compatible; livemereja-forecast/1.0; +https://stock.livemereja.uk)"}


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
    r = requests.get(url, headers=UA, timeout=25)
    r.raise_for_status()
    text = r.text.strip()
    if text.lower().startswith("<!doctype") or text.lower().startswith("<html") or "No data" in text:
        raise ValueError(f"stooq: no data for {symbol}")
    df = pd.read_csv(io.StringIO(text))
    if df.empty or "Close" not in df.columns or "Date" not in df.columns:
        raise ValueError(f"stooq: no data for {symbol}")
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date")
    df = df.tail(limit)
    closes = [float(x) for x in df["Close"].tolist()]
    dates = [str(x)[:10] for x in df["Date"].tolist()]
    if len(closes) < 60:
        raise ValueError(f"stooq: insufficient history for {symbol} ({len(closes)} rows)")
    return PriceSeries(symbol=symbol.upper(), closes=closes, dates=dates, as_of=dates[-1], source="stooq")


def load_closes_yahoo(symbol: str, limit: int = 1024) -> PriceSeries:
    # range=max then trim; unofficial but stable enough as fallback
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{symbol.upper()}?interval=1d&range=5y"
    r = requests.get(url, headers={**UA, "Accept": "application/json"}, timeout=25)
    r.raise_for_status()
    j = r.json() or {}
    result = ((j.get("chart") or {}).get("result") or [None])[0]
    if not result:
        err = ((j.get("chart") or {}).get("error") or {}).get("description")
        raise ValueError(f"yahoo: no data for {symbol}: {err}")
    ts = result.get("timestamp") or []
    closes_raw = (((result.get("indicators") or {}).get("quote") or [{}])[0].get("close")) or []
    rows = []
    for t, c in zip(ts, closes_raw):
        if t is None or c is None:
            continue
        try:
            dt = datetime.utcfromtimestamp(int(t)).strftime("%Y-%m-%d")
            val = float(c)
        except Exception:
            continue
        if val > 0:
            rows.append((dt, val))
    rows.sort(key=lambda x: x[0])
    rows = rows[-limit:]
    if len(rows) < 60:
        raise ValueError(f"yahoo: insufficient history for {symbol} ({len(rows)} rows)")
    dates = [d for d, _ in rows]
    closes = [c for _, c in rows]
    return PriceSeries(symbol=symbol.upper(), closes=closes, dates=dates, as_of=dates[-1], source="yahoo")


def load_closes_nasdaq(symbol: str, limit: int = 1024) -> PriceSeries:
    # Best-effort fallback using Nasdaq chart endpoint. Not a formal public API (SOP notes this).
    url = f"https://api.nasdaq.com/api/quote/{symbol.upper()}/chart?assetclass=stocks&fromdate=2020-01-01&todate=2030-12-31"
    r = requests.get(url, headers={**UA, "Accept": "application/json"}, timeout=25)
    r.raise_for_status()
    j = r.json()
    rows = (((j or {}).get("data") or {}).get("chart")) or []
    if not rows:
        raise ValueError(f"nasdaq: no data for {symbol}")
    # rows may be newest-first; normalize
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
    for fn in (load_closes_stooq, load_closes_yahoo, load_closes_nasdaq):
        try:
            return fn(symbol, limit=limit)
        except Exception as e:
            errors.append(f"{fn.__name__}: {e}")
    raise RuntimeError(f"all providers failed for {symbol}: {' | '.join(errors)}")
