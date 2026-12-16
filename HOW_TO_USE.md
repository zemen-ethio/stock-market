# Phase 1 (SOP-TFM-2026-02) — MVP nightly forecast

Goal: nightly Mon-Fri forecast JSON published to R2 and consumed by the Stock Calculator.

## What this contains
- `.github/workflows/nightly.yml` (cron 23:30 UTC Mon-Fri + manual dispatch, 3.0 guard, smoke, publish)
- `pipeline/data.py` (Stooq primary, Nasdaq fallback)
- `pipeline/baselines.py` (B1/B2; B2 used as safe default)
- `pipeline/model.py` (TimesFM 2.5 challenger, normalization/guardrails/fallback-safe)
- `pipeline/publish.py` (R2 S3-compatible publish; supports local dry-run)
- `pipeline/score.py` + `pipeline/run.py` (build/validate/write latest+archive+status+track record)
- `eval/backtest.py` + `eval/GATE.md` (gate/backtest scaffold; default stays B2 until gate passes)
- `schema/forecast.v1.json`, `universe/*.txt`, licenses/notices

## Outputs (R2)
- `latest/{SYMBOL}.json`
- `archive/{YYYY-MM-DD}/{SYMBOL}.json`
- `meta/status.json`
- `meta/track_record.json`

## How to use
1. Push the *contents* of this folder as the repo root (public repo, e.g. `zemen-ethio/stock-market`).
2. GitHub Actions secrets: `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_ENDPOINT`, `R2_BUCKET` (optional `FRED_API_KEY`).
3. Run **nightly-forecast** manually with `dry_run=true` (smoke), then real run.
4. Confirm `https://<R2-public-domain>/meta/status.json` and `/latest/AAPL.json`.
5. In Stock Calculator `public/index.html` set `window.FORECAST_BASE` to your R2 public base URL (already set to `https://stockmkt.livemereja.uk` in the deployed site).

## Safety
- Default published cone is `vol_cone` (B2) until backtest gate passes; TimesFM is recorded as challenger/pending.
- TimesFM 3.0 is forbidden outside `research/` (CI guard).
- Output is an educational range, not a buy/sell signal.
