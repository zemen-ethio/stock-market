# Livemereja Forecast (SOP-TFM-2026-02)

Nightly price-range forecast pipeline for `stock.livemereja.uk`.

- **Model (default candidate):** TimesFM 2.5 (200M, `torch`, Apache-2.0)
- **Baselines (always published):** B1 flat median, B2 volatility cone (champion fallback)
- **Compute:** GitHub Actions (public repo, scheduled Mon–Fri)
- **Storage/serving:** Cloudflare R2 (public read, zero egress)
- **Front end:** ECharts cone on the existing Stock Calculator result sheet

This repo follows `SOP-TFM-2026-02` (Grand SOP v2). Forecasts are **educational ranges**, not buy/sell signals.

## Quick start (local smoke)

```bash
python -m venv .venv
. .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pipeline.model --smoke
python -m pipeline.run --universe universe/sample.txt --dry-run
```

## Required GitHub secrets (for publish)

- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`
- `R2_ENDPOINT` (S3-compatible endpoint, e.g. `https://<accountid>.r2.cloudflarestorage.com`)
- `R2_BUCKET`
- `FRED_API_KEY` (optional; used only for metadata/context)

## Front-end wiring (existing Stock Calculator)

public/index.html contains a forecast panel + loader (ECharts). It is **hidden until configured**.
After R2 is public, set:

`html
window.FORECAST_BASE = "https://<your-public-r2-domain>"; // no trailing slash
`

Also configure R2/CORS to allow https://stock.livemereja.uk (and https://livemereja.uk) to GET latest/*.json and meta/*.json.

## Outputs (R2)

- `latest/{SYMBOL}.json` – latest forecast (schema v1)
- `archive/{YYYY-MM-DD}/{SYMBOL}.json` – dated archive
- `meta/status.json` – run status (also written on failure)
- `meta/track_record.json` – matured-forecast scoring summary

## Safety / licensing

- TimesFM **3.0** is NOT used for deployment. Any 3.0 research stays under `research/` only (see licence guard in CI).
- Never commit secrets. Pin dependencies (`requirements.lock`).
- The front end must label outputs as educational ranges, not targets/signals.
