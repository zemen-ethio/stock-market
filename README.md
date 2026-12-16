
# Livemereja Forecast (SOP-TFM-2026-02)

Nightly price-range forecast pipeline for `stock.livemereja.uk`.

> This repo follows the **Grand SOP v2** (`SOP-TFM-2026-02`). Forecasts are
> **educational ranges**, not buy/sell signals. The model is TimesFM 2.5
> (200M parameters, Apache-2.0) with B2 volatility-cone fallback.

| Stack | Description |
|-------|-------------|
| **Model** | TimesFM 2.5 challenger (`google/timesfm-2.5-200m-pytorch`). Default published cone: B2 volatility cone (champion fallback). |
| **Compute** | GitHub Actions, scheduled Mon–Fri 23:30 UTC (`nightly.yml`). Manual dispatch also available. |
| **Storage / serving** | Cloudflare R2 bucket (`stock-market`), public read, zero egress. Outputs: `latest/{SYMBOL}.json`, `archive/{YYYY-MM-DD}/{SYMBOL}.json`, `meta/status.json`, `meta/track_record.json`. |
| **Front end** | ECharts cone + Graham overlay on the existing `stock.livemereja.uk` result sheet. Hidden until R2 config is set (`window.FORECAST_BASE`). |
| **Licensing** | TimesFM 3.0 is **not used** on any public path. CI licence guard blocks 3.x references outside `research/`. All shipped code is Apache-2.0 compatible. |

## Quick start (local smoke test)

```bash
python -m venv .venv
. .venv/bin/activate           # Windows: .venv\Scriptsctivate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pipeline.model --smoke
python -m pipeline.run --universe universe/sample.txt --dry-run
```

## Required GitHub secrets (for the nightly publish workflow)

Add these to the repo **Settings > Secrets > Actions** (values only you provide):

- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`
- `R2_ENDPOINT` (e.g. `https://<accountid>.r2.cloudflarestorage.com`)
- `R2_BUCKET`
- `FRED_API_KEY` (optional; used only for metadata / context)

## Outputs (R2)

- `latest/{SYMBOL}.json` – latest forecast (schema v1)
- `archive/{YYYY-MM-DD}/{SYMBOL}.json` – dated archive
- `meta/status.json` – run status (written even on failure)
- `meta/track_record.json` – matured-forecast scoring summary

## Safety & compliance

- **TimesFM 3.0 guard**: CI job (`nightly.yml`) builds the forbidden pattern at runtime and fails if any `timesfm-3.0` references exist outside `research/`. This prevents accidental deployment of non-commercial weights.
- **Never commit secrets**. Pin versions via `requirements.lock`.
- **Front-end labeling**: The result sheet labels outputs as educational ranges, not targets or advice. Disclaimer present on page.
- **R2 CORS**: Must allow `https://stock.livemereja.uk` and `https://livemereja.uk` to GET `latest/*.json` and `meta/*.json`.

## Repository layout (key dirs)

- `.github/workflows/` – nightly & backtest workflows
- `pipeline/` – data loaders, B2 baseline, TimesFM 2.5 wrapper, publish logic, scoring
- `eval/` – walk-forward backtest, gate decision (`GATE.md`), gate evaluation
- `universe/` – text files listing tickers (sample + production lists)
- `deliverables/phase0/` – Phase 0 smoke / benchmark package
- `deliverables/phase1/` – Phase 1 pipeline scaffold (what was pushed to the repo root)
- `public/` – not part of this repo; the Stock Calculator website is deployed to Cloudflare Pages separately (`stock-calculator` project).

## License

Apache-2.0 (see `LICENSE`).
