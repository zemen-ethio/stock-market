# livemereja-forecast

Nightly forecast pipeline for stock.livemereja.uk (SOP-TFM-2026-02).

- Model: TimesFM 2.5 (200M, Apache-2.0), CPU only. Never use 3.0 weights here.
- Compute: GitHub Actions (public repo). Serving: static JSON on Cloudflare R2.
- Status: **Phase 0** (smoke test, throughput benchmark, R2 publish test).

## Phase 0 run
Actions tab -> "phase0-smoke-benchmark" -> Run workflow.
Read the job summary for sec/series, then adjust the plan (see SOP section 13).

## Required secrets
R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_ENDPOINT, R2_BUCKET, FRED_API_KEY

Never commit secrets. Anything in this repo is public.

## Rule
`research/` is for private experiments and is never deployed. No reference to the
non-commercial 3.x weights may appear outside it (CI guard enforces this).
