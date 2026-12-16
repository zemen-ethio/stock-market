# Third-Party Notices

| Component | License | Notes |
|---|---|---|
| TimesFM 2.5 (model code/weights) | Apache-2.0 | https://github.com/google-research/timesfm |
| PyTorch | BSD-style | CPU wheel used in CI |
| pandas / NumPy | BSD-3-Clause | data wrangling |
| boto3 | Apache-2.0 | S3-compatible publish to R2 |
| requests | Apache-2.0 | data fetch |

Do not add TimesFM 3.0 to deployment dependencies (gated/preview terms). Keep 3.0 experiments in `research/` only.
