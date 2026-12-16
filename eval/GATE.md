# Evaluation gate (freeze before first full backtest run)
# SOP-TFM-2026-02 Section 8.4 — adjust once, then freeze.

horizon_primary_days: 21
horizon_secondary_days: 63
universe_min_tickers: 100

gate:
  # TimesFM may be published as default only if ALL pass vs B2 on the primary horizon
  coverage80_abs_error_max: 0.05      # |observed_coverage_80 - 0.80| <= 0.05
  wis_improvement_min_pct: 5           # >= 5% better than B2 (lower is better)
  mae_improvement_min_pct: 2           # >= 2% better than B2
  # Safety: do not publish if clearly miscalibrated
  coverage80_hard_floor: 0.70
  coverage80_hard_ceiling: 0.90

default_cone_rule:
  pass: timesfm
  fail: vol_cone_b2

notes:
  - "Record the decision date and report path when applied."
  - "Any change to this file after the first full run must be logged in git history with rationale."
