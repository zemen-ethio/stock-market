# Publication gate (DRAFT - freeze before the first full backtest)

Default cone is TimesFM 2.5 only if ALL hold, at horizons 21 and 63 trading days:
- G1 Calibration: overall 80% interval coverage between 72% and 88%.
- G2 Quality: mean pinball loss lower than B2 (volatility cone), stable in at least 3 of 4 time blocks.
- G3 Robustness: no sector group with coverage below 65%.
- G4 Data sufficiency: at least 252 trading days of history per ticker, otherwise baseline cone.

Otherwise B2 is published and labelled "Volatility-based range".
Edit thresholds ONCE, commit, then do not change them after seeing results.
