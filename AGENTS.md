# XAU/USD AI Trading Project Rules & Goal

## Project Goal
This project is focused **exclusively on Gold (`XAU/USD`)** candle prediction and trade plan generation.
Its objective is to:
1. Ingest historical `XAU/USD` OHLCV data (via `yfinance` such as `GC=F` / `XAUUSD=X`, or broker/MT5 CSVs in `data/raw/`).
2. Engineer leakage-free technical, volatility, candle-structure, and session features.
3. Train ML models to predict high-probability `BUY` / `SELL` / `HOLD` candle setups.
4. Output actionable trade plans with **Entry, Stop Loss (SL), Take Profit (TP), Risk-to-Reward (R:R), and Position Size**, plus human-readable reasons.
5. Validate every change with an SL/TP-aware backtest and automated test harness before live use.

## Quantitative & ML Guardrails
- **No Lookahead Bias**: Never use future candles (`shift(-k)`) inside feature columns. Future bars are strictly reserved for target labeling and backtest simulation.
- **Chronological Splits Only**: Never shuffle financial time-series data. Always split train/validation/test chronologically, and purge/embargo overlapping lookahead windows around split boundaries.
- **Spot `XAU/USD` Volume Safety**: Spot Gold feeds often report `0` or `NaN` volume. Never let `vol_ratio` or volume-based indicators produce all-`NaN` rows that wipe out the dataset on `dropna()`.
- **Realistic SL/TP Backtesting**: Evaluate models by simulating whether future candle `high`/`low` hits `SL` or `TP` first (including realistic Gold spread/commission costs), not just next-candle close.

## Engineering & Harness Conventions
- **Python Environment**: Always run Python commands using `.venv/bin/python` (or with `.venv` activated).
- **Verification Harness**: After modifying any file under `src/` or `configs/`, run `.venv/bin/python -m pytest -q` and ensure all tests pass before finishing.
- **Relevant Project Skills**:
  - `.agents/skills/xauusd-triple-barrier-ml/SKILL.md` for feature engineering, Triple-Barrier labeling, and model training.
  - `.agents/skills/xauusd-risk-and-backtest/SKILL.md` for ATR-based SL/TP sizing and path-dependent backtesting.
  - `.agents/skills/verify-trading-pipeline/SKILL.md` for running the test and verification harness.
