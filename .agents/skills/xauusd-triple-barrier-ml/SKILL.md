---
name: xauusd-triple-barrier-ml
description: >-
  Use this skill when engineering features, creating Triple-Barrier SL/TP labels,
  or training/evaluating ML models for Gold (XAU/USD) candle prediction.
---

# XAU/USD Triple-Barrier ML Workflow

Follow this workflow when building or updating feature engineering, target labeling, and model training for `XAU/USD`.

## 1. Safe Data & Volume Handling
- Spot Gold (`XAUUSD=X` or some MT5 CSVs) may have `0` or `NaN` in `volume`.
- Guard volume features: if `volume` has zero rolling mean or all zeros, fall back to `1.0` (neutral) for `vol_ratio` instead of producing `NaN`s that cause `dropna()` to empty the DataFrame.

## 2. XAU/USD Feature Engineering (Zero Lookahead)
All features must be computed using only current (`t`) and past (`t - k`) bars:
- **Trend & Momentum**: `ema_fast`, `ema_slow`, normalized `ema_diff = (ema_fast - ema_slow) / close`, `rsi`.
- **Volatility**: `atr` (14-period Average True Range) and volatility ratio (`atr / atr.rolling(50).mean()`).
- **Candle Structure (Wicks & Body)**:
  - `body_pct = (close - open) / close`
  - `upper_wick_pct = (high - max(open, close)) / close`
  - `lower_wick_pct = (min(open, close) - low) / close`
- **Session Context** (when `timestamp` is available): Hour-of-day cyclical encoding (`sin`/`cos`) or session flags (Asian, London, New York overlap) since Gold liquidity and fakeouts vary by session.

## 3. Triple-Barrier Labeling (SL / TP / Timeout)
Instead of fixed percentage returns, label each candle `t` by simulating an ATR-based trade over the next `lookahead_bars`:
- `sl_dist = atr[t] * atr_sl_multiplier`
- `tp_dist = sl_dist * min_risk_reward`
- **Long (`1` / BUY)**: Upper barrier (`close[t] + tp_dist`) is hit before lower barrier (`close[t] - sl_dist`).
- **Short (`-1` / SELL)**: Lower barrier (`close[t] - tp_dist`) is hit before upper barrier (`close[t] + sl_dist`).
- **Neutral (`0` / HOLD)**: Neither barrier is hit within `lookahead_bars` (or both are hit in the same bar without intrabar resolution, treated conservatively as `0` or loss).

## 4. Leakage-Free Training & Validation
- Split chronologically (e.g., 70% train / 15% val / 15% test, or rolling walk-forward).
- **Purge** `lookahead_bars` rows between train and test splits so label windows do not overlap across the boundary.
- Use `class_weight="balanced"` (or sample weights) when `0` (HOLD) dominates.
- Save trained artifacts to `models/saved/` alongside the feature list and config metadata.
