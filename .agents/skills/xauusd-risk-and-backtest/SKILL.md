---
name: xauusd-risk-and-backtest
description: >-
  Use this skill when calculating XAU/USD Stop Loss (SL), Take Profit (TP),
  position sizing, or building/running path-dependent strategy backtests.
---

# XAU/USD Risk Management & Path-Dependent Backtesting

## 1. ATR-Based SL / TP Rules
- Compute `sl_distance = atr * atr_sl_multiplier` (default `1.5`).
- Compute `tp_distance = sl_distance * min_risk_reward` (default `2.0` for 1:2 R:R).
- **BUY**: `stop_loss = entry - sl_distance`, `take_profit = entry + tp_distance`.
- **SELL**: `stop_loss = entry + sl_distance`, `take_profit = entry - tp_distance`.
- **Position Size**: `risk_amount = account_balance * risk_per_trade_pct`, `position_size = risk_amount / sl_distance`.

## 2. Path-Dependent Backtest Simulation
Never evaluate a Gold strategy using only next-bar `close`:
- When a `BUY` or `SELL` signal triggers at bar `i`, enter at `close[i]` (adjusted for half-spread).
- Step forward through bars `i + 1 ... i + lookahead_bars`:
  - Check `low` and `high` against `stop_loss` and `take_profit`.
  - **Conservative Tie-Breaker**: If a single candle touches *both* `SL` and `TP`, assume `SL` was hit first.
  - Only allow one open position at a time (or track concurrent exposure explicitly) to avoid inflated trade counts.
- Report: `total_trades`, `win_rate_pct`, `profit_factor`, `max_drawdown_pct`, `expectancy_r`, and `final_balance`.
