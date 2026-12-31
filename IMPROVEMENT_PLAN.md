# Improvement Plan: More Accurate Signals and Faster Performance

Reviewed: `src/` (about 7k lines), `configs/config.yaml`, `scripts/`, `tests/`. All 20 existing tests pass.

## 1. Current state

| Area | What exists | Assessment |
|---|---|---|
| Data | 22y MT5 5m dataset → H1 features, yfinance for live | Good history. Live data (yfinance `GC=F` futures) differs from the spot XAUUSD the model trained on. |
| Labels | Triple-Barrier, lookahead 48 bars | Good. |
| Model | `directional_blend` (LogReg + shallow LightGBM), balanced class weights | Heavily regularized, so it is safe. It may be under-fitting, because the features are mostly generic. |
| Split | 70/15/15 chronological with a lookahead purge | Good. There is no embargo on the val→test boundary, and only one split. |
| Entry | H1 signal + M5 BOS/Sweep/Pullback trigger + H4 trend filter | Good idea, but the M5 rules are not trained or backtested as part of the model. |
| Risk | ATR SL/TP, spread/slippage/commission/swap, daily-loss and consecutive-loss guards | Good. |
| API | A single `src/api/app.py` of **4,365 lines**, with about 3,000 lines of HTML/JS embedded in Python | Hard to maintain and slow to iterate on. |

## 2. Key problems

### Accuracy
1. **Train/live data mismatch.** The model is trained on MT5 spot XAUUSD. Live inference uses yfinance `GC=F` futures (`config.market.symbol`). Futures differ from spot in price level, roll gaps and session hours. Feature distributions drift, so accuracy drops live. Use MT5 bridge candles as the primary source and make yfinance a fallback only.
2. **`config.yaml` is inconsistent.** It says `period: 60d`, `timeframe: 1h` and `lookahead_bars: 48`. The training dataset is 5m, and the `lookahead_bars` comment says "48 x 1h". Confirm that the lookahead is applied after resampling to H1.
3. **Possible threshold selection on the test set.** `confidence_threshold: 0.58` is hand-picked, and `train.py` prints the val and test sweeps side by side. Choose the threshold on validation only. Report test only once.
4. **Single split gives weak evidence.** Use walk-forward validation (`scripts/walk_forward.py` already exists) as the main metric. Require positive profit factor in at least 70% of folds before changing live settings.
5. **Small feature inaccuracies.**
   - `indicators.py:70` uses `.bfill()` on HTF `atr_pct`. This lets later values fill early NaNs, which is a small leak. Replace it with `fillna(0)` or drop the warm-up rows.
   - RSI and ATR use simple rolling means. Wilder smoothing (`ewm(alpha=1/n)`) matches MT5/TradingView values.
6. **No probability calibration.** The 0.58 threshold assumes calibrated probabilities. Add `CalibratedClassifierCV` (isotonic or Platt) fitted on validation data, then check a reliability curve.
7. **Missing high-value gold features.** Add:
   - DXY, US10Y yield and real-yield proxies, and silver (XAG) ratio (needs multi-asset data).
   - Economic-calendar blackout (NFP, CPI, FOMC). The `max_atr_ratio` guard only reacts after the spike.
   - Asian-session range, previous-day high/low, round-number (\$50/\$100) distance, and a volatility regime (ATR percentile).
   - Feature selection (permutation importance) to drop noisy features.
8. **Signal quality gating.** Add a meta-label (second-stage) model that predicts "will this signal hit TP". It is trained only on bars where the primary model fires. This usually raises precision more than tuning the primary model.
9. **Regime awareness.** Trending and ranging markets behave differently. Add an ADX / ATR-percentile regime feature, or train separate thresholds per regime.
10. **Retraining cadence.** The model is a static `.joblib` file. Retrain monthly (rolling or expanding window) and keep an automatic champion/challenger comparison.

### Speed
1. **`/api/predict` recomputes everything per request.** It rebuilds indicators on the full history, including H4 and M5 features. Cache the feature frame and compute only the last N bars incrementally. Skip recompute when no new closed bar has arrived. Return the cached plan until the next H1 or M5 close.
2. **Network calls block the request.** The yfinance, spot-quote and MT5 file reads are synchronous inside `def` endpoints. Move the data refresh into a background task (APScheduler or `asyncio` loop) and make `/api/predict` read the cache.
3. **`add_indicators` and the backtest are Python-loop heavy.** `engine.py` loops bar by bar. Use `numba` `@njit` for the SL/TP scan. This typically gives a 20–100× speed-up and makes walk-forward and threshold sweeps practical.
4. **22y × 5m CSV (92 MB) is re-parsed on every training run.** Convert it to Parquet and keep a pre-computed H1 feature cache (`data/processed/features_h1.parquet`).
5. **Model inference.** Convert LightGBM to a lighter predict path (`num_threads=1`, no pandas overhead). Predict only the last row for live inference, not the whole chart history.
6. **Dashboard weight.** About 3,000 lines of HTML/JS are served from Python and the Next.js `frontend/` also exists. Keep only the Next.js app. Use WebSocket or SSE for live updates instead of polling.

### Engineering and safety
- `app.py` is a 4,365-line monolith. Split it into `api/routes/`, `api/services/` (data, model, mt5) and `api/static/`.
- Tests cover only the basics (one file, 20 tests). Add tests for: the live and training feature parity, no-lookahead checks, the backtest tie-break, and risk-guard edge cases.
- 10 files have uncommitted changes. Commit working states before starting.
- Add a log of live signal vs. realized outcome (`data/journal/`) and feed it into a monthly performance review.

## 3. Roadmap

### Phase 1: Baseline and quick wins (1–2 days)
- [ ] Commit the current state. Run `.venv/bin/python -m pytest -q` as the baseline.
- [ ] Record baseline metrics (walk-forward PF, win rate, max drawdown, trades/year) in `docs/baseline.md`.
- [ ] Fix `config.yaml` comments and confirm the lookahead is in H1 bars.
- [ ] Remove the `.bfill()` leak. Switch RSI and ATR to Wilder smoothing. Retrain and compare.
- [ ] Select the threshold on validation only.
- [ ] Cache the `/api/predict` result per closed bar.

### Phase 2: Speed (2–3 days)
- [ ] Parquet dataset and cached feature store.
- [ ] Numba backtest engine (check that results match the old engine to the cent).
- [ ] Incremental last-row inference.
- [ ] Background data refresh. `/api/predict` target: **under 100 ms** from cache.

### Phase 3: Accuracy (1–2 weeks)
- [ ] Make MT5 candles the primary live source. Warn when `GC=F` is used.
- [ ] Add probability calibration and a reliability report.
- [ ] Add new features (previous-day levels, Asian range, round numbers, regime, ADX). Evaluate each with walk-forward.
- [ ] Add DXY/yield data and the news blackout filter.
- [ ] Add the meta-labeling model.
- [ ] Run Optuna hyper-parameter search with walk-forward folds as the objective (profit factor with costs, not accuracy).

### Phase 4: Productionize (1 week)
- [ ] Split `app.py` into modules. Drop the embedded HTML dashboard.
- [ ] Monthly auto-retrain with champion/challenger promotion.
- [ ] Journal live outcomes and show live vs. backtest drift on the dashboard.
- [ ] Paper trade for at least 4 weeks before real money (`require_mt5_live: true`).

## 4. Success metrics

| Metric | Target |
|---|---|
| Walk-forward folds with PF > 1.2 | ≥ 70% |
| Out-of-sample PF (with costs) | ≥ 1.5 |
| Max drawdown | ≤ 10% |
| Calibration error (ECE) | < 0.05 |
| `/api/predict` latency (cached) | < 100 ms |
| Full walk-forward run | < 5 min |
| Live vs. backtest win-rate gap | within ±5 points over 100 trades |

> [!IMPORTANT]
> No change should go live unless it improves walk-forward results **with costs included**. Higher accuracy alone does not mean higher profit. Gold H1 signals have a modest edge, so cost modeling and filtering matter more than model complexity.

> [!NOTE]
> This review is from reading the code and config. I did not retrain or re-run backtests, so the problems above are not yet measured. Phase 1 should measure them.
