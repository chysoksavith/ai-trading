import os
from pathlib import Path
import time
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.data.fetch_data import (
    drop_incomplete_candle,
    fetch_crypto_ohlcv,
    fetch_gold_yfinance,
    fetch_spot_gold_quote,
    load_ohlcv_csv,
    resample_ohlcv,
)
from src.features.indicators import add_indicators, is_in_session
from src.models.train import predict_bundle_signals
from src.strategy.m5_entry import evaluate_m5_entry, find_m5_historical_triggers
from src.strategy.risk import build_trade_plan
from src.strategy.risk_guard import (
    check_gold_market_hours,
    evaluate_risk_guards,
    load_recent_journal_events,
    log_signal_event,
    record_trade_outcome,
    summarize_journal_risk,
    sync_mt5_closed_deals,
)
from src.strategy.signal import generate_signal
from src.utils.alerts import send_telegram_message, send_trade_alert
from src.utils.config import load_config

app = FastAPI(title="XAU/USD AI Candle Predictor", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_MT5_LIVE_QUOTE: dict[str, Any] | None = None
_MT5_BROKER_STATE: dict[str, Any] | None = None
_MODEL_CACHE: dict[tuple[str, float], dict[str, Any]] = {}
_CANDLES_CACHE: dict[tuple[str, str], tuple[float, pd.DataFrame, str, bool]] = {}
_SPOT_QUOTE_CACHE: tuple[float, dict[str, Any] | None] = (0.0, None)
_CANDLES_TTL_SEC = 45.0
_QUOTE_TTL_SEC = 3.0

SUPPORTED_MARKETS = {
    "GC=F": {"label": "XAU/USD (Gold)", "source": "yfinance"},
}


class Mt5CandleRow(BaseModel):
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    spread_usd: float | None = None


class Mt5ClosedDealRow(BaseModel):
    ticket: int
    close_time_utc: str
    profit_usd: float
    volume_lots: float | None = None
    side: str | None = None
    reason: str = "mt5_sync"


class Mt5PushPayload(BaseModel):
    symbol: str = "XAUUSD"
    timeframe: str = Field(..., pattern="^(5m|15m|1h|4h)$")
    bid: float | None = None
    ask: float | None = None
    digits: int | None = None
    point: float | None = None
    account_balance: float | None = None
    account_equity: float | None = None
    account_currency: str | None = None
    is_demo: bool | None = None
    contract_size: float | None = None
    min_lot: float | None = None
    lot_step: float | None = None
    max_lot: float | None = None
    closed_deals: list[Mt5ClosedDealRow] | None = None
    candles: list[Mt5CandleRow] = Field(..., min_length=1)


class TradeOutcomePayload(BaseModel):
    outcome_pct: float = Field(..., ge=-50.0, le=100.0)
    pnl_usd: float | None = None
    side: str | None = None
    exit_reason: str = "manual"
    event_key: str | None = None


def _is_fresh_mt5_file(path: Path, max_age_sec: int = 300) -> bool:
    return path.exists() and (time.time() - path.stat().st_mtime) <= max_age_sec


def _get_fresh_mt5_quote(max_age_sec: int = 300) -> dict[str, Any] | None:
    if _MT5_LIVE_QUOTE is None:
        return None
    updated = float(_MT5_LIVE_QUOTE.get("_updated_ts", 0.0))
    if updated > 0 and (time.time() - updated) > max_age_sec:
        return None
    return {k: v for k, v in _MT5_LIVE_QUOTE.items() if not k.startswith("_")}


def _get_fresh_mt5_broker(max_age_sec: int = 300) -> dict[str, Any] | None:
    if _MT5_BROKER_STATE is None:
        return None
    updated = float(_MT5_BROKER_STATE.get("_updated_ts", 0.0))
    if updated > 0 and (time.time() - updated) > max_age_sec:
        return None
    return {k: v for k, v in _MT5_BROKER_STATE.items() if not k.startswith("_")}


def _get_cached_spot_quote(timeout: int = 3) -> dict[str, Any] | None:
    global _SPOT_QUOTE_CACHE
    now = time.time()
    cached_ts, cached_quote = _SPOT_QUOTE_CACHE
    if cached_quote is not None and (now - cached_ts) < _QUOTE_TTL_SEC:
        return cached_quote
    quote = fetch_spot_gold_quote(timeout=timeout)
    if quote is not None:
        _SPOT_QUOTE_CACHE = (now, quote)
        return quote
    return cached_quote


def _load_model_bundle(models_dir: Path, model_name: str = "savittrading") -> dict[str, Any]:
    model_path = models_dir / f"{model_name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run: .venv/bin/python -m src.models.train"
        )
    mtime = model_path.stat().st_mtime
    cache_key = (str(model_path.resolve()), mtime)
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached
    bundle = joblib.load(model_path)
    _MODEL_CACHE.clear()
    _MODEL_CACHE[cache_key] = bundle
    return bundle


def _get_latest_candles(
    cfg: dict, symbol: str, refresh: bool = True
) -> tuple[pd.DataFrame, str, bool]:
    market_cfg = cfg["market"]
    raw_dir = Path(cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    timeframe = market_cfg["timeframe"]
    source = SUPPORTED_MARKETS.get(symbol, {}).get("source", market_cfg.get("source", "yfinance"))

    # Prefer direct MT5 broker feed when fresh (0.00 price difference vs MetaTrader 5)
    mt5_path = raw_dir / f"mt5_XAUUSD_{timeframe}.csv"
    if _is_fresh_mt5_file(mt5_path, max_age_sec=300):
        return load_ohlcv_csv(mt5_path, source_tz="UTC"), f"live (MT5 bridge {timeframe})", True

    if refresh:
        cache_key = (symbol, timeframe)
        cached_entry = _CANDLES_CACHE.get(cache_key)
        if cached_entry is not None and (time.time() - cached_entry[0]) < _CANDLES_TTL_SEC:
            return cached_entry[1].copy(), cached_entry[2], cached_entry[3]
        try:
            if source == "ccxt":
                csv_path = fetch_crypto_ohlcv(
                    symbol=symbol,
                    timeframe=timeframe,
                    limit=300,
                    exchange_id=market_cfg.get("exchange", "binance"),
                    output_dir=raw_dir,
                )
                df_live = drop_incomplete_candle(load_ohlcv_csv(csv_path), timeframe)
                _CANDLES_CACHE[cache_key] = (time.time(), df_live, "live (binance 24/7)", False)
                return df_live.copy(), "live (binance 24/7)", False
            yf_period = "60d" if timeframe == "1h" else ("30d" if timeframe == "15m" else "5d")
            csv_path = fetch_gold_yfinance(
                symbol=symbol,
                timeframe=timeframe,
                period=yf_period,
                output_dir=raw_dir,
            )
            df_live = drop_incomplete_candle(
                resample_ohlcv(load_ohlcv_csv(csv_path), timeframe), timeframe
            )
            _CANDLES_CACHE[cache_key] = (time.time(), df_live, "live (yfinance)", False)
            return df_live.copy(), "live (yfinance)", False
        except Exception:
            pass

    safe_symbol = symbol.replace("=", "_").replace("/", "_")
    tf_matching = sorted(raw_dir.glob(f"*{safe_symbol}*{timeframe}.csv"))
    matching = tf_matching or sorted(raw_dir.glob(f"*{safe_symbol}*.csv"))
    if matching:
        return resample_ohlcv(load_ohlcv_csv(matching[0]), timeframe), f"cached ({matching[0].name})", False

    configured = cfg.get("paths", {}).get("train_dataset")
    if configured and Path(configured).exists():
        p = Path(configured)
        return resample_ohlcv(load_ohlcv_csv(p), timeframe), f"cached ({p.name})", False

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV data found in {raw_dir}. Run scripts/download_dataset.py first."
        )
    return resample_ohlcv(load_ohlcv_csv(csv_files[0]), timeframe), f"cached ({csv_files[0].name})", False


def _get_latest_m5_candles(
    cfg: dict, symbol: str, refresh: bool = True
) -> tuple[pd.DataFrame | None, str, bool]:
    """Load latest closed 5m candles for top-down M5 entry confirmation."""
    raw_dir = Path(cfg["paths"]["raw_dir"])
    mt5_m5 = raw_dir / "mt5_XAUUSD_5m.csv"
    if _is_fresh_mt5_file(mt5_m5, max_age_sec=300):
        return load_ohlcv_csv(mt5_m5, source_tz="UTC"), "live (MT5 bridge 5m)", True
    if refresh:
        cache_key = (symbol, "5m")
        cached_entry = _CANDLES_CACHE.get(cache_key)
        if cached_entry is not None and (time.time() - cached_entry[0]) < _CANDLES_TTL_SEC:
            return cached_entry[1].copy(), cached_entry[2], cached_entry[3]
        try:
            csv_path = fetch_gold_yfinance(
                symbol=symbol,
                timeframe="5m",
                period="5d",
                output_dir=raw_dir,
            )
            df_m5 = drop_incomplete_candle(load_ohlcv_csv(csv_path), "5m")
            _CANDLES_CACHE[cache_key] = (time.time(), df_m5, "live (yfinance 5m)", False)
            return df_m5.copy(), "live (yfinance 5m)", False
        except Exception:
            pass

    safe_symbol = symbol.replace("=", "_").replace("/", "_")
    for cand in sorted(raw_dir.glob(f"*{safe_symbol}*5m.csv")):
        if cand.exists():
            try:
                return drop_incomplete_candle(load_ohlcv_csv(cand), "5m"), f"cached ({cand.name})", False
            except Exception:
                continue
    return None, "unavailable", False


@app.get("/api/predict")
def predict_latest(
    symbol: str = Query(default="GC=F"),
    balance: float = Query(default=1000.0, gt=0),
    risk_pct: float = Query(default=0.5, gt=0, le=10.0),
    threshold_pct: float = Query(default=58.0, ge=20.0, le=95.0),
    account_type: str = Query(default="auto", pattern="^(auto|standard|cent)$"),
    refresh: bool = Query(default=True),
) -> dict[str, Any]:
    """Fetch latest real-world candles, run ML model across chart history, and return live-safe SL/TP plan."""
    cfg = load_config()
    feat_cfg = cfg["features"]
    risk_cfg = dict(cfg["risk"])
    risk_cfg["account_balance"] = balance
    risk_cfg["risk_per_trade_pct"] = risk_pct / 100.0
    threshold = threshold_pct / 100.0

    mt5_broker = _get_fresh_mt5_broker()
    if mt5_broker:
        if mt5_broker.get("contract_size"):
            risk_cfg["contract_size_oz"] = float(mt5_broker["contract_size"])
        if mt5_broker.get("min_lot"):
            risk_cfg["min_lot"] = float(mt5_broker["min_lot"])
        if mt5_broker.get("lot_step"):
            risk_cfg["lot_step"] = float(mt5_broker["lot_step"])
        if mt5_broker.get("max_lot"):
            risk_cfg["max_lot"] = float(mt5_broker["max_lot"])

    if not isinstance(account_type, str):
        account_type = "auto"

    if account_type == "auto":
        if mt5_broker and mt5_broker.get("account_type"):
            risk_cfg["account_type"] = str(mt5_broker["account_type"])
        else:
            risk_cfg["account_type"] = str(risk_cfg.get("account_type", "standard"))
    else:
        risk_cfg["account_type"] = account_type

    try:
        model_name = cfg["paths"].get("model_name", "savittrading")
        bundle = _load_model_bundle(Path(cfg["paths"]["models_dir"]), model_name=model_name)
        raw_df, data_source, h1_from_mt5 = _get_latest_candles(cfg, symbol=symbol, refresh=refresh)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    df = add_indicators(
        raw_df,
        ema_fast=feat_cfg["ema_fast"],
        ema_slow=feat_cfg["ema_slow"],
        rsi_period=feat_cfg["rsi_period"],
        atr_period=feat_cfg["atr_period"],
    )

    feature_cols = bundle["feature_cols"]
    valid_df = df.dropna(subset=feature_cols).reset_index(drop=True)
    if valid_df.empty:
        raise HTTPException(status_code=500, detail="Not enough candles to compute indicators.")

    chart_df = valid_df.tail(180).reset_index(drop=True)
    session_cfg = bundle.get("session") or cfg.get("session")
    all_signals, p_buy_arr, p_sell_arr, p_hold_arr = predict_bundle_signals(
        bundle, chart_df, threshold=threshold, session_cfg=session_cfg
    )
    label_map = {1: "BUY", -1: "SELL", 0: "HOLD"}

    candles = []
    ema_fast_pts = []
    ema_slow_pts = []
    markers = []

    for idx, row in chart_df.iterrows():
        t = int(pd.to_datetime(row["timestamp"], utc=True).timestamp())
        candles.append(
            {
                "time": t,
                "open": round(float(row["open"]), 2),
                "high": round(float(row["high"]), 2),
                "low": round(float(row["low"]), 2),
                "close": round(float(row["close"]), 2),
            }
        )
        ema_fast_pts.append({"time": t, "value": round(float(row["ema_fast"]), 2)})
        ema_slow_pts.append({"time": t, "value": round(float(row["ema_slow"]), 2)})

        sig_cls = int(all_signals[idx])
        if sig_cls == 1:
            markers.append(
                {
                    "time": t,
                    "position": "belowBar",
                    "color": "#10b981",
                    "shape": "arrowUp",
                    "text": f"BUY {float(p_buy_arr[idx]) * 100:.0f}%",
                }
            )
        elif sig_cls == -1:
            markers.append(
                {
                    "time": t,
                    "position": "aboveBar",
                    "color": "#ef4444",
                    "shape": "arrowDown",
                    "text": f"SELL {float(p_sell_arr[idx]) * 100:.0f}%",
                }
            )

    latest_row = chart_df.iloc[-1]
    latest_sig = int(all_signals[-1])
    latest_buy = float(p_buy_arr[-1])
    latest_sell = float(p_sell_arr[-1])
    latest_hold = float(p_hold_arr[-1])

    prob_dict = {
        "BUY": round(latest_buy * 100, 1),
        "SELL": round(latest_sell * 100, 1),
        "HOLD": round(latest_hold * 100, 1),
    }

    if latest_sig == 1:
        pred_class, pred_prob = 1, latest_buy
    elif latest_sig == -1:
        pred_class, pred_prob = -1, latest_sell
    else:
        pred_class = 0
        pred_prob = max(latest_buy, latest_sell)

    buy_p = prob_dict.get("BUY", 0.0)
    sell_p = prob_dict.get("SELL", 0.0)
    lean_side = "SELL" if (pred_class == -1 or (pred_class == 0 and sell_p > buy_p)) else "BUY"

    # Load M5 candles independently and detect any H1/M5 feed mismatch
    m5_df, m5_source, m5_from_mt5 = _get_latest_m5_candles(cfg, symbol=symbol, refresh=refresh)
    using_mt5_bridge = h1_from_mt5 and m5_from_mt5
    feed_mismatch = (m5_df is not None) and (h1_from_mt5 != m5_from_mt5)

    mt5_quote = _get_fresh_mt5_quote() if h1_from_mt5 else None
    spot_quote = (
        mt5_quote
        if (using_mt5_bridge and mt5_quote is not None)
        else (_get_cached_spot_quote(timeout=3) if (refresh and not h1_from_mt5) else mt5_quote)
    )

    h1_close_raw = float(latest_row["close"])
    h1_atr = float(latest_row["atr"])
    allowed_triggers = tuple(risk_cfg.get("m5_allowed_triggers", ["BOS", "SWEEP", "PULLBACK"]))
    m5_entry = evaluate_m5_entry(
        m5_df,
        h1_bias=int(pred_class),
        allowed_triggers=allowed_triggers,
        h1_close=h1_close_raw if not feed_mismatch else None,
        h1_atr=h1_atr,
    )

    # Anchor executable entry price to live MT5 Ask/Bid (or latest M5 close), NEVER stale H1 close when M5 is present
    entry_anchor = "h1_close"
    if using_mt5_bridge and mt5_quote is not None:
        exec_entry_raw = float(mt5_quote["ask"]) if lean_side == "BUY" else float(mt5_quote["bid"])
        entry_anchor = "mt5_ask" if lean_side == "BUY" else "mt5_bid"
    elif m5_df is not None and not m5_df.empty and not feed_mismatch:
        exec_entry_raw = float(m5_df.iloc[-1]["close"])
        entry_anchor = "m5_close"
    else:
        exec_entry_raw = h1_close_raw

    # Compute true entry drift from H1 signal bar in H1 ATR multiples (chase protection)
    entry_drift_atr: float | None = None
    if pred_class in (1, -1) and not feed_mismatch and h1_atr > 0:
        entry_drift_atr = round(abs(exec_entry_raw - h1_close_raw) / h1_atr, 3)

    signal = generate_signal(
        latest_row=latest_row,
        predicted_class=pred_class,
        class_probability=pred_prob,
        threshold=threshold,
        risk_cfg=risk_cfg,
        entry_price=exec_entry_raw,
    )

    ref_plan = build_trade_plan(
        side=lean_side,
        entry=exec_entry_raw,
        atr=h1_atr,
        account_balance=risk_cfg["account_balance"],
        risk_per_trade_pct=risk_cfg["risk_per_trade_pct"],
        atr_sl_multiplier=risk_cfg["atr_sl_multiplier"],
        min_risk_reward=risk_cfg["min_risk_reward"],
        account_type=risk_cfg["account_type"],
        contract_size_oz=float(risk_cfg.get("contract_size_oz", 100.0)),
        min_lot=float(risk_cfg.get("min_lot", 0.01)),
        lot_step=float(risk_cfg.get("lot_step", 0.01)),
        max_lot=float(risk_cfg.get("max_lot", 50.0)),
    )

    active_plan_dict = signal if signal is not None else {
        "entry": ref_plan.entry,
        "stop_loss": ref_plan.stop_loss,
        "take_profit": ref_plan.take_profit,
        "risk_amount": ref_plan.risk_amount,
        "actual_risk_amount": ref_plan.actual_risk_amount,
        "actual_risk_pct": ref_plan.actual_risk_pct,
        "position_size": ref_plan.position_size,
        "mt5_lots": ref_plan.mt5_lots,
        "effective_oz": ref_plan.effective_oz,
        "min_lot_risk_amount": ref_plan.min_lot_risk_amount,
        "min_lot_risk_pct": ref_plan.min_lot_risk_pct,
        "is_size_valid": ref_plan.is_size_valid,
        "min_lot_warning": ref_plan.min_lot_warning,
        "account_type": ref_plan.account_type,
        "contract_size_oz": ref_plan.contract_size_oz,
    }

    entry = round(float(active_plan_dict["entry"]), 2)
    stop_loss = round(float(active_plan_dict["stop_loss"]), 2)
    take_profit = round(float(active_plan_dict["take_profit"]), 2)
    risk_amount = round(float(active_plan_dict["risk_amount"]), 2)
    actual_risk_amount = round(float(active_plan_dict["actual_risk_amount"]), 2)
    actual_risk_pct = round(float(active_plan_dict["actual_risk_pct"]), 3)
    mt5_lots = float(active_plan_dict["mt5_lots"])
    effective_oz = round(float(active_plan_dict["effective_oz"]), 4)
    is_size_valid = bool(active_plan_dict["is_size_valid"])
    min_lot_warning = active_plan_dict["min_lot_warning"]
    rr_ratio = float(risk_cfg["min_risk_reward"])
    display_risk_for_tp = actual_risk_amount if is_size_valid and actual_risk_amount > 0 else risk_amount
    potential_profit = round(display_risk_for_tp * rr_ratio, 2)

    prev_close = float(chart_df.iloc[-2]["close"]) if len(chart_df) > 1 else h1_close_raw
    change_pct = ((exec_entry_raw - prev_close) / prev_close) * 100 if prev_close else 0.0
    last_ts_dt = pd.to_datetime(latest_row["timestamp"], utc=True)
    last_ts = last_ts_dt.strftime("%Y-%m-%d %H:%M UTC")

    sess_start = int((session_cfg or {}).get("start_hour_utc", 7))
    sess_end = int((session_cfg or {}).get("end_hour_utc", 20))
    sess_enabled = bool((session_cfg or {}).get("enabled", True))
    in_session_now = (
        bool(is_in_session(pd.Series([last_ts_dt]), start_hour_utc=sess_start, end_hour_utc=sess_end).iloc[0])
        if sess_enabled
        else True
    )

    h1_diff = float(latest_row.get("h1_ema50_diff", 0.0))
    h4_diff = float(latest_row.get("h4_ema50_diff", 0.0))
    h1_trend = "BULLISH" if h1_diff > 0 else ("BEARISH" if h1_diff < 0 else "NEUTRAL")
    h4_trend = "BULLISH" if h4_diff > 0 else ("BEARISH" if h4_diff < 0 else "NEUTRAL")
    pd_pos = round(float(latest_row.get("pd_range_pos", 0.5)) * 100, 0)
    atr_ratio = round(float(latest_row.get("atr_ratio", 1.0)), 2)

    # Evaluate pre-trade safety guardrails BEFORE finalizing M5 badge, banner, and alerts
    journal_risk = summarize_journal_risk()
    is_closed_now, market_close_reason = check_gold_market_hours() if refresh else (False, None)

    feed_blocker: str | None = None
    guard_warnings: list[str] = []
    if refresh:
        if feed_mismatch:
            feed_blocker = f"Feed mismatch: H1 ({data_source}) vs M5 ({m5_source}). Wait for both MT5 timeframes to sync."
        elif bool(risk_cfg.get("require_mt5_live", False)) and not using_mt5_bridge:
            feed_blocker = "MT5 live bridge required for real-money mode (attach scripts/mt5_bridge.mq5 in MT5)."
        elif data_source.startswith("cached"):
            feed_blocker = f"Live data feed unreachable — showing stale {data_source}."
        elif not using_mt5_bridge:
            guard_warnings.append(
                "Using yfinance futures + spot shift (not direct MT5 broker feed). Connect scripts/mt5_bridge.mq5 for exact MT5 prices."
            )

    risk_guard = evaluate_risk_guards(
        spot_spread=float(spot_quote["spread"]) if (spot_quote and spot_quote.get("spread") is not None) else None,
        max_spread_usd=float(risk_cfg.get("max_spread_usd", 0.80)),
        atr_ratio=float(atr_ratio),
        max_atr_ratio=float(risk_cfg.get("max_atr_ratio", 2.5)),
        in_session=in_session_now,
        daily_loss_pct=float(journal_risk["daily_loss_pct"]),
        max_daily_loss_pct=float(risk_cfg.get("max_daily_loss_pct", 1.0)),
        consecutive_losses=int(journal_risk["consecutive_losses"]),
        max_consecutive_losses=int(risk_cfg.get("max_consecutive_losses", 3)),
        is_weekend_closed=is_closed_now,
        market_close_reason=market_close_reason,
        is_size_valid=is_size_valid,
        min_lot_warning=min_lot_warning,
        entry_drift_atr=entry_drift_atr,
        max_entry_drift_atr=float(risk_cfg.get("max_m5_entry_drift_atr", 1.0)),
        feed_blocker=feed_blocker,
        warnings=guard_warnings,
    )

    # Never display M5 READY if safety guardrails block the trade
    if signal is not None and not risk_guard["allowed"]:
        m5_entry = evaluate_m5_entry(
            m5_df,
            h1_bias=0,
            allowed_triggers=allowed_triggers,
            h1_close=h1_close_raw if not feed_mismatch else None,
            h1_atr=h1_atr,
            blocked_reason=risk_guard["blockers"][0],
        )

    require_m5 = bool(risk_cfg.get("require_m5_confirmation", True))
    m5_ready = m5_entry.get("status") == "READY"
    is_actionable = (signal is not None) and bool(risk_guard["allowed"]) and (m5_ready if require_m5 else True)

    # Build M5 chart series AFTER gating m5_entry so blocked trades never draw green M5 entry arrows.
    # Populate full leakage-free historical M5 entry markers across the last 360 M5 candles (~30h).
    m5_chart: dict[str, Any] | None = None
    if m5_df is not None and len(m5_df) >= 25:
        m5_work = m5_df.copy().reset_index(drop=True)
        m5_work["ema_fast"] = m5_work["close"].ewm(span=20, adjust=False).mean()
        m5_work["ema_slow"] = m5_work["close"].ewm(span=50, adjust=False).mean()
        m5_max_bars = 360
        m5_tail = m5_work.tail(m5_max_bars).reset_index(drop=True)
        m5_candles, m5_ef, m5_es, m5_markers = [], [], [], []
        for _, r in m5_tail.iterrows():
            t = int(pd.to_datetime(r["timestamp"], utc=True).timestamp())
            m5_candles.append(
                {
                    "time": t,
                    "open": round(float(r["open"]), 2),
                    "high": round(float(r["high"]), 2),
                    "low": round(float(r["low"]), 2),
                    "close": round(float(r["close"]), 2),
                }
            )
            m5_ef.append({"time": t, "value": round(float(r["ema_fast"]), 2)})
            m5_es.append({"time": t, "value": round(float(r["ema_slow"]), 2)})

        hist_m5_events = find_m5_historical_triggers(
            m5_df=m5_df,
            h1_df=chart_df,
            h1_signals=all_signals,
            h1_p_buy=p_buy_arr,
            h1_p_sell=p_sell_arr,
            allowed_triggers=allowed_triggers,
            max_drift_atr=float(risk_cfg.get("max_m5_entry_drift_atr", 1.0)),
            max_bars=m5_max_bars,
        )
        last_m5_time = m5_candles[-1]["time"] if m5_candles else None
        seen_marker_times: set[int] = set()
        for ev in hist_m5_events:
            if last_m5_time is not None and ev["time"] == last_m5_time and not is_actionable:
                continue
            is_buy = ev["side"] == "BUY"
            m5_markers.append(
                {
                    "time": ev["time"],
                    "position": "belowBar" if is_buy else "aboveBar",
                    "color": "#10b981" if is_buy else "#ef4444",
                    "shape": "arrowUp" if is_buy else "arrowDown",
                    "text": f"M5 {ev['trigger']} {ev['side']} {ev['confidence']:.0f}%",
                }
            )
            seen_marker_times.add(ev["time"])

        if is_actionable and m5_ready and last_m5_time is not None and last_m5_time not in seen_marker_times:
            is_buy = pred_class == 1
            m5_markers.append(
                {
                    "time": last_m5_time,
                    "position": "belowBar" if is_buy else "aboveBar",
                    "color": "#10b981" if is_buy else "#ef4444",
                    "shape": "arrowUp" if is_buy else "arrowDown",
                    "text": f"M5 {m5_entry.get('trigger')} {'BUY' if is_buy else 'SELL'} {round(pred_prob * 100):.0f}%",
                }
            )
        m5_markers.sort(key=lambda m: m["time"])
        m5_chart = {
            "timeframe": "5m",
            "last_candle": m5_entry.get("candle_time"),
            "candles": m5_candles,
            "ema_fast": m5_ef,
            "ema_slow": m5_es,
            "markers": m5_markers,
        }

    # Align yfinance futures candles & SL/TP to Spot XAU/USD using the FRESHEST futures bar (M5, not stale H1!).
    # Never apply futures basis shift to direct MT5 spot candles.
    basis_offset = 0.0
    if spot_quote is not None and not h1_from_mt5:
        ref_fut_close = (
            float(m5_df.iloc[-1]["close"])
            if (m5_df is not None and not m5_df.empty and not m5_from_mt5)
            else h1_close_raw
        )
        basis_offset = round(float(spot_quote["mid"]) - ref_fut_close, 2)
        if abs(basis_offset) > 0.0:
            for c_item in candles:
                for k in ("open", "high", "low", "close"):
                    c_item[k] = round(c_item[k] + basis_offset, 2)
            for pt in ema_fast_pts:
                pt["value"] = round(pt["value"] + basis_offset, 2)
            for pt in ema_slow_pts:
                pt["value"] = round(pt["value"] + basis_offset, 2)
            entry = round(entry + basis_offset, 2)
            stop_loss = round(stop_loss + basis_offset, 2)
            take_profit = round(take_profit + basis_offset, 2)
            if signal is not None:
                signal = dict(signal)
                signal["entry"] = entry
                signal["stop_loss"] = stop_loss
                signal["take_profit"] = take_profit
            if m5_chart is not None and not m5_from_mt5:
                for c_item in m5_chart["candles"]:
                    for k in ("open", "high", "low", "close"):
                        c_item[k] = round(c_item[k] + basis_offset, 2)
                for pt in m5_chart["ema_fast"]:
                    pt["value"] = round(pt["value"] + basis_offset, 2)
                for pt in m5_chart["ema_slow"]:
                    pt["value"] = round(pt["value"] + basis_offset, 2)
            if not m5_from_mt5:
                for lvl_k in (
                    "m5_close",
                    "m5_ema20",
                    "bos_buy_level",
                    "bos_sell_level",
                    "sweep_buy_level",
                    "sweep_sell_level",
                ):
                    if m5_entry.get(lvl_k) is not None:
                        m5_entry[lvl_k] = round(m5_entry[lvl_k] + basis_offset, 2)
            data_source = f"spot-aligned ({spot_quote['source']}, basis {basis_offset:+.2f})"

    if is_actionable and signal is not None:
        trig_tag = f" (M5 {m5_entry['trigger']})" if m5_ready else ""
        action_label = f"ENTER {signal['side']} NOW{trig_tag}"
        action_sub = (
            f"Confirmed {cfg['market']['timeframe'].upper()} + M5 setup • {round(pred_prob * 100, 1)}% ≥ "
            f"{round(threshold * 100, 0):.0f}% • {mt5_lots:g} lots ({risk_cfg['account_type']})"
        )
    elif signal is not None and not risk_guard["allowed"]:
        action_label = "BLOCKED — RISK GUARD"
        action_sub = risk_guard["blockers"][0]
    elif signal is not None and require_m5 and not m5_ready:
        action_label = f"H1 {signal['side']} BIAS — WAIT M5"
        action_sub = m5_entry.get("reason", "Waiting for M5 BOS/Sweep/Pullback trigger.")
    elif not in_session_now:
        action_label = "WAIT — OFF SESSION"
        action_sub = f"Outside London/NY window ({sess_start:02d}:00–{sess_end:02d}:00 UTC)"
    else:
        action_label = "WAIT — DO NOT ENTER"
        action_sub = (
            f"Confidence {round(pred_prob * 100, 1)}% < {round(threshold * 100, 0):.0f}% threshold "
            f"(Leaning {lean_side})"
        )

    alert_status = "skipped"
    if refresh and is_actionable and signal is not None:
        alert_sig = dict(signal)
        alert_sig["m5_trigger"] = m5_entry.get("trigger")
        candle_key_ts = m5_entry.get("candle_time") if (require_m5 and m5_entry.get("candle_time")) else last_ts
        log_signal_event(
            {
                "event_key": f"XAU/USD|{cfg['market']['timeframe']}|{last_ts}|{signal['side']}|{m5_entry.get('trigger') or 'H1'}",
                "candle_time_utc": candle_key_ts,
                "h1_candle_utc": last_ts,
                "side": signal["side"],
                "confidence": round(pred_prob * 100, 1),
                "entry": entry,
                "entry_anchor": entry_anchor,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "mt5_lots": mt5_lots,
                "account_type": risk_cfg["account_type"],
                "risk_amount": actual_risk_amount,
                "actual_risk_pct": actual_risk_pct,
                "position_size": effective_oz,
                "spot_spread": spot_quote.get("spread") if spot_quote else None,
                "basis_offset": basis_offset,
                "m5_status": m5_entry.get("status"),
                "m5_trigger": m5_entry.get("trigger"),
                "entry_drift_atr": entry_drift_atr,
                "source": data_source,
            }
        )
        _, alert_status = send_trade_alert(
            signal=alert_sig,
            timeframe="5m/1h" if require_m5 else cfg["market"]["timeframe"],
            candle_time=candle_key_ts,
            symbol_label="XAU/USD",
            deduplicate=True,
        )

    model_type_raw = bundle.get("model_type", "ML")
    if model_type_raw == "directional_blend":
        model_type_label = "Directional Blend (LogReg + LightGBM)"
        if bundle.get("h4_trend_filter"):
            model_type_label += " + H4 Filter"
    elif model_type_raw == "ensemble_pair":
        model_type_label = "3-Model Ensemble (HistGBM + LGBM + XGB)"
    else:
        model_type_label = str(model_type_raw)

    train_dataset_name = Path(bundle.get("train_dataset", cfg.get("paths", {}).get("train_dataset", ""))).name
    trained_through = bundle.get("trained_through_utc")

    display_close = round(exec_entry_raw + (0.0 if h1_from_mt5 else basis_offset), 2)

    return {
        "model_name": bundle.get("model_name", "savittrading"),
        "model_type": model_type_label,
        "train_dataset": train_dataset_name,
        "trained_through_utc": trained_through,
        "symbol": symbol,
        "label": SUPPORTED_MARKETS.get(symbol, {}).get("label", symbol),
        "timeframe": cfg["market"]["timeframe"],
        "source": data_source,
        "m5_source": m5_source,
        "mt5_connected": using_mt5_bridge,
        "mt5_broker": mt5_broker,
        "last_candle": last_ts,
        "change_pct": round(change_pct, 3),
        "telegram_alert": alert_status,
        "in_session": in_session_now,
        "session_window": f"{sess_start:02d}:00–{sess_end:02d}:00 UTC",
        "candles": candles,
        "ema_fast": ema_fast_pts,
        "ema_slow": ema_slow_pts,
        "markers": markers,
        "m5_entry": m5_entry,
        "m5_chart": m5_chart,
        "spot_quote": spot_quote,
        "basis_offset": basis_offset,
        "risk_guard": risk_guard,
        "journal_risk": journal_risk,
        "prediction": {
            "decision": signal["side"] if is_actionable and signal is not None else "HOLD",
            "h1_signal": signal["side"] if signal is not None else "HOLD",
            "action_label": action_label,
            "action_sub": action_sub,
            "lean_side": lean_side,
            "top_class": label_map.get(pred_class, "HOLD"),
            "confidence": round(pred_prob * 100, 1),
            "threshold": round(threshold * 100, 1),
            "close": display_close,
            "entry_anchor": entry_anchor,
            "atr": round(h1_atr, 2),
            "atr_ratio": atr_ratio,
            "rsi": round(float(latest_row["rsi"]), 1),
            "h1_trend": h1_trend,
            "h4_trend": h4_trend,
            "pd_range_pos_pct": pd_pos,
            "entry": entry,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "sl_distance": round(abs(entry - stop_loss), 2),
            "tp_distance": round(abs(take_profit - entry), 2),
            "risk_reward": f"1:{rr_ratio:g}",
            "position_size": round(float(active_plan_dict["position_size"]), 4),
            "mt5_lots": mt5_lots,
            "effective_oz": effective_oz,
            "account_type": risk_cfg["account_type"],
            "contract_size_oz": float(active_plan_dict["contract_size_oz"]),
            "is_size_valid": is_size_valid,
            "min_lot_warning": min_lot_warning,
            "min_lot_risk_amount": float(active_plan_dict["min_lot_risk_amount"]),
            "min_lot_risk_pct": float(active_plan_dict["min_lot_risk_pct"]),
            "risk_amount": risk_amount,
            "actual_risk_amount": actual_risk_amount,
            "actual_risk_pct": actual_risk_pct,
            "potential_profit": potential_profit,
            "reasons": signal["reasons"]
            if signal
            else (
                [
                    f"Session filter active: waiting for London/NY hours ({sess_start:02d}:00–{sess_end:02d}:00 UTC).",
                    f"H1 trend is {h1_trend} | H4 trend is {h4_trend}.",
                ]
                if not in_session_now
                else [
                    f"Model leans {lean_side} (BUY {buy_p}% vs SELL {sell_p}%), waiting for >= {threshold * 100:.0f}% confidence.",
                    f"H1 trend is {h1_trend} | H4 trend is {h4_trend}.",
                    f"Reference {lean_side} SL/TP levels are shown dashed on the chart (not active).",
                ]
            ),
            "probabilities": prob_dict,
            "is_actionable": is_actionable,
        },
    }


@app.post("/api/mt5/candles")
def ingest_mt5_candles(
    payload: Mt5PushPayload,
    x_api_key: str | None = Header(default=None),
) -> dict[str, Any]:
    """Receive closed XAU/USD candles, broker specs, and closed deals pushed from MetaTrader 5 (`scripts/mt5_bridge.mq5`)."""
    global _MT5_LIVE_QUOTE, _MT5_BROKER_STATE

    expected_key = (os.getenv("MT5_BRIDGE_API_KEY") or "").strip()
    if expected_key and (x_api_key or "").strip() != expected_key:
        raise HTTPException(status_code=401, detail="Invalid X-API-Key for MT5 bridge.")

    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    rows = [c.model_dump() for c in payload.candles]
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp", "open", "high", "low", "close"]).sort_values("timestamp")
    df = df.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    if df.empty:
        raise HTTPException(status_code=400, detail="No valid OHLC rows in payload.")

    out_path = raw_dir / f"mt5_XAUUSD_{payload.timeframe}.csv"
    tmp_path = out_path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(out_path)

    now_ts = time.time()
    if payload.bid is not None and payload.ask is not None and payload.bid > 0 and payload.ask >= payload.bid:
        prec = payload.digits if (payload.digits is not None and 2 <= payload.digits <= 4) else 2
        _MT5_LIVE_QUOTE = {
            "bid": round(float(payload.bid), prec),
            "ask": round(float(payload.ask), prec),
            "mid": round((float(payload.bid) + float(payload.ask)) / 2.0, prec),
            "spread": round(float(payload.ask) - float(payload.bid), prec),
            "source": "mt5_broker",
            "_updated_ts": now_ts,
        }

    curr = (payload.account_currency or "").upper()
    is_cent_currency = any(tag in curr for tag in ("USC", "CENT", "EUC", "GBC"))
    broker_acct_type = "cent" if is_cent_currency else "standard"
    if any(
        v is not None
        for v in (
            payload.account_balance,
            payload.contract_size,
            payload.min_lot,
            payload.lot_step,
            payload.is_demo,
        )
    ):
        _MT5_BROKER_STATE = {
            "account_balance": round(float(payload.account_balance), 2) if payload.account_balance is not None else None,
            "account_equity": round(float(payload.account_equity), 2) if payload.account_equity is not None else None,
            "account_currency": curr or None,
            "account_type": broker_acct_type,
            "is_demo": payload.is_demo,
            "contract_size": float(payload.contract_size) if payload.contract_size else None,
            "min_lot": float(payload.min_lot) if payload.min_lot else None,
            "lot_step": float(payload.lot_step) if payload.lot_step else None,
            "max_lot": float(payload.max_lot) if payload.max_lot else None,
            "digits": payload.digits,
            "point": payload.point,
            "_updated_ts": now_ts,
        }

    synced_deals = 0
    if payload.closed_deals:
        ref_bal = float(payload.account_balance or cfg["risk"].get("account_balance", 1000.0))
        synced_deals = sync_mt5_closed_deals(
            [d.model_dump() for d in payload.closed_deals],
            account_balance=ref_bal,
        )

    return {
        "ok": True,
        "timeframe": payload.timeframe,
        "rows": int(len(df)),
        "synced_deals": synced_deals,
        "path": str(out_path),
    }


@app.get("/api/mt5/signal")
def get_mt5_signal(
    balance: float = Query(default=1000.0, gt=0),
    risk_pct: float = Query(default=0.5, gt=0, le=10.0),
    threshold_pct: float = Query(default=58.0, ge=20.0, le=95.0),
    account_type: str = Query(default="auto", pattern="^(auto|standard|cent)$"),
    x_api_key: str | None = Header(default=None),
) -> dict[str, Any]:
    """Compact flat JSON signal for `scripts/mt5_bridge.mq5` to draw M5 arrows, SL/TP lines, and HUD inside MT5."""
    expected_key = (os.getenv("MT5_BRIDGE_API_KEY") or "").strip()
    if expected_key and (x_api_key or "").strip() != expected_key:
        raise HTTPException(status_code=401, detail="Invalid X-API-Key for MT5 signal.")

    if not isinstance(account_type, str):
        account_type = "auto"

    data = predict_latest(
        symbol="GC=F",
        balance=balance,
        risk_pct=risk_pct,
        threshold_pct=threshold_pct,
        account_type=account_type,
        refresh=True,
    )
    p = data["prediction"]
    m5 = data.get("m5_entry") or {}
    rg = data.get("risk_guard") or {}
    sq = data.get("spot_quote") or {}
    jr = data.get("journal_risk") or {}
    blockers = rg.get("blockers") or []

    lean = p.get("lean_side", "BUY")
    bos_lvl = m5.get("bos_buy_level") if lean == "BUY" else m5.get("bos_sell_level")
    swp_lvl = m5.get("sweep_buy_level") if lean == "BUY" else m5.get("sweep_sell_level")

    return {
        "decision": p["decision"],
        "h1_signal": p["h1_signal"],
        "lean_side": lean,
        "action_label": p["action_label"],
        "is_actionable": bool(p["is_actionable"]),
        "confidence": p["confidence"],
        "entry": p["entry"],
        "stop_loss": p["stop_loss"],
        "take_profit": p["take_profit"],
        "mt5_lots": p["mt5_lots"],
        "account_type": p["account_type"],
        "is_size_valid": bool(p["is_size_valid"]),
        "actual_risk_amount": p["actual_risk_amount"],
        "actual_risk_pct": p["actual_risk_pct"],
        "h1_trend": p["h1_trend"],
        "h4_trend": p["h4_trend"],
        "m5_status": m5.get("status", "NO_DATA"),
        "m5_trigger": m5.get("trigger") or "",
        "m5_candle_time": m5.get("candle_time") or "",
        "m5_ema20": m5.get("m5_ema20") or 0.0,
        "m5_bos_level": bos_lvl or 0.0,
        "m5_sweep_level": swp_lvl or 0.0,
        "spread_usd": sq.get("spread") or 0.0,
        "guard_status": rg.get("status", "OK"),
        "guard_reason": blockers[0] if blockers else "CLEAR",
        "today_pnl_pct": jr.get("today_pnl_pct", 0.0),
        "consecutive_losses": jr.get("consecutive_losses", 0),
    }


@app.post("/api/journal/outcome")
def post_trade_outcome(payload: TradeOutcomePayload) -> dict[str, Any]:
    """Record a closed trade outcome so daily loss limit and consecutive-loss cooldown activate."""
    recorded = record_trade_outcome(
        outcome_pct=payload.outcome_pct,
        pnl_usd=payload.pnl_usd,
        event_key=payload.event_key,
        side=payload.side,
        exit_reason=payload.exit_reason,
    )
    return {"ok": recorded, "risk_summary": summarize_journal_risk()}


@app.get("/api/quote")
def get_live_quote() -> dict[str, Any]:
    """Return fast live XAU/USD Bid/Ask/Mid quote for real-time forming candle ticks."""
    quote = _get_fresh_mt5_quote(max_age_sec=300)
    if quote is None:
        quote = _get_cached_spot_quote(timeout=3)
    return {
        "ok": quote is not None,
        "quote": quote,
        "server_utc_ts": int(time.time()),
    }


@app.get("/api/journal")
def get_signal_journal(limit: int = Query(default=20, ge=1, le=200)) -> dict[str, Any]:
    """Return recent persisted signal audit log records and current daily risk stats."""
    return {
        "risk_summary": summarize_journal_risk(),
        "events": load_recent_journal_events(limit=limit),
    }


@app.post("/api/test-alert")
def test_telegram_alert() -> dict[str, Any]:
    """Send a test notification to the configured Telegram group."""
    cfg = load_config()
    tf = cfg["market"]["timeframe"]
    ok, status = send_telegram_message(
        f"savittrading XAU/USD Terminal — Test alert OK. Live {tf}+M5 BUY/SELL signals will post here."
    )
    if not ok:
        raise HTTPException(status_code=502, detail=f"Telegram alert failed: {status}")
    return {"ok": True, "status": status}


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    """Minimal API status page; the interactive UI runs in apps/frontend (Next.js)."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>savittrading — XAU/USD API</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #13161c; color: #e6e8ec; display: grid; place-items: center; min-height: 100vh; margin: 0; }
    .card { max-width: 440px; padding: 28px; border-radius: 12px; border: 1px solid rgba(255,255,255,.1); background: #1a1e26; }
    h1 { margin: 0 0 8px; font-size: 18px; }
    p { margin: 0 0 16px; font-size: 14px; color: #9da4b0; line-height: 1.5; }
    a { display: inline-block; padding: 8px 14px; border-radius: 8px; background: #f59e0b; color: #111; text-decoration: none; font-weight: 600; font-size: 13px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>savittrading — XAU/USD API</h1>
    <p>FastAPI backend is running. Open the Next.js trading terminal UI below or inspect <a href="/docs" style="background:none;color:#f59e0b;padding:0;">/docs</a>.</p>
    <a href="http://localhost:3000">Open XAU/USD Terminal (localhost:3000)</a>
  </div>
</body>
</html>"""
