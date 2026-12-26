from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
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
from src.strategy.m5_entry import evaluate_m5_entry
from src.strategy.risk import build_trade_plan
from src.strategy.risk_guard import (
    evaluate_risk_guards,
    load_recent_journal_events,
    log_signal_event,
    summarize_journal_risk,
)
from src.strategy.signal import generate_signal
from src.utils.alerts import send_telegram_message, send_trade_alert
from src.utils.config import load_config

app = FastAPI(title="XAU/USD AI Candle Predictor", version="1.3.0")

_MT5_LIVE_QUOTE: dict[str, Any] | None = None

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


class Mt5PushPayload(BaseModel):
    symbol: str = "XAUUSD"
    timeframe: str = Field(..., pattern="^(5m|15m|1h|4h)$")
    bid: float | None = None
    ask: float | None = None
    candles: list[Mt5CandleRow] = Field(..., min_length=1)


def _is_fresh_mt5_file(path: Path, max_age_sec: int = 300) -> bool:
    import time

    return path.exists() and (time.time() - path.stat().st_mtime) <= max_age_sec


def _load_model_bundle(models_dir: Path, model_name: str = "savittrading") -> dict[str, Any]:
    model_path = models_dir / f"{model_name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run: .venv/bin/python -m src.models.train"
        )
    return joblib.load(model_path)


def _get_latest_candles(
    cfg: dict, symbol: str, refresh: bool = True
) -> tuple[pd.DataFrame, str]:
    market_cfg = cfg["market"]
    raw_dir = Path(cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    timeframe = market_cfg["timeframe"]
    source = SUPPORTED_MARKETS.get(symbol, {}).get("source", market_cfg.get("source", "yfinance"))

    # Prefer direct MT5 broker feed when fresh (0.00 price difference vs MetaTrader 5!)
    mt5_path = raw_dir / f"mt5_XAUUSD_{timeframe}.csv"
    if _is_fresh_mt5_file(mt5_path, max_age_sec=300):
        return load_ohlcv_csv(mt5_path, source_tz="UTC"), f"live (MT5 bridge {timeframe})"

    if refresh:
        try:
            if source == "ccxt":
                csv_path = fetch_crypto_ohlcv(
                    symbol=symbol,
                    timeframe=timeframe,
                    limit=300,
                    exchange_id=market_cfg.get("exchange", "binance"),
                    output_dir=raw_dir,
                )
                return drop_incomplete_candle(load_ohlcv_csv(csv_path), timeframe), "live (binance 24/7)"
            yf_period = "60d" if timeframe == "1h" else ("30d" if timeframe == "15m" else "5d")
            csv_path = fetch_gold_yfinance(
                symbol=symbol,
                timeframe=timeframe,
                period=yf_period,
                output_dir=raw_dir,
            )
            return drop_incomplete_candle(
                resample_ohlcv(load_ohlcv_csv(csv_path), timeframe), timeframe
            ), "live (yfinance)"
        except Exception:
            pass

    safe_symbol = symbol.replace("=", "_").replace("/", "_")
    tf_matching = sorted(raw_dir.glob(f"*{safe_symbol}*{timeframe}.csv"))
    matching = tf_matching or sorted(raw_dir.glob(f"*{safe_symbol}*.csv"))
    if matching:
        return resample_ohlcv(load_ohlcv_csv(matching[0]), timeframe), f"cached ({matching[0].name})"

    configured = cfg.get("paths", {}).get("train_dataset")
    if configured and Path(configured).exists():
        p = Path(configured)
        return resample_ohlcv(load_ohlcv_csv(p), timeframe), f"cached ({p.name})"

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV data found in {raw_dir}. Run scripts/download_dataset.py first."
        )
    return resample_ohlcv(load_ohlcv_csv(csv_files[0]), timeframe), f"cached ({csv_files[0].name})"


def _get_latest_m5_candles(cfg: dict, symbol: str, refresh: bool = True) -> pd.DataFrame | None:
    """Load latest closed 5m candles for top-down M5 entry confirmation (returns None if unavailable)."""
    raw_dir = Path(cfg["paths"]["raw_dir"])
    mt5_m5 = raw_dir / "mt5_XAUUSD_5m.csv"
    if _is_fresh_mt5_file(mt5_m5, max_age_sec=300):
        return load_ohlcv_csv(mt5_m5, source_tz="UTC")
    if refresh:
        try:
            csv_path = fetch_gold_yfinance(
                symbol=symbol,
                timeframe="5m",
                period="5d",
                output_dir=raw_dir,
            )
            return drop_incomplete_candle(load_ohlcv_csv(csv_path), "5m")
        except Exception:
            pass

    safe_symbol = symbol.replace("=", "_").replace("/", "_")
    for cand in [
        *sorted(raw_dir.glob(f"*{safe_symbol}*5m.csv")),
        Path("data/processed/xauusd_5m_utc.csv"),
    ]:
        if cand.exists():
            try:
                if cand.name == "xauusd_5m_utc.csv":
                    # Read only the tail quickly for massive 22-year file
                    return None
                return drop_incomplete_candle(load_ohlcv_csv(cand), "5m")
            except Exception:
                continue
    return None


@app.get("/api/predict")
def predict_latest(
    symbol: str = Query(default="GC=F"),
    balance: float = Query(default=1000.0, gt=0),
    risk_pct: float = Query(default=0.5, gt=0, le=10.0),
    threshold_pct: float = Query(default=58.0, ge=20.0, le=95.0),
    refresh: bool = Query(default=True),
) -> dict[str, Any]:
    """Fetch latest real-world candles, run ML model across chart history, and return SL/TP plan."""
    cfg = load_config()
    feat_cfg = cfg["features"]
    risk_cfg = dict(cfg["risk"])
    risk_cfg["account_balance"] = balance
    risk_cfg["risk_per_trade_pct"] = risk_pct / 100.0
    threshold = threshold_pct / 100.0

    try:
        model_name = cfg["paths"].get("model_name", "savittrading")
        bundle = _load_model_bundle(Path(cfg["paths"]["models_dir"]), model_name=model_name)
        raw_df, data_source = _get_latest_candles(cfg, symbol=symbol, refresh=refresh)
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

    signal = generate_signal(
        latest_row=latest_row,
        predicted_class=pred_class,
        class_probability=pred_prob,
        threshold=threshold,
        risk_cfg=risk_cfg,
    )

    # Always provide exact SL/TP levels (using the higher-probability direction between BUY and SELL)
    buy_p = prob_dict.get("BUY", 0.0)
    sell_p = prob_dict.get("SELL", 0.0)
    lean_side = "SELL" if (pred_class == -1 or (pred_class == 0 and sell_p > buy_p)) else "BUY"
    ref_plan = build_trade_plan(
        side=lean_side,
        entry=float(latest_row["close"]),
        atr=float(latest_row["atr"]),
        account_balance=risk_cfg["account_balance"],
        risk_per_trade_pct=risk_cfg["risk_per_trade_pct"],
        atr_sl_multiplier=risk_cfg["atr_sl_multiplier"],
        min_risk_reward=risk_cfg["min_risk_reward"],
    )

    entry = round(signal["entry"] if signal else ref_plan.entry, 2)
    stop_loss = round(signal["stop_loss"] if signal else ref_plan.stop_loss, 2)
    take_profit = round(signal["take_profit"] if signal else ref_plan.take_profit, 2)
    risk_amount = round(signal["risk_amount"] if signal else ref_plan.risk_amount, 2)
    rr_ratio = float(risk_cfg["min_risk_reward"])
    potential_profit = round(risk_amount * rr_ratio, 2)

    prev_close = float(chart_df.iloc[-2]["close"]) if len(chart_df) > 1 else float(latest_row["close"])
    change_pct = ((float(latest_row["close"]) - prev_close) / prev_close) * 100 if prev_close else 0.0
    last_ts_dt = pd.to_datetime(latest_row["timestamp"], utc=True)
    last_ts = last_ts_dt.strftime("%Y-%m-%d %H:%M UTC")

    sess_start = int((session_cfg or {}).get("start_hour_utc", 7))
    sess_end = int((session_cfg or {}).get("end_hour_utc", 20))
    sess_enabled = bool((session_cfg or {}).get("enabled", True))
    in_session_now = bool(
        is_in_session(pd.Series([last_ts_dt]), start_hour_utc=sess_start, end_hour_utc=sess_end).iloc[0]
    ) if sess_enabled else True

    h1_diff = float(latest_row.get("h1_ema50_diff", 0.0))
    h4_diff = float(latest_row.get("h4_ema50_diff", 0.0))
    h1_trend = "BULLISH" if h1_diff > 0 else ("BEARISH" if h1_diff < 0 else "NEUTRAL")
    h4_trend = "BULLISH" if h4_diff > 0 else ("BEARISH" if h4_diff < 0 else "NEUTRAL")
    pd_pos = round(float(latest_row.get("pd_range_pos", 0.5)) * 100, 0)
    atr_ratio = round(float(latest_row.get("atr_ratio", 1.0)), 2)

    if signal is not None:
        action_label = f"ENTER {signal['side']} NOW"
        action_sub = f"Actionable {cfg['market']['timeframe'].upper()} setup • {round(pred_prob * 100, 1)}% ≥ {round(threshold * 100, 0):.0f}% threshold"
    elif not in_session_now:
        action_label = "WAIT — OFF SESSION"
        action_sub = f"Outside London/NY window ({sess_start:02d}:00–{sess_end:02d}:00 UTC)"
    else:
        action_label = "WAIT — DO NOT ENTER"
        action_sub = f"Confidence {round(pred_prob * 100, 1)}% < {round(threshold * 100, 0):.0f}% threshold (Leaning {lean_side})"

    # Top-down M5 entry timing check paired with H1 AI bias (uses H1 SL/TP, never tight M5 SL)
    m5_df = _get_latest_m5_candles(cfg, symbol=symbol, refresh=refresh)
    m5_entry = evaluate_m5_entry(m5_df, h1_bias=int(pred_class))

    m5_chart: dict[str, Any] | None = None
    if m5_df is not None and len(m5_df) >= 25:
        m5_work = m5_df.copy().reset_index(drop=True)
        m5_work["ema_fast"] = m5_work["close"].ewm(span=20, adjust=False).mean()
        m5_work["ema_slow"] = m5_work["close"].ewm(span=50, adjust=False).mean()
        m5_tail = m5_work.tail(180).reset_index(drop=True)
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
        if m5_entry.get("status") == "READY" and m5_candles:
            is_buy = pred_class == 1
            m5_markers.append(
                {
                    "time": m5_candles[-1]["time"],
                    "position": "belowBar" if is_buy else "aboveBar",
                    "color": "#10b981" if is_buy else "#ef4444",
                    "shape": "arrowUp" if is_buy else "arrowDown",
                    "text": f"M5 {m5_entry.get('trigger')} ({'BUY' if is_buy else 'SELL'})",
                }
            )
        m5_chart = {
            "timeframe": "5m",
            "last_candle": m5_entry.get("candle_time"),
            "candles": m5_candles,
            "ema_fast": m5_ef,
            "ema_slow": m5_es,
            "markers": m5_markers,
        }

    # Align futures candles & SL/TP prices to real-world Spot XAU/USD (keeps ML features untouched).
    # Skip basis shift when direct MT5 broker candles are already active (0.00 difference).
    using_mt5_bridge = data_source.startswith("live (MT5 bridge")
    spot_quote = (
        dict(_MT5_LIVE_QUOTE)
        if (using_mt5_bridge and _MT5_LIVE_QUOTE is not None)
        else (fetch_spot_gold_quote() if (refresh and not using_mt5_bridge) else None)
    )
    basis_offset = 0.0
    if spot_quote is not None and not using_mt5_bridge:
        fut_close = float(latest_row["close"])
        basis_offset = round(float(spot_quote["mid"]) - fut_close, 2)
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
            if m5_chart is not None:
                for c_item in m5_chart["candles"]:
                    for k in ("open", "high", "low", "close"):
                        c_item[k] = round(c_item[k] + basis_offset, 2)
                for pt in m5_chart["ema_fast"]:
                    pt["value"] = round(pt["value"] + basis_offset, 2)
                for pt in m5_chart["ema_slow"]:
                    pt["value"] = round(pt["value"] + basis_offset, 2)
            if m5_entry.get("m5_close") is not None:
                m5_entry["m5_close"] = round(m5_entry["m5_close"] + basis_offset, 2)
            if m5_entry.get("m5_ema20") is not None:
                m5_entry["m5_ema20"] = round(m5_entry["m5_ema20"] + basis_offset, 2)
            data_source = f"spot-aligned ({spot_quote['source']}, basis {basis_offset:+.2f})"

    # Evaluate pre-trade safety guardrails (spread spike, news volatility, daily loss, weekend)
    journal_risk = summarize_journal_risk()
    now_utc = pd.Timestamp.now(tz="UTC")
    is_weekend = (now_utc.day_of_week == 5) or (now_utc.day_of_week == 6 and now_utc.hour < 22)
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
        is_weekend_closed=is_weekend if refresh else False,
    )
    if signal is not None and not risk_guard["allowed"]:
        action_label = "BLOCKED — RISK GUARD"
        action_sub = risk_guard["blockers"][0]

    alert_status = "skipped"
    if refresh and signal is not None and risk_guard["allowed"]:
        log_signal_event(
            {
                "event_key": f"XAU/USD|{cfg['market']['timeframe']}|{last_ts}|{signal['side']}",
                "candle_time_utc": last_ts,
                "side": signal["side"],
                "confidence": round(pred_prob * 100, 1),
                "entry": entry,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "risk_amount": risk_amount,
                "position_size": round(signal["position_size"], 4),
                "spot_spread": spot_quote.get("spread") if spot_quote else None,
                "basis_offset": basis_offset,
                "m5_status": m5_entry.get("status"),
                "m5_trigger": m5_entry.get("trigger"),
                "source": data_source,
            }
        )
        _, alert_status = send_trade_alert(
            signal=signal,
            timeframe=cfg["market"]["timeframe"],
            candle_time=last_ts,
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

    return {
        "model_name": bundle.get("model_name", "savittrading"),
        "model_type": model_type_label,
        "train_dataset": train_dataset_name,
        "symbol": symbol,
        "label": SUPPORTED_MARKETS.get(symbol, {}).get("label", symbol),
        "timeframe": cfg["market"]["timeframe"],
        "source": data_source,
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
        "prediction": {
            "decision": signal["side"] if (signal and risk_guard["allowed"]) else "HOLD",
            "action_label": action_label,
            "action_sub": action_sub,
            "lean_side": lean_side,
            "top_class": label_map.get(pred_class, "HOLD"),
            "confidence": round(pred_prob * 100, 1),
            "threshold": round(threshold * 100, 1),
            "close": round(float(latest_row["close"]) + basis_offset, 2),
            "atr": round(float(latest_row["atr"]), 2),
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
            "position_size": round(signal["position_size"] if signal else ref_plan.position_size, 4),
            "risk_amount": risk_amount,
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
            "is_actionable": (signal is not None) and bool(risk_guard["allowed"]),
        },
    }


@app.post("/api/mt5/candles")
def ingest_mt5_candles(payload: Mt5PushPayload) -> dict[str, Any]:
    """Receive closed XAU/USD candles pushed directly from MetaTrader 5 EA (`scripts/mt5_bridge.mq5`)."""
    global _MT5_LIVE_QUOTE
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

    if payload.bid is not None and payload.ask is not None and payload.bid > 0 and payload.ask >= payload.bid:
        _MT5_LIVE_QUOTE = {
            "bid": round(float(payload.bid), 2),
            "ask": round(float(payload.ask), 2),
            "mid": round((float(payload.bid) + float(payload.ask)) / 2.0, 2),
            "spread": round(float(payload.ask) - float(payload.bid), 2),
            "source": "mt5_broker",
        }
    return {"ok": True, "timeframe": payload.timeframe, "rows": int(len(df)), "path": str(out_path)}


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
        f"savittrading XAU/USD Terminal — Test alert OK. Live {tf} BUY/SELL signals will post here."
    )
    if not ok:
        raise HTTPException(status_code=502, detail=f"Telegram alert failed: {status}")
    return {"ok": True, "status": status}


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>savittrading — XAU/USD Trading Terminal</title>
  <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
  <style>
    :root {
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-2: #f1f5f9;
      --surface-3: #e2e8f0;
      --border: #e2e8f0;
      --border-strong: #cbd5e1;
      --text: #0f172a;
      --text-soft: #334155;
      --muted: #64748b;
      --buy: #089981;
      --buy-bg: #ecfdf5;
      --buy-border: #6ee7b7;
      --buy-text: #065f46;
      --sell: #f23645;
      --sell-bg: #fef2f2;
      --sell-border: #fca5a5;
      --sell-text: #991b1b;
      --hold: #d97706;
      --hold-bg: #fffbeb;
      --hold-border: #fcd34d;
      --hold-text: #92400e;
      --accent: #2563eb;
      --accent-hover: #1d4ed8;
      --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
      --shadow-md: 0 4px 12px rgba(15, 23, 42, 0.08);
      --ohlc-bg: rgba(255, 255, 255, 0.92);
    }
    html[data-theme="dark"] {
      --bg: #0b0f17;
      --surface: #111827;
      --surface-2: #1f2937;
      --surface-3: #334155;
      --border: #1f2937;
      --border-strong: #334155;
      --text: #f1f5f9;
      --text-soft: #cbd5e1;
      --muted: #94a3b8;
      --buy: #10b981;
      --buy-bg: rgba(16, 185, 129, 0.14);
      --buy-border: rgba(16, 185, 129, 0.45);
      --buy-text: #34d399;
      --sell: #ef4444;
      --sell-bg: rgba(239, 68, 68, 0.14);
      --sell-border: rgba(239, 68, 68, 0.45);
      --sell-text: #f87171;
      --hold: #f59e0b;
      --hold-bg: rgba(245, 158, 11, 0.12);
      --hold-border: rgba(245, 158, 11, 0.45);
      --hold-text: #fbbf24;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.35);
      --shadow-md: 0 6px 18px rgba(0, 0, 0, 0.45);
      --ohlc-bg: rgba(17, 24, 39, 0.90);
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      -webkit-font-smoothing: antialiased;
    }

    /* Header */
    .topbar {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 10px; padding: 10px 18px;
      background: var(--surface); border-bottom: 1px solid var(--border);
      box-shadow: var(--shadow-sm); z-index: 10;
    }
    .brand { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .brand-logo {
      display: flex; align-items: center; gap: 8px;
      font-size: 15px; font-weight: 800; letter-spacing: -0.2px; color: var(--text);
    }
    .gold-badge {
      background: #fef3c7; color: #92400e; border: 1px solid #fcd34d;
      padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 700;
    }
    .pill {
      display: inline-flex; align-items: center; gap: 6px; font-size: 11.5px; font-weight: 500;
      padding: 4px 10px; border-radius: 999px; background: var(--surface-2);
      border: 1px solid var(--border); color: var(--text-soft); font-variant-numeric: tabular-nums;
    }
    .pill.active { color: var(--buy-text); border-color: var(--buy-border); background: var(--buy-bg); }
    .pill.off { color: var(--hold-text); border-color: var(--hold-border); background: var(--hold-bg); }
    .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--buy); }
    .dot.paused { background: var(--hold); }

    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .ctrl { display: flex; align-items: center; gap: 5px; font-size: 11.5px; font-weight: 500; color: var(--muted); }
    input[type="number"] {
      background: var(--surface); color: var(--text); border: 1px solid var(--border-strong);
      border-radius: 6px; padding: 5px 8px; font-size: 12px; font-weight: 600; width: 68px;
      outline: none; font-variant-numeric: tabular-nums; transition: border-color .15s, box-shadow .15s;
    }
    input[type="number"]:focus {
      border-color: var(--accent); box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
    }
    .btn {
      background: var(--accent); color: #fff; border: none; border-radius: 6px;
      padding: 6px 13px; font-size: 12px; font-weight: 600; cursor: pointer;
      transition: background .15s;
    }
    .btn:hover { background: var(--accent-hover); }
    .btn-ghost {
      background: var(--surface); color: var(--text-soft); border: 1px solid var(--border-strong);
      border-radius: 6px; padding: 7px 11px; font-size: 12px; font-weight: 600; cursor: pointer;
      transition: background .15s, border-color .15s;
    }
    .btn-ghost:hover { background: var(--surface-2); border-color: var(--muted); }
    .tf-switch {
      display: inline-flex; border: 1px solid var(--border-strong);
      border-radius: 6px; overflow: hidden; background: var(--surface-2);
    }
    .tf-btn {
      background: transparent; color: var(--text-soft); border: none;
      padding: 5px 10px; font-size: 11.5px; font-weight: 700; cursor: pointer;
    }
    .tf-btn.active { background: var(--accent); color: #fff; }

    /* Main Grid */
    .main {
      flex: 1; display: grid; grid-template-columns: 1fr 370px; min-height: 0;
    }
    @media (max-width: 1024px) {
      body { height: auto; overflow: auto; }
      .main { grid-template-columns: 1fr; }
      #chart-wrap { height: 480px; }
    }

    /* Chart Area */
    #chart-wrap {
      position: relative; background: var(--surface);
      border-right: 1px solid var(--border); min-height: 460px;
    }
    #chart { width: 100%; height: 100%; }
    .ohlc-overlay {
      position: absolute; top: 12px; left: 14px; z-index: 5; pointer-events: none;
      background: var(--ohlc-bg); backdrop-filter: blur(6px);
      padding: 6px 12px; border-radius: 8px; border: 1px solid var(--border);
      box-shadow: var(--shadow-sm);
      font-size: 12px; display: flex; gap: 12px; flex-wrap: wrap; align-items: center;
      font-variant-numeric: tabular-nums; color: var(--text);
    }
    .ohlc-overlay span b { color: var(--muted); font-weight: 600; margin-right: 3px; }
    .sym-tag { font-weight: 800; color: var(--text); letter-spacing: -0.2px; }
    .legend { display: inline-flex; align-items: center; gap: 10px; font-size: 11px; color: var(--muted); font-weight: 500; }
    .lg-dot { display: inline-block; width: 10px; height: 2.5px; border-radius: 2px; vertical-align: middle; margin-right: 4px; }

    /* Sidebar */
    .sidebar {
      background: var(--bg); padding: 14px; overflow-y: auto;
      display: flex; flex-direction: column; gap: 11px;
    }
    .panel {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 10px; padding: 12px; box-shadow: var(--shadow-sm);
    }

    .action-banner {
      padding: 13px 14px; border-radius: 10px;
      display: flex; justify-content: space-between; align-items: center;
      box-shadow: var(--shadow-sm); transition: all .2s ease;
    }
    .action-banner.BUY { background: var(--buy-bg); border: 1.5px solid var(--buy); }
    .action-banner.SELL { background: var(--sell-bg); border: 1.5px solid var(--sell); }
    .action-banner.HOLD { background: var(--hold-bg); border: 1px solid var(--hold-border); }
    .action-kicker { font-size: 10px; font-weight: 700; letter-spacing: 0.7px; text-transform: uppercase; color: var(--muted); }
    .action-title { font-size: 18px; font-weight: 800; letter-spacing: -0.2px; margin-top: 2px; }
    .action-banner.BUY .action-title { color: var(--buy-text); }
    .action-banner.SELL .action-title { color: var(--sell-text); }
    .action-banner.HOLD .action-title { color: var(--hold-text); }
    .action-sub { font-size: 11.5px; color: var(--text-soft); margin-top: 3px; line-height: 1.35; }
    .conf-box { text-align: right; min-width: 64px; }
    .conf-val { font-size: 20px; font-weight: 800; font-variant-numeric: tabular-nums; color: var(--text); }
    .conf-lbl { font-size: 9px; font-weight: 700; color: var(--muted); letter-spacing: 0.6px; }

    .price-card {
      display: flex; justify-content: space-between; align-items: center;
    }
    .price-sub { font-size: 10px; color: var(--muted); font-weight: 700; letter-spacing: 0.5px; text-transform: uppercase; }
    .price-big { font-size: 25px; font-weight: 800; letter-spacing: -0.5px; font-variant-numeric: tabular-nums; color: var(--text); margin-top: 1px; }
    .chg { font-size: 12.5px; font-weight: 700; font-variant-numeric: tabular-nums; padding: 2px 7px; border-radius: 5px; display: inline-block; }
    .chg.pos { color: var(--buy-text); background: var(--buy-bg); }
    .chg.neg { color: var(--sell-text); background: var(--sell-bg); }

    .regime-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
    .r-pill {
      background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
      padding: 7px 6px; text-align: center; box-shadow: var(--shadow-sm);
    }
    .r-lbl { font-size: 9px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.4px; color: var(--muted); }
    .r-val { font-size: 11px; font-weight: 700; margin-top: 3px; font-variant-numeric: tabular-nums; color: var(--text); }
    .r-val.bull { color: var(--buy); }
    .r-val.bear { color: var(--sell); }

    .sec-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
    .sec-h { font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); }
    .plan-tag { font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 5px; }
    .plan-tag.live { background: var(--buy-bg); color: var(--buy-text); border: 1px solid var(--buy-border); }
    .plan-tag.ref { background: var(--surface-2); color: var(--muted); border: 1px solid var(--border); }

    .ticket { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; }
    .t-box {
      background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
      padding: 9px 10px; cursor: pointer; transition: border-color .15s, background .15s;
    }
    .t-box:hover { border-color: var(--accent); background: #eff6ff; }
    .t-box.full { grid-column: span 2; }
    .t-label { font-size: 10px; color: var(--muted); display: flex; justify-content: space-between; font-weight: 700; letter-spacing: 0.3px; }
    .t-val { font-size: 16px; font-weight: 800; margin-top: 3px; font-variant-numeric: tabular-nums; color: var(--text); }
    .t-val.tp { color: var(--buy); }
    .t-val.sl { color: var(--sell); }
    .t-val.entry { color: var(--accent); }
    .t-sub { font-size: 11px; color: var(--muted); margin-top: 2px; font-variant-numeric: tabular-nums; font-weight: 500; }

    .btn-row { display: grid; grid-template-columns: 1fr auto; gap: 7px; margin-top: 9px; }
    .btn-copy {
      width: 100%; padding: 8px 12px; border-radius: 7px;
      background: var(--accent); color: #fff; border: none;
      font-size: 12px; font-weight: 600; cursor: pointer; transition: background .15s;
    }
    .btn-copy:hover { background: var(--accent-hover); }

    .probs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
    .p-card {
      background: var(--bg); border: 1px solid var(--border); border-radius: 7px;
      padding: 8px 6px; text-align: center; font-variant-numeric: tabular-nums;
    }
    .p-bar { height: 5px; background: var(--surface-3); border-radius: 99px; margin-top: 6px; overflow: hidden; }
    .p-bar > div { height: 100%; border-radius: 99px; transition: width .25s ease; }

    ul.reasons { padding-left: 16px; font-size: 12px; line-height: 1.55; color: var(--text-soft); }
    .model-foot {
      font-size: 10.5px; color: var(--muted); text-align: center; line-height: 1.45;
      padding: 2px 4px 6px;
    }
    .toast {
      position: fixed; bottom: 18px; right: 18px; z-index: 50;
      background: var(--surface-3); color: var(--text); border: 1px solid var(--border-strong);
      padding: 9px 14px; border-radius: 8px; font-size: 12px; font-weight: 600;
      box-shadow: var(--shadow-md);
      opacity: 0; pointer-events: none; transition: opacity .2s ease;
    }
    .toast.show { opacity: 1; }
  </style>
</head>
<body>
  <div class="topbar">
    <div class="brand">
      <div class="brand-logo">savittrading <span class="gold-badge">XAU/USD</span></div>
      <span class="pill"><span id="liveDot" class="dot"></span><span id="statusText">Loading real data...</span></span>
      <span id="sessionPill" class="pill">Session: --</span>
      <span id="countdownPill" class="pill">Next close: --:--</span>
    </div>
    <div class="controls">
      <input id="symbol" type="hidden" value="GC=F" />
      <div class="ctrl"><span>Bal $</span><input id="balance" type="number" value="1000" min="10" step="100" /></div>
      <div class="ctrl"><span>Risk %</span><input id="riskPct" type="number" value="0.5" min="0.1" max="10" step="0.1" /></div>
      <div class="ctrl"><span>Conf %</span><input id="thresholdPct" type="number" value="58" min="20" max="90" step="1" /></div>
      <label class="ctrl" style="cursor:pointer;"><input id="autoRefresh" type="checkbox" checked /> Auto 30s</label>
      <div class="tf-switch" title="Switch chart view (AI signal & SL/TP stay on 1h)">
        <button id="tfBtn5m" class="tf-btn" onclick="setChartTf('5m')">5M</button>
        <button id="tfBtn1h" class="tf-btn" onclick="setChartTf('1h')">1H</button>
      </div>
      <button id="themeToggle" class="btn-ghost" style="padding:5px 10px; font-size:11.5px;" onclick="toggleTheme()" title="Switch Light / Dark mode">Dark</button>
      <button class="btn" onclick="loadPrediction()">Refresh</button>
    </div>
  </div>

  <div class="main">
    <div id="chart-wrap">
      <div class="ohlc-overlay" id="ohlcBar">
        <span id="symLabel" class="sym-tag">XAU/USD (1h)</span>
        <span id="ohlcText">O -- H -- L -- C --</span>
        <span class="legend">
          <span><i class="lg-dot" style="background:#2563eb;"></i>EMA 20</span>
          <span><i class="lg-dot" style="background:#d97706;"></i>EMA 50</span>
        </span>
        <span id="sigCount" style="color:var(--muted); font-size:11px; font-weight:500;">0 signals</span>
      </div>
      <div id="chart"></div>
    </div>

    <aside class="sidebar">
      <div id="signalBanner" class="action-banner HOLD">
        <div>
          <div class="action-kicker">AI Trade Decision</div>
          <div id="decisionText" class="action-title">LOADING...</div>
          <div id="decisionSub" class="action-sub">Connecting to XAU/USD market feed...</div>
        </div>
        <div class="conf-box">
          <div id="confVal" class="conf-val">--</div>
          <div class="conf-lbl">CONFIDENCE</div>
        </div>
      </div>

      <div class="panel price-card">
        <div>
          <div class="price-sub">XAU/USD Gold Price</div>
          <div id="closeVal" class="price-big">$--</div>
        </div>
        <div style="text-align:right;">
          <div id="chgVal" class="chg pos">--</div>
          <div id="rsiBadge" style="font-size:11px; color:var(--muted); margin-top:4px; font-weight:500;">RSI --</div>
        </div>
      </div>

      <div class="regime-grid">
        <div class="r-pill"><div class="r-lbl">H1 Trend</div><div id="h1Val" class="r-val">--</div></div>
        <div class="r-pill"><div class="r-lbl">H4 Trend</div><div id="h4Val" class="r-val">--</div></div>
        <div class="r-pill"><div class="r-lbl">PD Range</div><div id="pdVal" class="r-val">--%</div></div>
        <div class="r-pill"><div class="r-lbl">ATR (14)</div><div id="atrVal" class="r-val">$--</div></div>
      </div>

      <div class="panel">
        <div class="sec-row">
          <span class="sec-h">Order Ticket (Click to Copy)</span>
          <span id="planTag" class="plan-tag ref">REFERENCE ONLY</span>
        </div>
        <div class="ticket">
          <div class="t-box full" onclick="copyValue('entry')">
            <div class="t-label"><span>ENTRY PRICE</span><span id="rrTag">1:2 R:R</span></div>
            <div id="entryVal" class="t-val entry">$--</div>
          </div>
          <div class="t-box" onclick="copyValue('sl')">
            <div class="t-label"><span>STOP LOSS (SL)</span></div>
            <div id="slVal" class="t-val sl">$--</div>
            <div id="slSub" class="t-sub">Risk: -$--</div>
          </div>
          <div class="t-box" onclick="copyValue('tp')">
            <div class="t-label"><span>TAKE PROFIT (TP)</span></div>
            <div id="tpVal" class="t-val tp">$--</div>
            <div id="tpSub" class="t-sub">Profit: +$--</div>
          </div>
          <div class="t-box">
            <div class="t-label"><span>POSITION SIZE</span></div>
            <div id="sizeVal" class="t-val" style="font-size:14px;">-- oz</div>
          </div>
          <div class="t-box">
            <div class="t-label"><span>VOLATILITY</span></div>
            <div id="atrRatioVal" class="t-val" style="font-size:14px;">--x avg</div>
          </div>
        </div>
        <div class="btn-row">
          <button class="btn-copy" onclick="copyFullPlan()">Copy Full Trade Plan</button>
          <button class="btn-ghost" onclick="sendTestAlert()" title="Send test alert to Telegram">TG Test</button>
        </div>
      </div>

      <div class="panel">
        <div class="sec-row" style="margin-bottom:6px;">
          <span class="sec-h">Safety Guardrails</span>
          <span id="guardTag" class="plan-tag live">OK</span>
        </div>
        <div id="guardText" style="font-size:11.5px; color:var(--text-soft); line-height:1.45;">Spread, volatility, and daily loss checks active.</div>
      </div>

      <div class="panel">
        <div class="sec-row" style="margin-bottom:6px;">
          <span class="sec-h">M5 Entry Timing (H1 SL)</span>
          <span id="m5Tag" class="plan-tag ref">NO BIAS</span>
        </div>
        <div id="m5Reason" style="font-size:12px; color:var(--text-soft); line-height:1.45;">Waiting for actionable H1 bias before looking for an M5 entry.</div>
      </div>

      <div class="panel">
        <div class="sec-row" style="margin-bottom:8px;">
          <span class="sec-h">Model Probabilities</span>
        </div>
        <div class="probs" id="probsBox"></div>
      </div>

      <div class="panel">
        <div class="sec-row" style="margin-bottom:6px;">
          <span class="sec-h">Setup Analysis</span>
        </div>
        <ul class="reasons" id="reasonsList"></ul>
      </div>

      <div id="modelFoot" class="model-foot">Real Market Data • Directional Blend • London/NY 07:00–20:00 UTC</div>
    </aside>
  </div>

  <div id="toast" class="toast">Copied!</div>

  <script>
    const wrap = document.getElementById('chart-wrap');
    const chart = LightweightCharts.createChart(document.getElementById('chart'), {
      layout: {
        background: { type: 'solid', color: '#ffffff' },
        textColor: '#475569',
        fontFamily: '-apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif',
      },
      grid: {
        vertLines: { color: '#f1f5f9' },
        horzLines: { color: '#f1f5f9' },
      },
      crosshair: {
        mode: LightweightCharts.CrosshairMode.Normal,
        vertLine: { color: '#94a3b8', width: 1, style: 2, labelBackgroundColor: '#0f172a' },
        horzLine: { color: '#94a3b8', width: 1, style: 2, labelBackgroundColor: '#0f172a' },
      },
      timeScale: {
        timeVisible: true,
        secondsVisible: false,
        borderColor: '#e2e8f0',
        rightOffset: 6,
      },
      rightPriceScale: {
        borderColor: '#e2e8f0',
        scaleMargins: { top: 0.14, bottom: 0.12 },
      },
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: '#089981',
      downColor: '#f23645',
      borderVisible: true,
      borderUpColor: '#089981',
      borderDownColor: '#f23645',
      wickUpColor: '#089981',
      wickDownColor: '#f23645',
      priceFormat: { type: 'price', precision: 2, minMove: 0.01 },
    });
    const emaFastSeries = chart.addLineSeries({
      color: '#2563eb', lineWidth: 1.8, priceLineVisible: false, lastValueVisible: false,
    });
    const emaSlowSeries = chart.addLineSeries({
      color: '#d97706', lineWidth: 1.8, priceLineVisible: false, lastValueVisible: false,
    });

    let priceLines = [];
    let lastPayload = null;
    let tfMinutes = 5;
    let selectedChartTf = '5m';
    try { selectedChartTf = localStorage.getItem('savittrading_chart_tf') || '5m'; } catch (e) {}

    function updateTfButtons(activeTf) {
      const b5 = document.getElementById('tfBtn5m');
      const b1 = document.getElementById('tfBtn1h');
      if (b5) b5.className = `tf-btn ${activeTf === '5m' ? 'active' : ''}`;
      if (b1) b1.className = `tf-btn ${activeTf === '1h' ? 'active' : ''}`;
    }
    updateTfButtons(selectedChartTf);

    function setChartTf(tf) {
      selectedChartTf = tf === '1h' ? '1h' : '5m';
      try { localStorage.setItem('savittrading_chart_tf', selectedChartTf); } catch (e) {}
      if (lastPayload) renderChartSeries(lastPayload);
      updateTfButtons(selectedChartTf);
      updateCountdown();
    }

    function toDisplayPoints(pts) {
      // Shift unix seconds by +7h strictly for Cambodia (ICT, UTC+7) chart axis display.
      const offsetSec = 7 * 3600;
      return (pts || []).map(p => ({ ...p, time: p.time + offsetSec }));
    }

    function formatCambodiaTime(utcText) {
      const m = String(utcText || '').match(/(\\d{4})-(\\d{2})-(\\d{2}) (\\d{2}):(\\d{2})/);
      if (!m) return utcText;
      const d = new Date(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5]));
      d.setUTCHours(d.getUTCHours() + 7);
      const p = n => String(n).padStart(2, '0');
      return `${d.getUTCFullYear()}-${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())} ${p(d.getUTCHours())}:${p(d.getUTCMinutes())} ICT (UTC+7)`;
    }

    function renderChartSeries(data) {
      const hasM5 = data.m5_chart && Array.isArray(data.m5_chart.candles) && data.m5_chart.candles.length > 0;
      const useM5 = selectedChartTf === '5m' && hasM5;
      const activeTf = useM5 ? '5m' : data.timeframe;
      const src = useM5 ? data.m5_chart : data;

      tfMinutes = parseTimeframeMinutes(activeTf);
      updateTfButtons(useM5 ? '5m' : '1h');
      document.getElementById('symLabel').textContent = useM5
        ? `XAU/USD (5m • ICT • H1 AI)`
        : `XAU/USD (${data.timeframe} • ICT)`;
      document.getElementById('sigCount').textContent = `${(src.markers || []).length} signals`;

      candleSeries.setData(toDisplayPoints(src.candles));
      candleSeries.setMarkers(toDisplayPoints(src.markers));
      emaFastSeries.setData(toDisplayPoints(src.ema_fast));
      emaSlowSeries.setData(toDisplayPoints(src.ema_slow));

      const lastBar = (src.candles || [])[(src.candles || []).length - 1];
      if (lastBar) {
        document.getElementById('ohlcText').innerHTML =
          `<b>O</b>${lastBar.open.toFixed(2)} <b>H</b>${lastBar.high.toFixed(2)} <b>L</b>${lastBar.low.toFixed(2)} <b>C</b>${lastBar.close.toFixed(2)}`;
      }
      if (selectedChartTf === '5m' && !hasM5) {
        showToast('No live/cached 5m bars yet — showing 1h chart.');
      }
    }

    function applyTheme(theme) {
      const isDark = theme === 'dark';
      document.documentElement.setAttribute('data-theme', isDark ? 'dark' : 'light');
      const btn = document.getElementById('themeToggle');
      if (btn) btn.textContent = isDark ? 'Light' : 'Dark';

      chart.applyOptions({
        layout: {
          background: { type: 'solid', color: isDark ? '#111827' : '#ffffff' },
          textColor: isDark ? '#94a3b8' : '#475569',
        },
        grid: {
          vertLines: { color: isDark ? '#1e293b' : '#f1f5f9' },
          horzLines: { color: isDark ? '#1e293b' : '#f1f5f9' },
        },
        crosshair: {
          vertLine: {
            color: isDark ? '#64748b' : '#94a3b8',
            labelBackgroundColor: isDark ? '#334155' : '#0f172a',
          },
          horzLine: {
            color: isDark ? '#64748b' : '#94a3b8',
            labelBackgroundColor: isDark ? '#334155' : '#0f172a',
          },
        },
        timeScale: { borderColor: isDark ? '#1f2937' : '#e2e8f0' },
        rightPriceScale: { borderColor: isDark ? '#1f2937' : '#e2e8f0' },
      });

      emaFastSeries.applyOptions({ color: isDark ? '#38bdf8' : '#2563eb' });
      emaSlowSeries.applyOptions({ color: isDark ? '#fbbf24' : '#d97706' });
      try { localStorage.setItem('savittrading_theme', isDark ? 'dark' : 'light'); } catch (e) {}
    }

    function toggleTheme() {
      const cur = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
      applyTheme(cur === 'dark' ? 'light' : 'dark');
    }

    let savedTheme = 'light';
    try { savedTheme = localStorage.getItem('savittrading_theme') || 'light'; } catch (e) {}
    applyTheme(savedTheme);

    function parseTimeframeMinutes(tf) {
      const s = String(tf || '1h').trim().toLowerCase();
      const num = parseInt(s, 10);
      if (Number.isNaN(num) || num <= 0) return 60;
      if (s.endsWith('h')) return num * 60;
      if (s.endsWith('d')) return num * 1440;
      return num;
    }

    function showToast(msg) {
      const el = document.getElementById('toast');
      el.textContent = msg;
      el.classList.add('show');
      setTimeout(() => el.classList.remove('show'), 1600);
    }

    function updateCountdown() {
      const now = new Date();
      const totalSec = tfMinutes * 60;
      const utcSec = now.getUTCHours() * 3600 + now.getUTCMinutes() * 60 + now.getUTCSeconds();
      const rem = totalSec - (utcSec % totalSec);
      const h = Math.floor(rem / 3600);
      const m = String(Math.floor((rem % 3600) / 60)).padStart(2, '0');
      const s = String(rem % 60).padStart(2, '0');
      const tfLabel = tfMinutes >= 60 ? `${tfMinutes / 60}h` : `${tfMinutes}m`;
      document.getElementById('countdownPill').textContent =
        h > 0 ? `Next ${tfLabel} close: ${h}:${m}:${s}` : `Next ${tfLabel} close: ${m}:${s}`;
    }

    chart.subscribeCrosshairMove(param => {
      if (!param || !param.time || !param.seriesData) return;
      const bar = param.seriesData.get(candleSeries);
      if (bar) {
        document.getElementById('ohlcText').innerHTML =
          `<b>O</b>${bar.open.toFixed(2)} <b>H</b>${bar.high.toFixed(2)} <b>L</b>${bar.low.toFixed(2)} <b>C</b>${bar.close.toFixed(2)}`;
      }
    });

    function clearPriceLines() {
      priceLines.forEach(l => candleSeries.removePriceLine(l));
      priceLines = [];
    }

    async function loadPrediction() {
      const symbol = encodeURIComponent(document.getElementById('symbol').value || 'GC=F');
      const balance = document.getElementById('balance').value || 1000;
      const riskPct = document.getElementById('riskPct').value || 0.5;
      const thresholdPct = document.getElementById('thresholdPct').value || 58;

      try {
        const res = await fetch(
          `/api/predict?symbol=${symbol}&balance=${balance}&risk_pct=${riskPct}&threshold_pct=${thresholdPct}&refresh=true`
        );
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'API error');
        lastPayload = data;

        document.getElementById('statusText').textContent = `${data.source} • ${formatCambodiaTime(data.last_candle)}`;
        document.getElementById('liveDot').className = data.source.startsWith('live') ? 'dot' : 'dot paused';

        const sessEl = document.getElementById('sessionPill');
        sessEl.textContent = data.in_session ? `London/NY Active (14:00–03:00 ICT)` : `Off-Session (14:00–03:00 ICT)`;
        sessEl.className = `pill ${data.in_session ? 'active' : 'off'}`;

        renderChartSeries(data);
        updateCountdown();
        clearPriceLines();

        const p = data.prediction;
        const banner = document.getElementById('signalBanner');
        banner.className = `action-banner ${p.decision}`;
        document.getElementById('decisionText').textContent = p.action_label;
        document.getElementById('decisionSub').textContent = p.action_sub;
        document.getElementById('confVal').textContent = `${p.confidence}%`;

        const planTag = document.getElementById('planTag');
        planTag.textContent = p.is_actionable ? `ACTIVE ${p.decision} ORDER` : `REF (${p.lean_side}) — NOT ACTIVE`;
        planTag.className = `plan-tag ${p.is_actionable ? 'live' : 'ref'}`;

        document.getElementById('closeVal').textContent = `$${p.close.toFixed(2)}`;
        const chgEl = document.getElementById('chgVal');
        const sign = data.change_pct >= 0 ? '+' : '';
        chgEl.textContent = `${sign}${data.change_pct.toFixed(3)}%`;
        chgEl.className = `chg ${data.change_pct >= 0 ? 'pos' : 'neg'}`;
        const sq = data.spot_quote;
        document.getElementById('rsiBadge').textContent = sq
          ? `Bid ${sq.bid.toFixed(2)} • Ask ${sq.ask.toFixed(2)} (Spd $${sq.spread.toFixed(2)})`
          : `RSI (14): ${p.rsi}`;

        const h1El = document.getElementById('h1Val');
        h1El.textContent = p.h1_trend;
        h1El.className = `r-val ${p.h1_trend === 'BULLISH' ? 'bull' : (p.h1_trend === 'BEARISH' ? 'bear' : '')}`;

        const h4El = document.getElementById('h4Val');
        h4El.textContent = p.h4_trend;
        h4El.className = `r-val ${p.h4_trend === 'BULLISH' ? 'bull' : (p.h4_trend === 'BEARISH' ? 'bear' : '')}`;

        document.getElementById('pdVal').textContent = `${p.pd_range_pos_pct}%`;
        document.getElementById('atrVal').textContent = `$${p.atr.toFixed(2)}`;

        document.getElementById('entryVal').textContent = `$${p.entry.toFixed(2)}`;
        document.getElementById('slVal').textContent = `$${p.stop_loss.toFixed(2)}`;
        document.getElementById('tpVal').textContent = `$${p.take_profit.toFixed(2)}`;
        document.getElementById('slSub').textContent = `-$${p.sl_distance.toFixed(2)} (-$${p.risk_amount})`;
        document.getElementById('tpSub').textContent = `+$${p.tp_distance.toFixed(2)} (+$${p.potential_profit})`;
        document.getElementById('rrTag').textContent = `${p.risk_reward} R:R`;
        document.getElementById('sizeVal').textContent = `${p.position_size} oz`;
        document.getElementById('atrRatioVal').textContent = `${p.atr_ratio}x avg`;

        const lineStyle = p.is_actionable ? 0 : 2;
        const prefix = p.is_actionable ? '' : 'REF ';
        priceLines.push(candleSeries.createPriceLine({
          price: p.entry, color: '#2563eb', lineWidth: 1.8, lineStyle, axisLabelVisible: true, title: `${prefix}ENTRY`
        }));
        priceLines.push(candleSeries.createPriceLine({
          price: p.stop_loss, color: '#f23645', lineWidth: 1.8, lineStyle: 2, axisLabelVisible: true, title: `${prefix}SL`
        }));
        priceLines.push(candleSeries.createPriceLine({
          price: p.take_profit, color: '#089981', lineWidth: 1.8, lineStyle: 2, axisLabelVisible: true, title: `${prefix}TP`
        }));

        const colors = { BUY: '#089981', HOLD: '#d97706', SELL: '#f23645' };
        document.getElementById('probsBox').innerHTML = ['BUY', 'HOLD', 'SELL'].map(k => {
          const val = p.probabilities[k] ?? 0;
          return `<div class="p-card">
            <div style="color:var(--muted); font-size:10px; font-weight:700;">${k}</div>
            <strong style="font-size:15px; color:var(--text);">${val}%</strong>
            <div class="p-bar"><div style="width:${val}%; background:${colors[k]};"></div></div>
          </div>`;
        }).join('');

        document.getElementById('reasonsList').innerHTML = p.reasons.map(r => `<li>${r}</li>`).join('');
        const rg = data.risk_guard || {};
        const guardTag = document.getElementById('guardTag');
        const guardText = document.getElementById('guardText');
        if (guardTag && guardText) {
          const ok = rg.allowed !== false;
          guardTag.textContent = ok ? 'CLEAR' : 'BLOCKED';
          guardTag.className = `plan-tag ${ok ? 'live' : 'ref'}`;
          guardText.textContent = ok
            ? 'Spread, news-volatility, session, and daily loss checks passed.'
            : (rg.blockers || ['Trade blocked by safety guard.']).join(' • ');
        }
        const m5 = data.m5_entry || {};
        const m5Tag = document.getElementById('m5Tag');
        const m5Reason = document.getElementById('m5Reason');
        if (m5Tag && m5Reason) {
          const st = m5.status || 'NO_DATA';
          m5Tag.textContent = st === 'READY' ? `READY (${m5.trigger})` : st.replace('_', ' ');
          m5Tag.className = `plan-tag ${st === 'READY' ? 'live' : 'ref'}`;
          m5Reason.textContent = m5.reason || 'M5 data unavailable.';
        }
        const ds = data.train_dataset ? ` • Trained on ${data.train_dataset}` : '';
        document.getElementById('modelFoot').textContent = `${data.model_type}${ds} • Session ${data.session_window}`;
      } catch (err) {
        document.getElementById('statusText').textContent = `Error: ${err.message}`;
        document.getElementById('liveDot').className = 'dot paused';
      }
    }

    function copyValue(field) {
      if (!lastPayload) return;
      const p = lastPayload.prediction;
      const map = { entry: p.entry, sl: p.stop_loss, tp: p.take_profit };
      navigator.clipboard.writeText(String(map[field].toFixed(2)));
      showToast(`Copied ${field.toUpperCase()}: $${map[field].toFixed(2)}`);
    }

    function copyFullPlan() {
      if (!lastPayload) return;
      const p = lastPayload.prediction;
      const text = `XAU/USD (${lastPayload.timeframe}) | ${p.action_label} (${p.confidence}%)\nEntry: ${p.entry.toFixed(2)}\nSL: ${p.stop_loss.toFixed(2)}\nTP: ${p.take_profit.toFixed(2)}\nR:R: ${p.risk_reward} | Size: ${p.position_size} oz | Risk: $${p.risk_amount}`;
      navigator.clipboard.writeText(text);
      showToast('Copied Full Trade Plan!');
    }

    async function sendTestAlert() {
      try {
        const res = await fetch('/api/test-alert', { method: 'POST' });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Failed');
        showToast('Telegram test alert sent!');
      } catch (err) {
        showToast(`Telegram error: ${err.message}`);
      }
    }

    const ro = new ResizeObserver(() => {
      chart.applyOptions({ width: wrap.clientWidth, height: wrap.clientHeight });
    });
    ro.observe(wrap);

    loadPrediction();
    updateCountdown();
    setInterval(updateCountdown, 1000);
    setInterval(() => {
      if (document.getElementById('autoRefresh').checked) loadPrediction();
    }, 30000);
  </script>
</body>
</html>"""
