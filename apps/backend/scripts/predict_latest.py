import argparse
import sys
from pathlib import Path

import joblib

# Allow running directly as: python scripts/predict_latest.py
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data.fetch_data import (
    drop_incomplete_candle,
    fetch_gold_yfinance,
    load_ohlcv_csv,
    resample_ohlcv,
)
from src.features.indicators import add_indicators, is_in_session
from src.models.train import predict_bundle_signals
from src.strategy.m5_entry import evaluate_m5_entry
from src.strategy.risk_guard import check_gold_market_hours, evaluate_risk_guards, summarize_journal_risk
from src.strategy.signal import generate_signal
from src.utils.alerts import send_trade_alert
from src.utils.config import load_config


def main() -> None:
    cfg = load_config()
    market_cfg = cfg["market"]
    feat_cfg = cfg["features"]
    risk_cfg = dict(cfg["risk"])

    parser = argparse.ArgumentParser(description="Predict latest XAU/USD candle setup with SL & TP")
    parser.add_argument("--csv", default=None, help="Optional path to local XAUUSD CSV")
    parser.add_argument("--refresh", action="store_true", help="Download latest candles via yfinance first")
    parser.add_argument("--alert", action="store_true", help="Send Telegram group alert if BUY/SELL signal triggers")
    parser.add_argument("--account-type", choices=["standard", "cent"], default=None, help="Override MT5 account type")
    parser.add_argument("--balance", type=float, default=None, help="Override account balance in USD")
    args = parser.parse_args()

    if args.account_type:
        risk_cfg["account_type"] = args.account_type
    if args.balance is not None and args.balance > 0:
        risk_cfg["account_balance"] = args.balance

    model_name = cfg["paths"].get("model_name", "savittrading")
    model_path = Path(cfg["paths"]["models_dir"]) / f"{model_name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run: .venv/bin/python -m src.models.train")

    bundle = joblib.load(model_path)
    feature_cols = bundle["feature_cols"]
    raw_dir = Path(cfg["paths"]["raw_dir"])

    if args.refresh or args.csv is None:
        mt5_h1 = raw_dir / f"mt5_XAUUSD_{market_cfg['timeframe']}.csv"
        safe_symbol = market_cfg["symbol"].replace("=", "_").replace("/", "_")
        matching = sorted(raw_dir.glob(f"*{safe_symbol}*.csv"))
        configured = cfg.get("paths", {}).get("train_dataset")
        if mt5_h1.exists() and not args.csv:
            csv_path = mt5_h1
        elif args.refresh:
            csv_path = fetch_gold_yfinance(
                symbol=market_cfg["symbol"],
                timeframe=market_cfg["timeframe"],
                period="60d",
                output_dir=raw_dir,
            )
        elif matching:
            csv_path = matching[0]
        elif configured and Path(configured).exists():
            csv_path = Path(configured)
        elif list(raw_dir.glob("*.csv")):
            csv_path = sorted(raw_dir.glob("*.csv"))[0]
        else:
            csv_path = fetch_gold_yfinance(
                symbol=market_cfg["symbol"],
                timeframe=market_cfg["timeframe"],
                period="60d",
                output_dir=raw_dir,
            )
    else:
        csv_path = Path(args.csv)

    df = resample_ohlcv(load_ohlcv_csv(csv_path), market_cfg["timeframe"])
    if args.refresh:
        df = drop_incomplete_candle(df, market_cfg["timeframe"])
    df = add_indicators(
        df,
        ema_fast=feat_cfg["ema_fast"],
        ema_slow=feat_cfg["ema_slow"],
        rsi_period=feat_cfg["rsi_period"],
        atr_period=feat_cfg["atr_period"],
    ).dropna(subset=feature_cols)

    threshold = float(risk_cfg.get("confidence_threshold", 0.58))
    session_cfg = bundle.get("session") or cfg.get("session")
    latest_df = df.iloc[[-1]].reset_index(drop=True)
    latest_row = latest_df.iloc[0]
    sigs, p_buy, p_sell, _ = predict_bundle_signals(
        bundle, latest_df, threshold=threshold, session_cfg=session_cfg
    )
    pred_class = int(sigs[0])
    pred_prob = (
        float(p_buy[0])
        if pred_class == 1
        else (float(p_sell[0]) if pred_class == -1 else max(float(p_buy[0]), float(p_sell[0])))
    )

    m5_df = None
    m5_check = None
    mt5_m5 = raw_dir / "mt5_XAUUSD_5m.csv"
    if mt5_m5.exists():
        m5_df = load_ohlcv_csv(mt5_m5, source_tz="UTC")
    elif args.refresh:
        try:
            m5_path = fetch_gold_yfinance(
                symbol=market_cfg["symbol"],
                timeframe="5m",
                period="5d",
                output_dir=raw_dir,
            )
            m5_df = drop_incomplete_candle(load_ohlcv_csv(m5_path), "5m")
        except Exception:
            m5_df = None

    entry_price = float(m5_df.iloc[-1]["close"]) if (m5_df is not None and not m5_df.empty) else float(latest_row["close"])
    signal = generate_signal(
        latest_row=latest_row,
        predicted_class=pred_class,
        class_probability=pred_prob,
        threshold=threshold,
        risk_cfg=risk_cfg,
        entry_price=entry_price,
    )

    ts = latest_row.get("timestamp", "latest")
    print(f"\n=== XAU/USD ({market_cfg['timeframe']}) Candle Prediction @ {ts} ===")
    print(f"H1 Close: {latest_row['close']:.2f} | Entry Anchor: {entry_price:.2f} | H1 ATR: {latest_row['atr']:.2f}")
    if signal is None:
        label_name = {1: "BUY", -1: "SELL", 0: "HOLD"}.get(pred_class, "HOLD")
        print(f"Decision: HOLD (top class={label_name} at {pred_prob * 100:.1f}%, threshold={threshold * 100:.1f}%)")
        return

    in_sess = bool(
        is_in_session(
            latest_df["timestamp"],
            start_hour_utc=int(session_cfg.get("start_hour_utc", 7)),
            end_hour_utc=int(session_cfg.get("end_hour_utc", 20)),
        ).iloc[0]
    ) if session_cfg and session_cfg.get("enabled", True) else True
    is_closed, close_reason = check_gold_market_hours() if args.refresh else (False, None)
    j_risk = summarize_journal_risk()
    drift_atr = abs(entry_price - float(latest_row["close"])) / float(latest_row["atr"]) if float(latest_row["atr"]) > 0 else 0.0
    rg = evaluate_risk_guards(
        atr_ratio=float(latest_row.get("atr_ratio", 1.0)),
        max_atr_ratio=float(risk_cfg.get("max_atr_ratio", 2.5)),
        in_session=in_sess,
        daily_loss_pct=float(j_risk["daily_loss_pct"]),
        max_daily_loss_pct=float(risk_cfg.get("max_daily_loss_pct", 1.0)),
        consecutive_losses=int(j_risk["consecutive_losses"]),
        max_consecutive_losses=int(risk_cfg.get("max_consecutive_losses", 3)),
        is_weekend_closed=is_closed,
        market_close_reason=close_reason,
        is_size_valid=bool(signal["is_size_valid"]),
        min_lot_warning=signal["min_lot_warning"],
        entry_drift_atr=drift_atr,
        max_entry_drift_atr=float(risk_cfg.get("max_m5_entry_drift_atr", 1.0)),
    )

    m5_check = evaluate_m5_entry(
        m5_df,
        h1_bias=pred_class if rg["allowed"] else 0,
        allowed_triggers=tuple(risk_cfg.get("m5_allowed_triggers", ["BOS", "SWEEP", "PULLBACK"])),
        h1_close=float(latest_row["close"]),
        h1_atr=float(latest_row["atr"]),
        blocked_reason=rg["blockers"][0] if not rg["allowed"] else None,
    )

    print(f"H1 Signal:  {signal['side']} ({signal['confidence']}% confidence)")
    print(f"Entry:      {signal['entry']:.2f}")
    print(f"Stop Loss:  {signal['stop_loss']:.2f}")
    print(f"Take Profit:{signal['take_profit']:.2f}")
    print(f"R:R:        {signal['risk_reward']}")
    print(f"MT5 Volume: {signal['mt5_lots']:.2f} lots ({signal['account_type']}, {signal['effective_oz']} oz, actual risk ${signal['actual_risk_amount']:.2f} / {signal['actual_risk_pct']}%)")
    print(f"Risk Guard: {rg['status']}" + (f" -> {' | '.join(rg['blockers'])}" if not rg["allowed"] else ""))
    print(f"M5 Entry:   {m5_check['status']} ({m5_check['trigger'] or 'wait'}) — {m5_check['reason']}")
    print("Reasons:")
    for r in signal["reasons"]:
        print(f"  - {r}")

    require_m5 = bool(risk_cfg.get("require_m5_confirmation", True))
    can_alert = rg["allowed"] and (m5_check["status"] == "READY" if require_m5 else True)
    if args.alert:
        if not can_alert:
            print("Telegram Alert: SKIPPED (waiting for Risk Guard CLEAR and M5 READY)")
        else:
            alert_sig = dict(signal)
            alert_sig["m5_trigger"] = m5_check.get("trigger")
            ok, status = send_trade_alert(
                signal=alert_sig,
                timeframe="5m/1h" if require_m5 else market_cfg["timeframe"],
                candle_time=str(m5_check.get("candle_time") or ts),
                symbol_label="XAU/USD",
                deduplicate=False,
            )
            print(f"Telegram Alert: {'SENT' if ok else f'FAILED ({status})'}")


if __name__ == "__main__":
    main()
