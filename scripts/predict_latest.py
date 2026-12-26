import argparse
import sys
from pathlib import Path

import joblib

# Allow running directly as: python scripts/predict_latest.py
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data.fetch_data import fetch_gold_yfinance, load_ohlcv_csv
from src.features.indicators import add_indicators
from src.strategy.signal import generate_signal
from src.utils.config import load_config


def main() -> None:
    cfg = load_config()
    market_cfg = cfg["market"]
    feat_cfg = cfg["features"]
    risk_cfg = cfg["risk"]

    parser = argparse.ArgumentParser(description="Predict latest XAU/USD candle setup with SL & TP")
    parser.add_argument("--csv", default=None, help="Optional path to local XAUUSD CSV")
    parser.add_argument("--refresh", action="store_true", help="Download latest candles via yfinance first")
    args = parser.parse_args()

    model_name = cfg["paths"].get("model_name", "savittrading")
    model_path = Path(cfg["paths"]["models_dir"]) / f"{model_name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run: .venv/bin/python -m src.models.train")

    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    classes = bundle["classes"]

    if args.refresh or args.csv is None:
        raw_dir = Path(cfg["paths"]["raw_dir"])
        safe_symbol = market_cfg["symbol"].replace("=", "_").replace("/", "_")
        matching = sorted(raw_dir.glob(f"*{safe_symbol}*.csv"))
        configured = cfg.get("paths", {}).get("train_dataset")
        if args.refresh:
            csv_path = fetch_gold_yfinance(
                symbol=market_cfg["symbol"],
                timeframe=market_cfg["timeframe"],
                period="5d",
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
                period="5d",
                output_dir=raw_dir,
            )
    else:
        csv_path = Path(args.csv)

    df = load_ohlcv_csv(csv_path)
    df = add_indicators(
        df,
        ema_fast=feat_cfg["ema_fast"],
        ema_slow=feat_cfg["ema_slow"],
        rsi_period=feat_cfg["rsi_period"],
        atr_period=feat_cfg["atr_period"],
    ).dropna(subset=feature_cols)

    # Use the latest completed candle
    latest_row = df.iloc[-1]
    X_latest = df.iloc[[-1]][feature_cols]
    probs = model.predict_proba(X_latest)[0]
    best_idx = int(probs.argmax())
    pred_class = int(classes[best_idx])
    pred_prob = float(probs[best_idx])

    threshold = risk_cfg.get("confidence_threshold", 0.45)
    signal = generate_signal(
        latest_row=latest_row,
        predicted_class=pred_class,
        class_probability=pred_prob,
        threshold=threshold,
        risk_cfg=risk_cfg,
    )

    ts = latest_row.get("timestamp", "latest")
    print(f"\n=== XAU/USD ({market_cfg['timeframe']}) Candle Prediction @ {ts} ===")
    print(f"Close: {latest_row['close']:.2f} | ATR: {latest_row['atr']:.2f}")
    if signal is None:
        label_name = {1: "BUY", -1: "SELL", 0: "HOLD"}.get(pred_class, "HOLD")
        print(f"Decision: HOLD (top class={label_name} at {pred_prob * 100:.1f}%, threshold={threshold * 100:.1f}%)")
    else:
        print(f"Decision:   {signal['side']} ({signal['confidence']}% confidence)")
        print(f"Entry:      {signal['entry']:.2f}")
        print(f"Stop Loss:  {signal['stop_loss']:.2f}")
        print(f"Take Profit:{signal['take_profit']:.2f}")
        print(f"R:R:        {signal['risk_reward']}")
        print(f"Pos Size:   {signal['position_size']} oz (Risk: ${signal['risk_amount']})")
        print("Reasons:")
        for r in signal["reasons"]:
            print(f"  - {r}")


if __name__ == "__main__":
    main()
