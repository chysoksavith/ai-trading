import argparse
import sys
from pathlib import Path

# Allow running directly as: python scripts/download_dataset.py
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data.fetch_data import fetch_crypto_ohlcv, fetch_gold_yfinance
from src.utils.config import load_config


def main() -> None:
    cfg = load_config()
    market_cfg = cfg["market"]

    parser = argparse.ArgumentParser(description="Download historical OHLCV dataset")
    parser.add_argument("--source", default=market_cfg.get("source", "yfinance"))
    parser.add_argument("--symbol", default=market_cfg["symbol"])
    parser.add_argument("--timeframe", default=market_cfg["timeframe"])
    parser.add_argument("--period", default=market_cfg.get("period", "60d"))
    parser.add_argument("--exchange", default=market_cfg.get("exchange", "binance"))
    parser.add_argument("--limit", type=int, default=market_cfg.get("limit", 1000))
    parser.add_argument("--days", type=int, default=None, help="Days of history for ccxt pagination (e.g. 120)")
    args = parser.parse_args()

    if args.source == "yfinance":
        out_path = fetch_gold_yfinance(
            symbol=args.symbol,
            timeframe=args.timeframe,
            period=args.period,
            output_dir=cfg["paths"]["raw_dir"],
        )
    else:
        out_path = fetch_crypto_ohlcv(
            symbol=args.symbol,
            timeframe=args.timeframe,
            limit=args.limit,
            exchange_id=args.exchange,
            output_dir=cfg["paths"]["raw_dir"],
            days=args.days,
        )
    print(f"Dataset saved to: {out_path}")


if __name__ == "__main__":
    main()
