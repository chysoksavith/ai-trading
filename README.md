# AI Trading System

An AI-powered trading research, training, backtesting, and signal generation project that identifies market setups, explains **why** to enter, and calculates **Entry, Stop Loss (SL), and Take Profit (TP)** levels.

## Project Structure

```text
ai-trading/
├── configs/
│   └── config.yaml             # Symbols, timeframes, risk rules (SL/TP, R:R), training settings
├── data/
│   ├── raw/                    # Raw downloaded OHLCV datasets (CSV / Parquet)
│   ├── processed/              # Cleaned data with technical indicators & labels
│   └── datasets/               # Train / validation / test splits
├── models/
│   └── saved/                  # Trained model artifacts (.joblib, .pt, etc.)
├── notebooks/                  # Jupyter notebooks for EDA & experiments
├── scripts/
│   └── download_dataset.py     # CLI script to download historical OHLCV data
├── src/
│   ├── data/
│   │   └── fetch_data.py       # Market data fetcher (Crypto via CCXT / Stocks via yfinance)
│   ├── features/
│   │   └── indicators.py       # Feature engineering (EMA, RSI, MACD, ATR, target labels)
│   ├── models/
│   │   └── train.py            # Baseline ML model training pipeline
│   ├── strategy/
│   │   ├── risk.py             # ATR/structure-based SL, TP, R:R, and position sizing
│   │   └── signal.py           # Trade plan generator (Entry, SL, TP, Reason)
│   ├── backtest/
│   │   └── engine.py           # Historical strategy backtester
│   └── utils/
│       └── config.py           # Config loader
├── tests/                      # Unit tests
├── .env.example                # API keys template
└── requirements.txt            # Python dependencies
```

## Quick Start

1. **Create a virtual environment & install dependencies**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Copy environment variables**
   ```bash
   cp .env.example .env
   ```

3. **Get your first dataset**
   - Drop your own OHLCV CSV into `data/raw/`, **or**
   - Download historical crypto data automatically:
     ```bash
     python scripts/download_dataset.py --symbol BTC/USDT --timeframe 1h --limit 1000
     ```

4. **Train a baseline model**
   ```bash
   python -m src.models.train
   ```

## Recommended Workflow
1. **Collect Dataset** -> `data/raw/`
2. **Engineer Features & Labels** -> `src/features/indicators.py`
3. **Train & Evaluate Model** -> `src/models/train.py`
4. **Apply Risk Management (SL/TP)** -> `src/strategy/risk.py`
5. **Backtest Before Going Live** -> `src/backtest/engine.py`
