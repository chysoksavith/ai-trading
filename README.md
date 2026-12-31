# XAU/USD AI Trading System

An AI-powered Gold (`XAU/USD`) trading research, ML candle prediction, backtesting, and live trade-plan system with a **Next.js + shadcn/ui** trading terminal and a **Python FastAPI** ML backend.

## Project Structure

```text
ai-trading/
├── apps/
│   ├── frontend/                 # Next.js 16 (TypeScript, pnpm, shadcn/ui, Lightweight Charts)
│   │   ├── src/
│   │   │   ├── app/              # App Router pages & Light/Dark theme styles
│   │   │   ├── components/
│   │   │   │   ├── trading/      # Chart, Header, Trade Plan, Overview & Journal
│   │   │   │   └── ui/           # shadcn/ui primitives
│   │   │   ├── lib/              # Typed FastAPI client & utilities
│   │   │   └── types/            # TypeScript API contracts
│   │   ├── next.config.ts        # Proxies /api/* to FastAPI backend
│   │   └── package.json
│   └── backend/                  # Python ML Engine & FastAPI server
│       ├── configs/
│       │   └── config.yaml       # Symbols, timeframes, risk rules, training settings
│       ├── scripts/              # Dataset builders, walk-forward, CLI & MT5 EA bridge
│       ├── src/
│       │   ├── api/app.py        # FastAPI endpoints (/api/predict, /api/quote, /api/mt5/*, /api/journal)
│       │   ├── backtest/         # Path-dependent SL/TP backtester
│       │   ├── data/             # Market data fetchers (yfinance, MT5, spot quotes)
│       │   ├── features/         # Leakage-free indicators & Triple-Barrier labels
│       │   ├── models/           # ML training & inference pipeline
│       │   ├── strategy/         # Risk sizing, M5 confirmation, safety guards, signals
│       │   └── utils/            # Config loader & Telegram alerts
│       ├── tests/                # Pytest verification suite
│       └── requirements.txt
├── data/                         # Datasets & trade journal (gitignored)
├── models/saved/                 # Trained model artifacts (.joblib)
├── pyproject.toml                # Pytest configuration
└── .env.example                  # Environment variables template
```

## Quick Start

### 1. Backend Setup (Python / FastAPI)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r apps/backend/requirements.txt
cp .env.example .env
```

Run the FastAPI backend on port `8000`:
```bash
PYTHONPATH=apps/backend .venv/bin/uvicorn src.api.app:app --reload --port 8000
```

### 2. Frontend Setup (Next.js / pnpm)
```bash
cd apps/frontend
pnpm install
pnpm dev
```

Open `http://localhost:3000` to view the XAU/USD Trading Terminal.

### 3. Tests & Verification
```bash
# Backend unit & pipeline tests
.venv/bin/python -m pytest -q

# Frontend production build & TypeScript check
cd apps/frontend && pnpm build
```
