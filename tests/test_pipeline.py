from pathlib import Path
import numpy as np
import pandas as pd

from src.api.app import dashboard, predict_latest
from src.backtest.engine import run_sl_tp_backtest
from src.features.indicators import add_indicators, add_triple_barrier_labels
from src.models.train import resolve_train_dataset
from src.strategy.risk import build_trade_plan
from src.strategy.signal import generate_signal
from src.utils.config import load_config


def _make_synthetic_ohlcv(n: int = 160, zero_volume: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    close = 2650.0 + np.cumsum(rng.normal(0.1, 3.5, size=n))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + rng.uniform(1.0, 5.0, size=n)
    low = np.minimum(open_, close) - rng.uniform(1.0, 5.0, size=n)
    volume = np.zeros(n) if zero_volume else rng.uniform(100, 1000, size=n)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC"),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def test_config_loads():
    cfg = load_config("configs/config.yaml")
    for section in ("market", "paths", "features", "risk"):
        assert section in cfg
    assert cfg["market"]["timeframe"] == "5m"
    assert cfg["paths"]["train_dataset"] == "data/raw/XAUUSD2020.csv"


def test_resolve_train_dataset_uses_single_configured_file(tmp_path: Path):
    f1 = tmp_path / "XAUUSD_1m.csv"
    f2 = tmp_path / "XAUUSD2020.csv"
    f1.write_text("timestamp,open,high,low,close,volume\n")
    f2.write_text("timestamp,open,high,low,close,volume\n")

    cfg = {
        "market": {"timeframe": "5m"},
        "paths": {"raw_dir": str(tmp_path), "train_dataset": str(f2)},
    }
    assert resolve_train_dataset(cfg) == f2
    assert resolve_train_dataset(cfg, csv_path=f1) == f1


def test_indicators_and_triple_barrier_zero_volume_safe():
    df = _make_synthetic_ohlcv(160, zero_volume=True)
    feat_df = add_indicators(df)
    assert (feat_df["vol_ratio"] == 1.0).all()

    labeled_df = add_triple_barrier_labels(feat_df, lookahead_bars=12)
    assert len(labeled_df) > 50
    assert set(labeled_df["target"].unique()).issubset({-1, 0, 1})


def test_trade_plan_buy_and_sell():
    buy_plan = build_trade_plan(
        side="BUY", entry=2650.0, atr=10.0, atr_sl_multiplier=1.5, min_risk_reward=2.0
    )
    assert buy_plan.stop_loss < buy_plan.entry < buy_plan.take_profit
    assert buy_plan.stop_loss == 2635.0
    assert buy_plan.take_profit == 2680.0

    sell_plan = build_trade_plan(
        side="SELL", entry=2650.0, atr=10.0, atr_sl_multiplier=1.5, min_risk_reward=2.0
    )
    assert sell_plan.take_profit < sell_plan.entry < sell_plan.stop_loss
    assert sell_plan.stop_loss == 2665.0
    assert sell_plan.take_profit == 2620.0


def test_generate_signal_buy_sell_and_threshold():
    df = add_indicators(_make_synthetic_ohlcv(80))
    latest = df.dropna().iloc[-1]

    assert generate_signal(latest, predicted_class=1, class_probability=0.3, threshold=0.45) is None
    assert generate_signal(latest, predicted_class=0, class_probability=0.9, threshold=0.45) is None

    buy_sig = generate_signal(latest, predicted_class=1, class_probability=0.65, threshold=0.45)
    assert buy_sig is not None and buy_sig["side"] == "BUY"
    assert buy_sig["stop_loss"] < buy_sig["entry"] < buy_sig["take_profit"]

    sell_sig = generate_signal(latest, predicted_class=-1, class_probability=0.65, threshold=0.45)
    assert sell_sig is not None and sell_sig["side"] == "SELL"
    assert sell_sig["take_profit"] < sell_sig["entry"] < sell_sig["stop_loss"]


def test_sl_tp_backtest_runs():
    df = add_indicators(_make_synthetic_ohlcv(120)).dropna().reset_index(drop=True)
    signals = pd.Series([1 if i % 15 == 0 else (-1 if i % 15 == 7 else 0) for i in range(len(df))])
    res = run_sl_tp_backtest(df, signals, initial_balance=1000.0, spread=0.30)
    assert res["total_trades"] > 0
    assert "profit_factor" in res
    assert "max_drawdown_pct" in res


def test_dashboard_and_predict_endpoint():
    html = dashboard()
    assert "savittrading" in html
    assert "PAXG-USD" in html

    payload = predict_latest(symbol="GC=F", balance=1000.0, risk_pct=1.0, threshold_pct=45.0, refresh=False)
    assert payload["model_name"] == "savittrading"
    assert payload["symbol"] == "GC=F"
    assert len(payload["candles"]) > 0
    assert len(payload["ema_fast"]) == len(payload["candles"])
    assert isinstance(payload["markers"], list)
    pred = payload["prediction"]
    assert pred["decision"] in {"BUY", "SELL", "HOLD"}
    assert {"entry", "stop_loss", "take_profit", "sl_distance", "tp_distance", "potential_profit", "probabilities"}.issubset(pred.keys())
