from pathlib import Path
import numpy as np
import pandas as pd

from src.api.app import dashboard, predict_latest
from src.backtest.engine import run_sl_tp_backtest
from src.features.indicators import add_indicators, add_triple_barrier_labels, is_in_session
from src.models.train import FEATURE_COLS, resolve_train_dataset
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
    assert cfg["market"]["timeframe"] == "1h"
    assert cfg["paths"]["train_dataset"] == "data/processed/xauusd_5m_utc.csv"
    assert cfg["paths"]["train_dataset_tz"] == "UTC"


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
    for col in FEATURE_COLS:
        assert col in feat_df.columns

    labeled_df = add_triple_barrier_labels(feat_df, lookahead_bars=12)
    assert len(labeled_df) > 50
    assert set(labeled_df["target"].unique()).issubset({-1, 0, 1})
    assert set(labeled_df["target_buy"].unique()).issubset({0, 1})
    assert set(labeled_df["target_sell"].unique()).issubset({0, 1})


def test_session_filter_london_ny():
    ts = pd.Series(pd.to_datetime([
        "2026-01-05 03:00:00Z",  # Asian -> False
        "2026-01-05 07:00:00Z",  # London open -> True
        "2026-01-05 14:30:00Z",  # London/NY overlap -> True
        "2026-01-05 20:00:00Z",  # After NY -> False
    ]))
    mask = is_in_session(ts, start_hour_utc=7, end_hour_utc=20).tolist()
    assert mask == [False, True, True, False]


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


def test_directional_blend_and_h4_trend_filter():
    from src.models.train import predict_bundle_signals

    df = add_indicators(_make_synthetic_ohlcv(100)).dropna().reset_index(drop=True)
    # Force alternating H4 trend states to verify filter behavior
    df["h4_ema50_diff"] = np.where(np.arange(len(df)) % 2 == 0, 0.01, -0.01)

    class _ConstProbModel:
        def __init__(self, p: float):
            self.p = p

        def predict_proba(self, X):
            return np.column_stack([np.full(len(X), 1.0 - self.p), np.full(len(X), self.p)])

    bundle = {
        "model_type": "directional_blend",
        "models_dir": {"m1": _ConstProbModel(0.60), "m2": _ConstProbModel(0.56)},
        "feature_cols": FEATURE_COLS,
        "h4_trend_filter": True,
    }
    sigs, p_buy, p_sell, _ = predict_bundle_signals(bundle, df, threshold=0.52)
    assert np.allclose(p_buy, 0.58)
    assert np.allclose(p_sell, 0.42)
    # BUY allowed only on even bars (h4_ema50_diff > 0), blocked to HOLD on odd bars
    assert (sigs[0::2] == 1).all()
    assert (sigs[1::2] == 0).all()


def test_dashboard_and_predict_endpoint():
    html = dashboard()
    assert "savittrading" in html
    assert "XAU/USD" in html
    assert "PAXG-USD" not in html

    payload = predict_latest(symbol="GC=F", balance=1000.0, risk_pct=0.5, threshold_pct=48.0, refresh=False)
    assert payload["model_name"] == "savittrading"
    assert payload["symbol"] == "GC=F"
    assert len(payload["candles"]) > 0
    assert len(payload["ema_fast"]) == len(payload["candles"])
    assert isinstance(payload["markers"], list)
    pred = payload["prediction"]
    assert pred["decision"] in {"BUY", "SELL", "HOLD"}
    assert "action_label" in pred
    assert pred["h1_trend"] in {"BULLISH", "BEARISH", "NEUTRAL"}
    assert pred["h4_trend"] in {"BULLISH", "BEARISH", "NEUTRAL"}
    assert isinstance(payload["in_session"], bool)
    assert "m5_entry" in payload and payload["m5_entry"]["status"] in {"READY", "WAIT_M5", "NO_BIAS", "NO_DATA"}
    assert "m5_chart" in payload
    assert "risk_guard" in payload and isinstance(payload["risk_guard"]["allowed"], bool)
    assert "tfBtn5m" in html and "tfBtn1h" in html
    assert {"entry", "stop_loss", "take_profit", "sl_distance", "tp_distance", "potential_profit", "probabilities"}.issubset(pred.keys())


def test_telegram_alert_format_and_dedup(monkeypatch):
    from src.utils import alerts

    alerts._SENT_ALERT_KEYS.clear()
    sent_messages: list[str] = []

    def fake_send(text: str, timeout: int = 10):
        sent_messages.append(text)
        return True, "sent"

    monkeypatch.setattr(alerts, "send_telegram_message", fake_send)

    signal = {
        "side": "BUY",
        "confidence": 42.5,
        "entry": 3650.0,
        "stop_loss": 3644.0,
        "take_profit": 3662.0,
        "risk_reward": "1:2",
        "position_size": 0.8333,
        "risk_amount": 5.0,
        "reasons": ["Uptrend confirmed"],
    }
    ok1, st1 = alerts.send_trade_alert(signal, timeframe="5m", candle_time="2026-12-26 10:00 UTC")
    ok2, st2 = alerts.send_trade_alert(signal, timeframe="5m", candle_time="2026-12-26 10:00 UTC")

    assert ok1 is True and st1 == "sent"
    assert ok2 is False and st2 == "duplicate_candle"
    assert len(sent_messages) == 1
    assert "BUY SIGNAL — XAU/USD (5m)" in sent_messages[0]
    assert "Entry: $3650.00" in sent_messages[0]


def test_timezone_conversion_handles_dst_and_mislabeled_utc(tmp_path: Path):
    from src.data.fetch_data import load_ohlcv_csv

    csv_file = tmp_path / "mt5_sample.csv"
    csv_file.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2022-06-03 15:30:00+00:00,1850.0,1855.0,1849.0,1852.0,100\n"  # Summer EEST (UTC+3) -> 12:30 UTC
        "2022-11-04 14:30:00+00:00,1650.0,1655.0,1649.0,1652.0,100\n"  # EU/US DST gap EET (UTC+2) -> 12:30 UTC
        "2022-01-07 15:30:00+00:00,1790.0,1795.0,1789.0,1792.0,100\n"  # Winter EET (UTC+2) -> 13:30 UTC
    )
    df = load_ohlcv_csv(csv_file, source_tz="Europe/Helsinki")
    got = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M").tolist()
    assert got == [
        "2022-01-07 13:30",
        "2022-06-03 12:30",
        "2022-11-04 12:30",
    ]


def test_drop_incomplete_candle():
    from src.data.fetch_data import drop_incomplete_candle

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-12-24 12:00:00Z", "2026-12-24 13:00:00Z", "2026-12-24 14:00:00Z"]
            ),
            "open": [1, 2, 3],
            "high": [2, 3, 4],
            "low": [0, 1, 2],
            "close": [1.5, 2.5, 3.5],
            "volume": [10, 10, 10],
        }
    )
    # At 14:30 UTC the 14:00 1h candle is still forming -> dropped
    trimmed = drop_incomplete_candle(df, "1h", now_utc=pd.Timestamp("2026-12-24 14:30:00Z"))
    assert len(trimmed) == 2
    assert trimmed["timestamp"].iloc[-1] == pd.Timestamp("2026-12-24 13:00:00Z")

    # At 15:00 UTC the 14:00 1h candle has closed -> kept
    full = drop_incomplete_candle(df, "1h", now_utc=pd.Timestamp("2026-12-24 15:00:00Z"))
    assert len(full) == 3


def test_backtest_costs_and_gap_fill():
    # Entry at 2000, ATR=10, SL_mult=1.5 -> SL=1985. Next bar opens at 1975 (gaps through SL!).
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-01-01 10:00Z", "2026-01-01 11:00Z", "2026-01-01 12:00Z"]),
            "open": [2000.0, 1975.0, 1975.0],
            "high": [2002.0, 1978.0, 1978.0],
            "low": [1998.0, 1972.0, 1972.0],
            "close": [2000.0, 1976.0, 1976.0],
            "atr": [10.0, 10.0, 10.0],
            "spread_usd": [0.50, 0.50, 0.50],
        }
    )
    signals = pd.Series([1, 0, 0])
    res = run_sl_tp_backtest(
        df,
        signals,
        initial_balance=1000.0,
        risk_per_trade_pct=0.01,  # $10 risk, sl_dist=15 -> pos=0.6667 oz
        atr_sl_multiplier=1.5,
        min_risk_reward=2.0,
        lookahead_bars=4,
        spread=0.30,
        slippage=0.10,
        commission_per_oz=0.05,
        use_bar_spread=True,
        gap_fill=True,
    )
    # Gap fill loss: (1975 - 2000) * (10/15) = -16.67, minus costs (0.50+0.10+0.05)*(10/15) = -0.43 -> ~982.90
    assert res["gap_exits"] == 1
    assert res["total_costs"] > 0.40
    assert res["final_balance"] < 984.0
    assert res["expectancy_r"] < -1.5

    # Verify overnight swap unit handling across pandas datetime resolutions (us vs ns)
    df_swap = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-01-01 00:00Z", "2026-01-02 00:00Z"]),
            "open": [2000.0, 2000.0],
            "high": [2001.0, 2001.0],
            "low": [1999.0, 1999.0],
            "close": [2000.0, 2000.0],
            "atr": [10.0, 10.0],
        }
    )
    res_swap = run_sl_tp_backtest(
        df_swap,
        pd.Series([1, 0]),
        initial_balance=1000.0,
        risk_per_trade_pct=0.01,  # $10 risk, sl_dist=20 -> pos=0.5 oz
        atr_sl_multiplier=2.0,
        min_risk_reward=2.0,
        lookahead_bars=1,
        spread=0.0,
        swap_per_oz_per_day=1.0,  # 1 day * 0.5 oz * $1.00 = $0.50 swap
    )
    assert abs(res_swap["total_costs"] - 0.50) < 1e-6


def test_m5_entry_confirmation_zero_lookahead():
    from src.strategy.m5_entry import evaluate_m5_entry

    n = 30
    ts = pd.date_range("2026-12-24 12:00", periods=n, freq="5min", tz="UTC")
    base = np.full(n, 2650.0)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": base,
            "high": base + 1.0,
            "low": base - 1.0,
            "close": base + 0.2,
        }
    )

    # No H1 bias -> NO_BIAS
    r_none = evaluate_m5_entry(df, h1_bias=0)
    assert r_none["status"] == "NO_BIAS"

    # BOS BUY trigger: last candle closes above prior 5-bar high (2651.0)
    df_bos = df.copy()
    df_bos.loc[n - 1, ["open", "high", "low", "close"]] = [2650.5, 2654.0, 2650.2, 2653.5]
    r_bos = evaluate_m5_entry(df_bos, h1_bias=1)
    assert r_bos["status"] == "READY"
    assert r_bos["bos_confirmed"] is True
    assert r_bos["trigger"] == "BOS"

    # Liquidity sweep BUY trigger: dips below prior 10-bar low (2649.0), reclaims with long lower wick
    df_swp = df.copy()
    df_swp.loc[n - 1, ["open", "high", "low", "close"]] = [2650.0, 2650.5, 2647.0, 2650.1]
    r_swp = evaluate_m5_entry(df_swp, h1_bias=1)
    assert r_swp["status"] == "READY"
    assert r_swp["sweep_confirmed"] is True
    assert r_swp["trigger"] == "SWEEP"


def test_risk_guardrails_and_persistent_journal(tmp_path: Path):
    from src.strategy.risk_guard import (
        evaluate_risk_guards,
        load_recent_journal_events,
        log_signal_event,
        summarize_journal_risk,
    )

    ok = evaluate_risk_guards(spot_spread=0.35, atr_ratio=1.2, in_session=True, daily_loss_pct=0.0, consecutive_losses=0)
    assert ok["allowed"] is True and ok["status"] == "OK"

    blocked = evaluate_risk_guards(
        spot_spread=1.50,
        max_spread_usd=0.80,
        atr_ratio=3.2,
        max_atr_ratio=2.5,
        in_session=False,
        daily_loss_pct=1.2,
        max_daily_loss_pct=1.0,
        consecutive_losses=3,
        max_consecutive_losses=3,
        is_weekend_closed=True,
    )
    assert blocked["allowed"] is False and blocked["status"] == "BLOCKED"
    assert len(blocked["blockers"]) == 6

    jpath = tmp_path / "signals.jsonl"
    assert log_signal_event({"event_key": "k1", "side": "BUY", "outcome_pct": -0.5}, log_path=jpath) is True
    assert log_signal_event({"event_key": "k1", "side": "BUY", "outcome_pct": -0.5}, log_path=jpath) is False
    assert log_signal_event({"event_key": "k2", "side": "SELL", "outcome_pct": -0.6}, log_path=jpath) is True
    assert len(load_recent_journal_events(limit=10, log_path=jpath)) == 2
    stats = summarize_journal_risk(log_path=jpath)
    assert stats["daily_loss_pct"] == 1.1
    assert stats["consecutive_losses"] == 2
    assert stats["closed_trades"] == 2
