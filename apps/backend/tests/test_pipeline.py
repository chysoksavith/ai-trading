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
    assert "http://localhost:3000" in html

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
    assert "m5_entry" in payload and payload["m5_entry"]["status"] in {"READY", "WAIT_M5", "NO_BIAS", "NO_DATA", "BLOCKED"}
    assert "m5_chart" in payload
    assert "risk_guard" in payload and isinstance(payload["risk_guard"]["allowed"], bool)
    assert {
        "entry",
        "stop_loss",
        "take_profit",
        "sl_distance",
        "tp_distance",
        "potential_profit",
        "probabilities",
        "mt5_lots",
        "effective_oz",
        "is_size_valid",
        "account_type",
        "entry_anchor",
    }.issubset(pred.keys())
    assert "journal_risk" in payload


def test_telegram_alert_format_and_dedup(monkeypatch, tmp_path: Path):
    from src.utils import alerts

    alerts._SENT_ALERT_KEYS.clear()
    monkeypatch.setattr(alerts, "_ALERT_STORE_PATH", tmp_path / "sent_alerts.json")
    sent_messages: list[str] = []

    def fake_send(text: str, timeout: int = 10):
        sent_messages.append(text)
        return True, "sent"

    monkeypatch.setattr(alerts, "send_telegram_message", fake_send)

    signal = {
        "side": "BUY",
        "confidence": 62.5,
        "entry": 3650.0,
        "stop_loss": 3610.0,
        "take_profit": 3730.0,
        "risk_reward": "1:2",
        "position_size": 0.125,
        "effective_oz": 0.12,
        "mt5_lots": 0.12,
        "account_type": "cent",
        "m5_trigger": "BOS",
        "risk_amount": 5.0,
        "actual_risk_amount": 4.8,
        "reasons": ["Uptrend confirmed"],
    }
    ok1, st1 = alerts.send_trade_alert(signal, timeframe="5m/1h", candle_time="2026-12-26 10:00 UTC")
    ok2, st2 = alerts.send_trade_alert(signal, timeframe="5m/1h", candle_time="2026-12-26 10:00 UTC")

    assert ok1 is True and st1 == "sent"
    assert ok2 is False and st2 == "duplicate_candle"
    assert len(sent_messages) == 1
    assert "BUY SIGNAL — XAU/USD (5m/1h) [M5 BOS]" in sent_messages[0]
    assert "Entry: $3650.00" in sent_messages[0]
    assert "MT5 Volume: 0.12 lots (CENT, 0.12 oz)" in sent_messages[0]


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


def test_mt5_lot_sizing_standard_vs_cent_and_min_lot_blocker():
    # $1,000 balance, 0.5% risk ($5), ATR=$20, 2x SL=$40 -> needs 0.125 oz
    std_small = build_trade_plan(
        side="BUY",
        entry=4000.0,
        atr=20.0,
        account_balance=1000.0,
        risk_per_trade_pct=0.005,
        atr_sl_multiplier=2.0,
        min_risk_reward=2.0,
        account_type="standard",
        contract_size_oz=100.0,
        min_lot=0.01,
        lot_step=0.01,
    )
    assert std_small.is_size_valid is False
    assert std_small.mt5_lots == 0.0
    assert std_small.min_lot_risk_amount == 40.0
    assert std_small.min_lot_risk_pct == 4.0
    assert std_small.min_lot_warning is not None and "Cent account" in std_small.min_lot_warning

    cent_small = build_trade_plan(
        side="BUY",
        entry=4000.0,
        atr=20.0,
        account_balance=1000.0,
        risk_per_trade_pct=0.005,
        atr_sl_multiplier=2.0,
        min_risk_reward=2.0,
        account_type="cent",
        contract_size_oz=100.0,
        min_lot=0.01,
        lot_step=0.01,
    )
    assert cent_small.is_size_valid is True
    assert cent_small.mt5_lots == 0.12  # strictly floored from 0.125 so risk never exceeds 0.5%
    assert cent_small.effective_oz == 0.12
    assert cent_small.actual_risk_amount == 4.8
    assert cent_small.actual_risk_pct == 0.48

    std_large = build_trade_plan(
        side="SELL",
        entry=4000.0,
        atr=20.0,
        account_balance=10000.0,
        risk_per_trade_pct=0.005,
        atr_sl_multiplier=2.0,
        min_risk_reward=2.0,
        account_type="standard",
        contract_size_oz=100.0,
        min_lot=0.01,
        lot_step=0.01,
    )
    assert std_large.is_size_valid is True
    assert std_large.mt5_lots == 0.01
    assert std_large.actual_risk_amount == 40.0
    assert std_large.actual_risk_pct == 0.4


def test_gold_market_hours_weekend_and_rollover():
    from src.strategy.risk_guard import check_gold_market_hours

    assert check_gold_market_hours(pd.Timestamp("2026-12-25 20:30:00Z"))[0] is False  # Fri before close
    assert check_gold_market_hours(pd.Timestamp("2026-12-25 20:50:00Z"))[0] is True   # Fri post-close protection
    assert check_gold_market_hours(pd.Timestamp("2026-12-26 12:00:00Z"))[0] is True   # Saturday
    assert check_gold_market_hours(pd.Timestamp("2026-12-27 21:55:00Z"))[0] is True   # Sunday pre-open
    assert check_gold_market_hours(pd.Timestamp("2026-12-27 22:10:00Z"))[0] is False  # Sunday open
    assert check_gold_market_hours(pd.Timestamp("2026-12-23 21:30:00Z"))[0] is True   # Wed rollover window
    assert check_gold_market_hours(pd.Timestamp("2026-12-23 14:00:00Z"))[0] is False  # Wed London/NY active


def test_mt5_deal_sync_and_live_guard_blockers(tmp_path: Path):
    from src.strategy.risk_guard import evaluate_risk_guards, summarize_journal_risk, sync_mt5_closed_deals

    jpath = tmp_path / "signals.jsonl"
    deals = [
        {"ticket": 1001, "close_time_utc": "2026-12-23 10:00:00Z", "profit_usd": -4.0, "side": "BUY"},
        {"ticket": 1002, "close_time_utc": "2026-12-23 12:00:00Z", "profit_usd": -4.0, "side": "SELL"},
        {"ticket": 1003, "close_time_utc": "2026-12-23 14:00:00Z", "profit_usd": -4.0, "side": "BUY"},
    ]
    assert sync_mt5_closed_deals(deals, account_balance=1000.0, log_path=jpath) == 3
    assert sync_mt5_closed_deals(deals, account_balance=1000.0, log_path=jpath) == 0  # deduped by ticket

    stats = summarize_journal_risk(log_path=jpath, today_utc="2026-12-23")
    assert stats["daily_loss_pct"] == 1.2
    assert stats["consecutive_losses"] == 3
    assert stats["closed_trades"] == 3

    rg = evaluate_risk_guards(
        spot_spread=0.30,
        atr_ratio=1.1,
        in_session=True,
        daily_loss_pct=stats["daily_loss_pct"],
        max_daily_loss_pct=1.0,
        consecutive_losses=stats["consecutive_losses"],
        max_consecutive_losses=3,
        is_size_valid=False,
        min_lot_warning="Below min lot",
        entry_drift_atr=1.4,
        max_entry_drift_atr=1.0,
    )
    assert rg["allowed"] is False
    assert len(rg["blockers"]) == 4


def test_mt5_bridge_ingest_auth_and_broker_state(monkeypatch, tmp_path: Path):
    from fastapi import HTTPException
    import pytest
    from src.api import app as api_app
    from src.strategy import risk_guard

    monkeypatch.setattr(risk_guard, "SIGNALS_LOG_PATH", tmp_path / "signals.jsonl")
    monkeypatch.setattr(api_app, "load_config", lambda: {"paths": {"raw_dir": str(tmp_path)}, "risk": {"account_balance": 1000.0}})
    monkeypatch.setenv("MT5_BRIDGE_API_KEY", "secret-token")

    payload = api_app.Mt5PushPayload(
        symbol="XAUUSD",
        timeframe="5m",
        bid=4000.10,
        ask=4000.40,
        digits=2,
        point=0.01,
        account_balance=100000.0,
        account_equity=100000.0,
        account_currency="USC",
        is_demo=True,
        contract_size=100.0,
        min_lot=0.01,
        lot_step=0.01,
        max_lot=50.0,
        closed_deals=[
            api_app.Mt5ClosedDealRow(
                ticket=5551,
                close_time_utc="2026-12-23 11:00:00Z",
                profit_usd=-500.0,
                volume_lots=0.12,
                side="BUY",
            )
        ],
        candles=[
            api_app.Mt5CandleRow(
                timestamp="2026-12-23 11:00:00Z",
                open=4000.0,
                high=4005.0,
                low=3998.0,
                close=4002.0,
                volume=120,
                spread_usd=0.30,
            )
        ],
    )

    with pytest.raises(HTTPException) as exc:
        api_app.ingest_mt5_candles(payload, x_api_key="wrong")
    assert exc.value.status_code == 401

    res = api_app.ingest_mt5_candles(payload, x_api_key="secret-token")
    assert res["ok"] is True
    assert res["synced_deals"] == 1
    assert (tmp_path / "mt5_XAUUSD_5m.csv").exists()
    assert api_app._MT5_BROKER_STATE["account_type"] == "cent"
    assert api_app._MT5_LIVE_QUOTE["spread"] == 0.30

    # Clean up module-level global state for subsequent tests
    api_app._MT5_LIVE_QUOTE = None
    api_app._MT5_BROKER_STATE = None


def test_m5_historical_triggers_and_mt5_signal_endpoint(monkeypatch):
    from src.api import app as api_app
    from src.strategy.m5_entry import evaluate_m5_entry, find_m5_historical_triggers

    # Build 60 M5 bars across 5 hours starting 10:00 UTC
    ts_m5 = pd.date_range("2026-12-23 10:00", periods=60, freq="5min", tz="UTC")
    base = np.full(60, 3650.0)
    m5_df = pd.DataFrame(
        {
            "timestamp": ts_m5,
            "open": base,
            "high": base + 1.0,
            "low": base - 1.0,
            "close": base + 0.1,
        }
    )
    # Bar 26 (12:10 UTC) and Bar 27 (12:15 UTC) both break above prev5 high -> only FIRST bar emitted for H1 11:00 window
    m5_df.loc[26, ["open", "high", "low", "close"]] = [3650.5, 3654.0, 3650.2, 3653.5]
    m5_df.loc[27, ["open", "high", "low", "close"]] = [3653.5, 3656.0, 3653.0, 3655.5]

    h1_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-12-23 10:00Z", "2026-12-23 11:00Z", "2026-12-23 12:00Z"]),
            "close": [3650.0, 3650.2, 3655.0],
            "atr": [12.0, 12.0, 12.0],
        }
    )
    # Signal fires on 11:00 H1 bar (closes at 12:00 UTC) -> eligible for M5 bars in [12:00, 13:00)
    events = find_m5_historical_triggers(
        m5_df=m5_df,
        h1_df=h1_df,
        h1_signals=np.array([0, 1, 0]),
        h1_p_buy=np.array([0.50, 0.62, 0.51]),
        h1_p_sell=np.array([0.50, 0.38, 0.49]),
        max_drift_atr=1.0,
    )
    assert len(events) == 1
    assert events[0]["side"] == "BUY"
    assert events[0]["trigger"] == "BOS"
    assert events[0]["time"] == int(ts_m5[26].timestamp())

    lvl_check = evaluate_m5_entry(m5_df, h1_bias=0)
    assert lvl_check["bos_buy_level"] is not None
    assert lvl_check["sweep_buy_level"] is not None

    # Verify compact /api/mt5/signal endpoint returns flat fields for MT5 EA overlay
    monkeypatch.delenv("MT5_BRIDGE_API_KEY", raising=False)
    orig_predict = api_app.predict_latest
    monkeypatch.setattr(
        api_app,
        "predict_latest",
        lambda **kwargs: orig_predict(**{**kwargs, "refresh": False}),
    )
    sig_payload = api_app.get_mt5_signal(balance=1000.0, risk_pct=0.5, threshold_pct=58.0, account_type="cent")
    for k in ("decision", "action_label", "m5_status", "m5_bos_level", "m5_sweep_level", "m5_ema20", "mt5_lots", "guard_status"):
        assert k in sig_payload

    html = dashboard()
    assert "savittrading" in html and "XAU/USD" in html

    monkeypatch.setattr(api_app, "_MT5_LIVE_QUOTE", {"bid": 3600.1, "ask": 3600.4, "mid": 3600.25, "spread": 0.3, "source": "mt5_broker", "_updated_ts": 9999999999.0})
    q_res = api_app.get_live_quote()
    assert q_res["ok"] is True and q_res["quote"]["mid"] == 3600.25
    api_app._MT5_LIVE_QUOTE = None
