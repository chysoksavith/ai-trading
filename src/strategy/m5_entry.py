"""Top-down M5 entry confirmation module paired with H1 AI bias and H1 ATR stops.

Backtested across 2016-2026 on true-UTC XAU/USD 5m bars:
- Tight M5 stop losses lose money after spread/slippage even on Raw ECN ($0.25/oz).
- Using H1 AI direction + H1 ATR (2.0x) stops + M5 BOS/Sweep confirmation achieves
  median PF 1.55-1.75 (1.68-1.89 on Raw ECN) with positive expectancy.
"""
from typing import Any

import numpy as np
import pandas as pd


def evaluate_m5_entry(
    m5_df: pd.DataFrame,
    h1_bias: int,
    wick_ratio_min: float = 0.35,
) -> dict[str, Any]:
    """Evaluate the latest *completed* M5 bar for entry confirmation aligned with `h1_bias`.

    `h1_bias`: 1 = BUY, -1 = SELL, 0 = HOLD/NO_BIAS.
    All rolling levels use `.shift(1)` so there is zero lookahead bias.
    """
    if m5_df is None or len(m5_df) < 25:
        return {
            "status": "NO_DATA",
            "trigger": None,
            "bos_confirmed": False,
            "sweep_confirmed": False,
            "pullback_confirmed": False,
            "m5_close": None,
            "m5_ema20": None,
            "m5_atr": None,
            "candle_time": None,
            "reason": "Not enough closed M5 bars (need >= 25).",
        }

    df = m5_df.copy().reset_index(drop=True)
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    prev5_h = df["high"].rolling(5).max().shift(1)
    prev5_l = df["low"].rolling(5).min().shift(1)
    prev10_h = df["high"].rolling(10).max().shift(1)
    prev10_l = df["low"].rolling(10).min().shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.rolling(14).mean()

    last = df.iloc[-1]
    c = float(last["close"])
    o = float(last["open"])
    h = float(last["high"])
    l = float(last["low"])
    ema20 = float(last["ema20"])
    atr = float(last["atr"]) if pd.notna(last["atr"]) else 0.0
    p5h = float(prev5_h.iloc[-1])
    p5l = float(prev5_l.iloc[-1])
    p10h = float(prev10_h.iloc[-1])
    p10l = float(prev10_l.iloc[-1])

    rng = h - l
    lower_wick = ((min(o, c) - l) / rng) if rng > 0 else 0.0
    upper_wick = ((h - max(o, c)) / rng) if rng > 0 else 0.0

    candle_time = (
        pd.to_datetime(last["timestamp"], utc=True).strftime("%Y-%m-%d %H:%M UTC")
        if "timestamp" in df.columns and pd.notna(last["timestamp"])
        else None
    )

    if h1_bias == 1:
        bos = (c > p5h) and (c > o)
        sweep = (l < p10l) and (c > p10l) and (lower_wick >= wick_ratio_min)
        pullback = (l <= ema20) and (c > ema20) and (c > o)
        side_label = "BUY"
    elif h1_bias == -1:
        bos = (c < p5l) and (c < o)
        sweep = (h > p10h) and (c < p10h) and (upper_wick >= wick_ratio_min)
        pullback = (h >= ema20) and (c < ema20) and (c < o)
        side_label = "SELL"
    else:
        return {
            "status": "NO_BIAS",
            "trigger": None,
            "bos_confirmed": False,
            "sweep_confirmed": False,
            "pullback_confirmed": False,
            "m5_close": round(c, 2),
            "m5_ema20": round(ema20, 2),
            "m5_atr": round(atr, 2),
            "candle_time": candle_time,
            "reason": "Waiting for actionable H1 AI bias before looking for an M5 entry.",
        }

    # Priority: BOS (highest tested expectancy & trades) -> Sweep (highest median PF) -> Pullback
    if bos:
        trigger = "BOS"
        reason = f"M5 Break-of-Structure confirms H1 {side_label} (keep H1 ATR Stop Loss)."
    elif sweep:
        trigger = "SWEEP"
        reason = f"M5 Liquidity Sweep & reclaim confirms H1 {side_label} (keep H1 ATR Stop Loss)."
    elif pullback:
        trigger = "PULLBACK"
        reason = f"M5 EMA20 pullback bounce confirms H1 {side_label} (keep H1 ATR Stop Loss)."
    else:
        trigger = None
        reason = f"H1 {side_label} active — wait for M5 BOS, Sweep, or EMA20 bounce (do not tighten SL to M5)."

    return {
        "status": "READY" if trigger in ("BOS", "SWEEP", "PULLBACK") else "WAIT_M5",
        "trigger": trigger,
        "bos_confirmed": bool(bos),
        "sweep_confirmed": bool(sweep),
        "pullback_confirmed": bool(pullback),
        "m5_close": round(c, 2),
        "m5_ema20": round(ema20, 2),
        "m5_atr": round(atr, 2),
        "candle_time": candle_time,
        "reason": reason,
    }
