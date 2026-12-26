import numpy as np
import pandas as pd


def add_indicators(
    df: pd.DataFrame,
    ema_fast: int = 20,
    ema_slow: int = 50,
    rsi_period: int = 14,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Compute leakage-free technical, candle-structure, and session features for XAU/USD."""
    df = df.copy()

    # Trend EMAs (including 200-bar higher-timeframe trend proxy)
    df["ema_fast"] = df["close"].ewm(span=ema_fast, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=ema_slow, adjust=False).mean()
    df["ema_200"] = df["close"].ewm(span=200, adjust=False).mean()
    df["ema_diff"] = (df["ema_fast"] - df["ema_slow"]) / df["close"]
    df["ema_200_diff"] = (df["close"] - df["ema_200"]) / df["close"]

    # MACD histogram normalized by price
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = (macd - macd_signal) / df["close"]

    # Bollinger Bands (20, 2)
    bb_mid = df["close"].rolling(20).mean()
    bb_std = df["close"].rolling(20).std().replace(0, np.nan)
    df["bb_pos"] = ((df["close"] - bb_mid) / (2 * bb_std)).fillna(0.0)
    df["bb_width"] = ((4 * bb_std) / df["close"]).fillna(0.0)

    # RSI & RSI slope
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(rsi_period).mean()
    loss = (-delta.clip(upper=0)).rolling(rsi_period).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = (100 - (100 / (1 + rs))).fillna(50.0)
    df["rsi_slope"] = df["rsi"].diff(3).fillna(0.0)

    # ATR & volatility ratio (used for Stop Loss & Take Profit)
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr"] = tr.rolling(atr_period).mean()
    atr_ma = df["atr"].rolling(50).mean().replace(0, np.nan)
    df["atr_ratio"] = (df["atr"] / atr_ma).fillna(1.0)

    # Momentum returns
    df["return_1"] = df["close"].pct_change(1)
    df["return_5"] = df["close"].pct_change(5)

    # Candle structure (wick & body ratios for Gold liquidity sweeps)
    df["body_pct"] = (df["close"] - df["open"]) / df["close"]
    df["upper_wick_pct"] = (df["high"] - df[["open", "close"]].max(axis=1)) / df["close"]
    df["lower_wick_pct"] = (df[["open", "close"]].min(axis=1) - df["low"]) / df["close"]

    # Spot XAU/USD volume safety: fall back to 1.0 when volume is 0 or NaN
    if "volume" in df.columns:
        vol_ma = df["volume"].rolling(20).mean().replace(0, np.nan)
        df["vol_ratio"] = (df["volume"] / vol_ma).fillna(1.0)
    else:
        df["vol_ratio"] = 1.0

    # Trading session cyclical encoding (Asian / London / NY)
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        hour = ts.dt.hour.fillna(0) + ts.dt.minute.fillna(0) / 60.0
        df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    else:
        df["hour_sin"] = 0.0
        df["hour_cos"] = 1.0

    return df


def add_triple_barrier_labels(
    df: pd.DataFrame,
    lookahead_bars: int = 24,
    atr_sl_multiplier: float = 1.5,
    min_risk_reward: float = 2.0,
) -> pd.DataFrame:
    """Label each bar using path-dependent Triple-Barrier outcomes:
    1  = BUY TP hit before BUY SL (and before SELL TP)
    -1 = SELL TP hit before SELL SL
    0  = HOLD (neither barrier hit within lookahead_bars, or ambiguous same-bar touch)
    """
    df = df.dropna(subset=["atr", "ema_diff", "return_5"]).reset_index(drop=True)
    n = len(df)
    targets = np.zeros(n, dtype=int)

    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    atrs = df["atr"].to_numpy()

    for i in range(n - lookahead_bars):
        entry = closes[i]
        sl_dist = atrs[i] * atr_sl_multiplier
        if sl_dist <= 0 or np.isnan(sl_dist):
            continue
        tp_dist = sl_dist * min_risk_reward

        buy_tp = entry + tp_dist
        buy_sl = entry - sl_dist
        sell_tp = entry - tp_dist
        sell_sl = entry + sl_dist

        buy_done = False
        buy_win = False
        sell_done = False
        sell_win = False

        for j in range(i + 1, i + 1 + lookahead_bars):
            h = highs[j]
            l = lows[j]

            if not buy_done:
                hit_sl = l <= buy_sl
                hit_tp = h >= buy_tp
                if hit_sl and hit_tp:
                    buy_done = True
                elif hit_sl:
                    buy_done = True
                elif hit_tp:
                    buy_done = True
                    buy_win = True

            if not sell_done:
                hit_sl = h >= sell_sl
                hit_tp = l <= sell_tp
                if hit_sl and hit_tp:
                    sell_done = True
                elif hit_sl:
                    sell_done = True
                elif hit_tp:
                    sell_done = True
                    sell_win = True

            if buy_done and sell_done:
                break

        if buy_win and not sell_win:
            targets[i] = 1
        elif sell_win and not buy_win:
            targets[i] = -1

    df = df.iloc[: n - lookahead_bars].copy()
    df["target"] = targets[: n - lookahead_bars]
    return df.reset_index(drop=True)


def add_labels(
    df: pd.DataFrame,
    lookahead_bars: int = 24,
    atr_sl_multiplier: float = 1.5,
    min_risk_reward: float = 2.0,
) -> pd.DataFrame:
    """Alias for Triple-Barrier labeling."""
    return add_triple_barrier_labels(
        df,
        lookahead_bars=lookahead_bars,
        atr_sl_multiplier=atr_sl_multiplier,
        min_risk_reward=min_risk_reward,
    )
