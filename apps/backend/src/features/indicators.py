import numpy as np
import pandas as pd


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50.0)


def _compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    high_low = high - low
    high_close = (high - close.shift()).abs()
    low_close = (low - close.shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _add_mtf_features(df: pd.DataFrame, rule: str, prefix: str) -> pd.DataFrame:
    """Resample OHLC to higher timeframe, compute EMA(50) slope/diff, ATR%, RSI,
    and merge back onto M5 using .shift(1) on the higher timeframe so there is zero lookahead."""
    cols = [f"{prefix}_ema50_diff", f"{prefix}_ema50_slope", f"{prefix}_rsi", f"{prefix}_atr_pct"]
    if "timestamp" not in df.columns or df["timestamp"].isna().all():
        df[f"{prefix}_ema50_diff"] = 0.0
        df[f"{prefix}_ema50_slope"] = 0.0
        df[f"{prefix}_rsi"] = 50.0
        df[f"{prefix}_atr_pct"] = (df["atr"] / df["close"]).fillna(0.0)
        return df

    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    work = pd.DataFrame(
        {
            "timestamp": ts,
            "open": df["open"].to_numpy(),
            "high": df["high"].to_numpy(),
            "low": df["low"].to_numpy(),
            "close": df["close"].to_numpy(),
        }
    ).dropna(subset=["timestamp"]).sort_values("timestamp")

    if work.empty:
        df[f"{prefix}_ema50_diff"] = 0.0
        df[f"{prefix}_ema50_slope"] = 0.0
        df[f"{prefix}_rsi"] = 50.0
        df[f"{prefix}_atr_pct"] = (df["atr"] / df["close"]).fillna(0.0)
        return df

    htf = (
        work.set_index("timestamp")
        .resample(rule, label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna(subset=["close"])
    )

    if len(htf) < 3:
        df[f"{prefix}_ema50_diff"] = 0.0
        df[f"{prefix}_ema50_slope"] = 0.0
        df[f"{prefix}_rsi"] = 50.0
        df[f"{prefix}_atr_pct"] = (df["atr"] / df["close"]).fillna(0.0)
        return df

    ema50 = htf["close"].ewm(span=50, adjust=False).mean()
    htf_feats = pd.DataFrame(index=htf.index)
    htf_feats[f"{prefix}_ema50_diff"] = (htf["close"] - ema50) / htf["close"]
    htf_feats[f"{prefix}_ema50_slope"] = ema50.pct_change(3).fillna(0.0)
    htf_feats[f"{prefix}_rsi"] = _compute_rsi(htf["close"], period=14)
    htf_atr = _compute_atr(htf["high"], htf["low"], htf["close"], period=14)
    htf_feats[f"{prefix}_atr_pct"] = (htf_atr / htf["close"]).bfill().fillna(0.0)

    # Shift by 1 completed HTF bar so M5 bars inside period T only see period T-1 (zero leakage)
    htf_feats = htf_feats.shift(1).reset_index()

    left = pd.DataFrame({"_row_id": np.arange(len(df)), "timestamp": ts}).sort_values("timestamp")
    merged = pd.merge_asof(
        left,
        htf_feats.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
    ).sort_values("_row_id")

    df[f"{prefix}_ema50_diff"] = merged[f"{prefix}_ema50_diff"].fillna(0.0).to_numpy()
    df[f"{prefix}_ema50_slope"] = merged[f"{prefix}_ema50_slope"].fillna(0.0).to_numpy()
    df[f"{prefix}_rsi"] = merged[f"{prefix}_rsi"].fillna(50.0).to_numpy()
    fallback_atr_pct = (df["atr"] / df["close"]).fillna(0.0).to_numpy()
    htf_atr_vals = merged[f"{prefix}_atr_pct"].to_numpy()
    df[f"{prefix}_atr_pct"] = np.where(np.isnan(htf_atr_vals), fallback_atr_pct, htf_atr_vals)
    return df


def _add_gold_liquidity_levels(df: pd.DataFrame) -> pd.DataFrame:
    """Add leakage-free Previous Day High/Low (PDH/PDL) and Asian Session High/Low distances."""
    n = len(df)
    if "timestamp" not in df.columns or df["timestamp"].isna().all() or n < 5:
        df["dist_pdh"] = 0.0
        df["dist_pdl"] = 0.0
        df["pd_range_pos"] = 0.5
        df["dist_asian_high"] = 0.0
        df["dist_asian_low"] = 0.0
        return df

    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    work = pd.DataFrame(
        {
            "_row_id": np.arange(n),
            "timestamp": ts,
            "high": df["high"].to_numpy(),
            "low": df["low"].to_numpy(),
            "close": df["close"].to_numpy(),
        }
    ).dropna(subset=["timestamp"]).sort_values("timestamp")

    # 1. Previous Day High / Low (shifted by 1 full UTC day -> zero lookahead)
    daily = (
        work.set_index("timestamp")
        .resample("1D", label="left", closed="left")
        .agg({"high": "max", "low": "min"})
        .dropna(subset=["high", "low"])
    )
    if len(daily) >= 2:
        daily_prev = daily.shift(1).rename(columns={"high": "pdh", "low": "pdl"}).reset_index()
        m_day = pd.merge_asof(
            work[["_row_id", "timestamp", "close"]],
            daily_prev.sort_values("timestamp"),
            on="timestamp",
            direction="backward",
        ).sort_values("_row_id")
        pdh = m_day["pdh"].to_numpy()
        pdl = m_day["pdl"].to_numpy()
        close_arr = df["close"].to_numpy()
        atr_safe = np.where((df["atr"].to_numpy() > 0) & ~np.isnan(df["atr"].to_numpy()), df["atr"].to_numpy(), close_arr * 0.002)
        df["dist_pdh"] = np.where(np.isnan(pdh), 0.0, np.clip((close_arr - pdh) / atr_safe, -10.0, 10.0))
        df["dist_pdl"] = np.where(np.isnan(pdl), 0.0, np.clip((close_arr - pdl) / atr_safe, -10.0, 10.0))
        pd_span = np.where((pdh - pdl) > 0, pdh - pdl, np.nan)
        df["pd_range_pos"] = np.where(np.isnan(pd_span), 0.5, np.clip((close_arr - pdl) / pd_span, -1.0, 2.0))
    else:
        df["dist_pdh"] = 0.0
        df["dist_pdl"] = 0.0
        df["pd_range_pos"] = 0.5

    # 2. Asian Session [00:00, 07:00) UTC High/Low — available only from 07:00 UTC onward (zero lookahead)
    asian_bars = work[work["timestamp"].dt.hour < 7].copy()
    if not asian_bars.empty:
        asian_bars["session_end"] = asian_bars["timestamp"].dt.floor("D") + pd.Timedelta(hours=7)
        asian_lvl = (
            asian_bars.groupby("session_end", as_index=False)
            .agg(asian_high=("high", "max"), asian_low=("low", "min"))
            .sort_values("session_end")
        )
        m_asian = pd.merge_asof(
            work[["_row_id", "timestamp"]],
            asian_lvl,
            left_on="timestamp",
            right_on="session_end",
            direction="backward",
        ).sort_values("_row_id")
        ah = m_asian["asian_high"].to_numpy()
        al = m_asian["asian_low"].to_numpy()
        close_arr = df["close"].to_numpy()
        atr_safe = np.where((df["atr"].to_numpy() > 0) & ~np.isnan(df["atr"].to_numpy()), df["atr"].to_numpy(), close_arr * 0.002)
        df["dist_asian_high"] = np.where(np.isnan(ah), 0.0, np.clip((close_arr - ah) / atr_safe, -10.0, 10.0))
        df["dist_asian_low"] = np.where(np.isnan(al), 0.0, np.clip((close_arr - al) / atr_safe, -10.0, 10.0))
    else:
        df["dist_asian_high"] = 0.0
        df["dist_asian_low"] = 0.0

    return df


def is_in_session(
    timestamps: pd.Series,
    start_hour_utc: int = 7,
    end_hour_utc: int = 20,
) -> pd.Series:
    """Return boolean mask for timestamps inside the active UTC trading session [start, end)."""
    ts = pd.to_datetime(timestamps, utc=True, errors="coerce")
    hours = ts.dt.hour
    return (hours >= start_hour_utc) & (hours < end_hour_utc)


def add_indicators(
    df: pd.DataFrame,
    ema_fast: int = 20,
    ema_slow: int = 50,
    rsi_period: int = 14,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Compute leakage-free technical, MTF (H1/H4), candle-structure, and session features for XAU/USD."""
    df = df.copy()

    # Trend EMAs (including 200-bar trend proxy)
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
    df["rsi"] = _compute_rsi(df["close"], period=rsi_period)
    df["rsi_slope"] = df["rsi"].diff(3).fillna(0.0)

    # ATR & volatility ratio (used for Stop Loss & Take Profit)
    df["atr"] = _compute_atr(df["high"], df["low"], df["close"], period=atr_period)
    df["atr_pct"] = (df["atr"] / df["close"]).fillna(0.0)
    atr_ma = df["atr"].rolling(50).mean().replace(0, np.nan)
    df["atr_ratio"] = (df["atr"] / atr_ma).fillna(1.0)

    # Momentum returns
    df["return_1"] = df["close"].pct_change(1)
    df["return_5"] = df["close"].pct_change(5)

    # Candle structure (wick & body ratios for Gold liquidity sweeps)
    df["body_pct"] = (df["close"] - df["open"]) / df["close"]
    df["upper_wick_pct"] = (df["high"] - df[["open", "close"]].max(axis=1)) / df["close"]
    df["lower_wick_pct"] = (df[["open", "close"]].min(axis=1) - df["low"]) / df["close"]
    df["wick_imbalance"] = df["lower_wick_pct"] - df["upper_wick_pct"]

    prev_body = (df["close"].shift(1) - df["open"].shift(1)).abs().replace(0, np.nan)
    df["engulf_score"] = ((df["close"] - df["open"]) / prev_body).clip(-3.0, 3.0).fillna(0.0)
    df["mom_accel"] = (df["return_1"] - df["return_1"].shift(1)).fillna(0.0)

    bb_width_ma = df["bb_width"].rolling(50).mean().replace(0, np.nan)
    df["bb_squeeze"] = (df["bb_width"] / bb_width_ma).fillna(1.0)

    # Break-of-structure & 20-bar liquidity sweeps (strictly using prior 20 bars via .shift(1))
    prev20_high = df["high"].rolling(20).max().shift(1)
    prev20_low = df["low"].rolling(20).min().shift(1)
    atr_safe = df["atr"].replace(0, np.nan)
    df["dist_roll20_high"] = ((df["close"] - prev20_high) / atr_safe).clip(-10.0, 10.0).fillna(0.0)
    df["dist_roll20_low"] = ((df["close"] - prev20_low) / atr_safe).clip(-10.0, 10.0).fillna(0.0)
    df["sweep_high"] = ((df["high"] > prev20_high) & (df["close"] < prev20_high)).astype(float).fillna(0.0)
    df["sweep_low"] = ((df["low"] < prev20_low) & (df["close"] > prev20_low)).astype(float).fillna(0.0)

    # Spot XAU/USD volume safety: fall back to 1.0 when volume is 0 or NaN
    if "volume" in df.columns:
        vol_ma = df["volume"].rolling(20).mean().replace(0, np.nan)
        df["vol_ratio"] = (df["volume"] / vol_ma).fillna(1.0)
    else:
        df["vol_ratio"] = 1.0

    # Trading session & calendar features (Asian / London / NY)
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        hour = ts.dt.hour.fillna(0) + ts.dt.minute.fillna(0) / 60.0
        df["hour_of_day"] = ts.dt.hour.fillna(0).astype(float)
        df["day_of_week"] = ts.dt.day_of_week.fillna(0).astype(float)
        df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    else:
        df["hour_of_day"] = 0.0
        df["day_of_week"] = 0.0
        df["hour_sin"] = 0.0
        df["hour_cos"] = 1.0

    # Higher-timeframe (H1 & H4) leakage-free context features (.shift(1) on HTF)
    df = _add_mtf_features(df, rule="1h", prefix="h1")
    df = _add_mtf_features(df, rule="4h", prefix="h4")

    # Gold liquidity levels: Previous Day High/Low & Asian Session High/Low (zero lookahead)
    df = _add_gold_liquidity_levels(df)

    return df


def add_triple_barrier_labels(
    df: pd.DataFrame,
    lookahead_bars: int = 24,
    atr_sl_multiplier: float = 1.5,
    min_risk_reward: float = 2.0,
) -> pd.DataFrame:
    """Label each bar using path-dependent Triple-Barrier outcomes:
    target:      1=BUY win, -1=SELL win, 0=HOLD (3-class)
    target_buy:  1 if Long TP hit before Long SL within lookahead_bars else 0
    target_sell: 1 if Short TP hit before Short SL within lookahead_bars else 0
    """
    df = df.dropna(subset=["atr", "ema_diff", "return_5"]).reset_index(drop=True)
    n = len(df)
    targets = np.zeros(n, dtype=int)
    target_buy = np.zeros(n, dtype=int)
    target_sell = np.zeros(n, dtype=int)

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

        if buy_win:
            target_buy[i] = 1
        if sell_win:
            target_sell[i] = 1

        if buy_win and not sell_win:
            targets[i] = 1
        elif sell_win and not buy_win:
            targets[i] = -1

    df = df.iloc[: n - lookahead_bars].copy()
    df["target"] = targets[: n - lookahead_bars]
    df["target_buy"] = target_buy[: n - lookahead_bars]
    df["target_sell"] = target_sell[: n - lookahead_bars]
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
