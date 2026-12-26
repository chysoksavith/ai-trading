from pathlib import Path
import time
import pandas as pd


def fetch_gold_yfinance(
    symbol: str = "GC=F",
    timeframe: str = "5m",
    period: str = "60d",
    output_dir: str | Path = "data/raw",
) -> Path:
    """Download historical Gold (GC=F / XAUUSD=X) OHLCV candles via yfinance."""
    import yfinance as yf

    df = yf.download(
        tickers=symbol,
        period=period,
        interval=timeframe,
        auto_adjust=False,
        progress=False,
    )
    if df is None or df.empty:
        raise ValueError(
            f"No data returned by yfinance for symbol={symbol}, timeframe={timeframe}, period={period}."
        )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    df = df.reset_index()
    df.columns = [str(c).strip().lower() for c in df.columns]

    for time_col in ("datetime", "date", "index"):
        if time_col in df.columns and "timestamp" not in df.columns:
            df = df.rename(columns={time_col: "timestamp"})

    required = ["timestamp", "open", "high", "low", "close", "volume"]
    for col in required:
        if col not in df.columns:
            if col == "volume":
                df["volume"] = 0.0
            else:
                raise ValueError(f"Missing expected column '{col}' in downloaded data.")

    df = df[required].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_symbol = symbol.replace("=", "_").replace("/", "_")
    out_path = out_dir / f"yfinance_{safe_symbol}_{timeframe}.csv"
    df.to_csv(out_path, index=False)
    return out_path


def fetch_crypto_ohlcv(
    symbol: str = "PAXG/USDT",
    timeframe: str = "5m",
    limit: int = 1000,
    exchange_id: str = "binance",
    output_dir: str | Path = "data/raw",
    days: int | None = None,
) -> Path:
    """Download historical OHLCV candles from an exchange via CCXT (supports multi-month pagination)."""
    import ccxt

    exchange_class = getattr(ccxt, exchange_id)
    exchange = exchange_class({"enableRateLimit": True})

    if days is not None and days > 0:
        since_ms = exchange.milliseconds() - (days * 24 * 60 * 60 * 1000)
        all_rows = []
        while True:
            batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=1000)
            if not batch:
                break
            all_rows.extend(batch)
            last_ts = batch[-1][0]
            if last_ts <= since_ms or len(batch) < 1000:
                break
            since_ms = last_ts + 1
            time.sleep(exchange.rateLimit / 1000.0)
        ohlcv = all_rows
    else:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)

    df = pd.DataFrame(
        ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_symbol = symbol.replace("/", "_")
    out_path = out_dir / f"{exchange_id}_{safe_symbol}_{timeframe}.csv"
    df.to_csv(out_path, index=False)
    return out_path


def load_ohlcv_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load an OHLCV CSV or JSONL (yfinance, MT5, or TradingView export) with normalized columns."""
    path = Path(csv_path)
    if path.suffix.lower() == ".jsonl":
        df = pd.read_json(path, lines=True)
    else:
        df = pd.read_csv(path)
    df.columns = [str(c).strip().lower().lstrip("<").rstrip(">") for c in df.columns]

    if "date" in df.columns and "time" in df.columns and "timestamp" not in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["date"].astype(str) + " " + df["time"].astype(str), utc=True, errors="coerce"
        )
    else:
        for col in ("timestamp", "datetime", "date", "time"):
            if col in df.columns:
                df["timestamp"] = pd.to_datetime(df[col], utc=True, errors="coerce")
                break

    if "volume" not in df.columns:
        for vol_col in ("tickvol", "vol", "tick_volume"):
            if vol_col in df.columns:
                df["volume"] = df[vol_col]
                break
        else:
            df["volume"] = 0.0

    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"])
    if "timestamp" in df.columns and df["timestamp"].notna().any():
        df = (
            df.dropna(subset=["timestamp"])
            .drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
        )
    return df.reset_index(drop=True)


_TIMEFRAME_RULES = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1D",
}


def resample_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resample OHLCV DataFrame upward to target timeframe (e.g. 5m -> 15m) if coarser."""
    rule = _TIMEFRAME_RULES.get(timeframe.lower())
    if rule is None or "timestamp" not in df.columns or len(df) < 2:
        return df

    target_td = pd.Timedelta(rule)
    diffs = df["timestamp"].diff().dropna()
    current_td = diffs.mode().iloc[0] if not diffs.empty else target_td
    if current_td >= target_td:
        return df

    resampled = (
        df.set_index("timestamp")
        .resample(rule, label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    return resampled
