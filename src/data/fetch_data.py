from pathlib import Path
import json
import time
from urllib import request as url_request
import pandas as pd


def fetch_spot_gold_quote(timeout: int = 5) -> dict | None:
    """Fetch live real-world spot XAU/USD quote (Swissquote Live5 BBO, fallback gold-api.com).

    Returns dict with keys: bid, ask, mid, spread, source; or None if unreachable.
    """
    # 1. Swissquote Bank public XAU/USD BBO feed (real institutional Bid/Ask/Spread)
    try:
        req = url_request.Request(
            "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/XAU/USD",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with url_request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        profiles = payload[0].get("spreadProfilePrices", []) if isinstance(payload, list) and payload else []
        if profiles:
            # Prefer tightest valid profile (elite -> prime -> premium -> first)
            chosen = next(
                (p for name in ("prime", "elite", "premium", "standard") for p in profiles if p.get("spreadProfile") == name),
                profiles[0],
            )
            bid = float(chosen["bid"])
            ask = float(chosen["ask"])
            if bid > 0 and ask >= bid:
                return {
                    "bid": round(bid, 2),
                    "ask": round(ask, 2),
                    "mid": round((bid + ask) / 2.0, 2),
                    "spread": round(ask - bid, 2),
                    "source": "swissquote_spot",
                }
    except Exception:
        pass

    # 2. Fallback: gold-api.com spot XAU price
    try:
        req = url_request.Request(
            "https://api.gold-api.com/price/XAU",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with url_request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        price = float(payload.get("price", 0.0))
        if price > 0:
            return {
                "bid": round(price, 2),
                "ask": round(price, 2),
                "mid": round(price, 2),
                "spread": 0.0,
                "source": "gold_api_spot",
            }
    except Exception:
        pass

    return None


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


def _parse_timestamps_to_utc(series: pd.Series, source_tz: str | None = None) -> pd.Series:
    """Parse timestamps and convert to UTC.

    If `source_tz` is set (e.g. 'Europe/Helsinki' for MT5 EET/EEST exports),
    timestamps are stripped of any mislabeled tz suffix, interpreted as local
    times in `source_tz`, and converted to true UTC.
    """
    if not source_tz or source_tz.upper() == "UTC":
        return pd.to_datetime(series, utc=True, errors="coerce")

    parsed = pd.to_datetime(series, utc=True, errors="coerce").dt.tz_localize(None)
    localized = parsed.dt.tz_localize(source_tz, ambiguous="NaT", nonexistent="shift_forward")
    return localized.dt.tz_convert("UTC")


def load_ohlcv_csv(csv_path: str | Path, source_tz: str | None = None) -> pd.DataFrame:
    """Load an OHLCV CSV or JSONL (yfinance, MT5, or TradingView export) with normalized UTC columns."""
    path = Path(csv_path)
    if path.suffix.lower() == ".jsonl":
        df = pd.read_json(path, lines=True)
    else:
        df = pd.read_csv(path)
    df.columns = [str(c).strip().lower().lstrip("<").rstrip(">") for c in df.columns]

    if "date" in df.columns and "time" in df.columns and "timestamp" not in df.columns:
        raw_ts = df["date"].astype(str) + " " + df["time"].astype(str)
        df["timestamp"] = _parse_timestamps_to_utc(raw_ts, source_tz=source_tz)
    else:
        for col in ("timestamp", "datetime", "date", "time"):
            if col in df.columns:
                df["timestamp"] = _parse_timestamps_to_utc(df[col], source_tz=source_tz)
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

    if "spread" in df.columns:
        df["spread"] = pd.to_numeric(df["spread"], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[df["high"] >= df["low"]]
    if "timestamp" in df.columns and df["timestamp"].notna().any():
        df = (
            df.dropna(subset=["timestamp"])
            .drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
        )
    return df.reset_index(drop=True)


def stitch_ohlcv_datasets(
    base_csv: str | Path,
    recent_csv: str | Path,
    output_csv: str | Path,
    base_tz: str = "Europe/Helsinki",
    recent_tz: str = "Europe/Helsinki",
    spread_point_value: float = 0.01,
) -> tuple[pd.DataFrame, dict]:
    """Stitch older and newer XAU/USD OHLCV CSVs into one deduplicated true-UTC file.

    Rows from `recent_csv` take priority on overlapping timestamps (e.g. XAUUSD2020.csv
    carries broker spread information and extends into 2026).
    """
    base_df = load_ohlcv_csv(base_csv, source_tz=base_tz)
    recent_df = load_ohlcv_csv(recent_csv, source_tz=recent_tz)

    keep_cols = ["timestamp", "open", "high", "low", "close", "volume"]
    base_out = base_df[keep_cols].copy()
    base_out["spread_usd"] = (
        base_df["spread"] * spread_point_value if "spread" in base_df.columns else pd.NA
    )
    base_out["source_rank"] = 0

    recent_out = recent_df[keep_cols].copy()
    recent_out["spread_usd"] = (
        recent_df["spread"] * spread_point_value if "spread" in recent_df.columns else pd.NA
    )
    recent_out["source_rank"] = 1

    # Check seam / overlap price agreement before merging
    overlap = base_out[["timestamp", "close"]].merge(
        recent_out[["timestamp", "close"]], on="timestamp", suffixes=("_base", "_recent")
    )
    overlap_stats = {
        "overlap_rows": int(len(overlap)),
        "overlap_median_abs_diff": float((overlap["close_base"] - overlap["close_recent"]).abs().median())
        if len(overlap)
        else 0.0,
        "overlap_max_abs_diff": float((overlap["close_base"] - overlap["close_recent"]).abs().max())
        if len(overlap)
        else 0.0,
    }

    combined = (
        pd.concat([base_out, recent_out], ignore_index=True)
        .sort_values(["timestamp", "source_rank"])
        .drop_duplicates(subset=["timestamp"], keep="last")
        .drop(columns=["source_rank"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    combined["spread_usd"] = pd.to_numeric(combined["spread_usd"], errors="coerce")

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)

    stats = {
        "base_rows": int(len(base_out)),
        "recent_rows": int(len(recent_out)),
        "stitched_rows": int(len(combined)),
        "start_utc": str(combined["timestamp"].min()),
        "end_utc": str(combined["timestamp"].max()),
        "output_path": str(out_path),
        **overlap_stats,
    }
    return combined, stats


_TIMEFRAME_RULES = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1D",
}


def drop_incomplete_candle(
    df: pd.DataFrame,
    timeframe: str,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Drop the trailing candle if its close time has not passed yet (prevents repainting)."""
    rule = _TIMEFRAME_RULES.get(timeframe.lower())
    if rule is None or df.empty or len(df) <= 1 or "timestamp" not in df.columns:
        return df

    ref_now = now_utc if now_utc is not None else pd.Timestamp.now(tz="UTC")
    if ref_now.tzinfo is None:
        ref_now = ref_now.tz_localize("UTC")
    last_ts = pd.to_datetime(df["timestamp"].iloc[-1], utc=True, errors="coerce")
    if pd.isna(last_ts):
        return df
    if last_ts + pd.Timedelta(rule) > ref_now:
        return df.iloc[:-1].reset_index(drop=True)
    return df


def resample_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resample OHLCV DataFrame upward to target timeframe (e.g. 5m -> 1h) if coarser."""
    rule = _TIMEFRAME_RULES.get(timeframe.lower())
    if rule is None or "timestamp" not in df.columns or len(df) < 2:
        return df

    target_td = pd.Timedelta(rule)
    diffs = df["timestamp"].diff().dropna()
    current_td = diffs.mode().iloc[0] if not diffs.empty else target_td
    if current_td >= target_td:
        return df

    agg_map: dict[str, str] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    if "spread_usd" in df.columns:
        agg_map["spread_usd"] = "mean"

    resampled = (
        df.set_index("timestamp")
        .resample(rule, label="left", closed="left")
        .agg(agg_map)
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    return resampled
