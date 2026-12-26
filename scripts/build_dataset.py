"""Build the stitched true-UTC 2004-2026 XAU/USD 5m master dataset from raw MT5 CSVs."""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data.fetch_data import stitch_ohlcv_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Stitch raw MT5 XAU/USD CSVs into true UTC")
    parser.add_argument("--base", default="data/raw/XAU_5m_data.csv", help="Older historical 5m CSV")
    parser.add_argument("--recent", default="data/raw/XAUUSD2020.csv", help="Newer 5m CSV with spread")
    parser.add_argument("--output", default="data/processed/xauusd_5m_utc.csv", help="Output stitched UTC CSV")
    parser.add_argument("--base-tz", default="Europe/Helsinki", help="Source timezone of base CSV")
    parser.add_argument("--recent-tz", default="Europe/Helsinki", help="Source timezone of recent CSV")
    args = parser.parse_args()

    df, stats = stitch_ohlcv_datasets(
        base_csv=args.base,
        recent_csv=args.recent,
        output_csv=args.output,
        base_tz=args.base_tz,
        recent_tz=args.recent_tz,
    )
    print("=== Stitched XAU/USD Dataset (True UTC) ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # Verify NFP alignment in UTC (first Friday of month, 2022-2025)
    sub = df[
        (df["timestamp"].dt.year >= 2022)
        & (df["timestamp"].dt.year <= 2025)
        & (df["timestamp"].dt.day_of_week == 4)
        & (df["timestamp"].dt.day <= 7)
    ].copy()
    if len(sub):
        sub["rng"] = sub["high"] - sub["low"]
        sub["d"] = sub["timestamp"].dt.date
        peaks = sub.loc[sub.groupby("d")["rng"].idxmax()]
        w = peaks[peaks["timestamp"].dt.month.isin([1, 2, 11, 12])]
        s = peaks[peaks["timestamp"].dt.month.isin([5, 6, 7, 8])]
        print(f"  NFP UTC peaks (winter, expect 13:30): {w['timestamp'].dt.strftime('%H:%M').value_counts().head(3).to_dict()}")
        print(f"  NFP UTC peaks (summer, expect 12:30): {s['timestamp'].dt.strftime('%H:%M').value_counts().head(3).to_dict()}")

    # Verify hourly volatility peaks in UTC
    df["rng"] = df["high"] - df["low"]
    recent = df[df["timestamp"].dt.year >= 2020]
    print(f"  Top 5 volatile hours UTC (2020+): {recent.groupby(recent['timestamp'].dt.hour)['rng'].median().nlargest(5).round(2).to_dict()}")
    print(f"  Quietest 3 hours UTC (2020+):     {recent.groupby(recent['timestamp'].dt.hour)['rng'].median().nsmallest(3).round(2).to_dict()}")


if __name__ == "__main__":
    main()
