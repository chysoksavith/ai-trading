import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report

from src.backtest.engine import run_sl_tp_backtest
from src.data.fetch_data import load_ohlcv_csv
from src.features.indicators import add_indicators, add_triple_barrier_labels
from src.utils.config import load_config

FEATURE_COLS = [
    "ema_diff",
    "ema_200_diff",
    "macd_hist",
    "bb_pos",
    "bb_width",
    "rsi",
    "rsi_slope",
    "atr",
    "atr_ratio",
    "return_1",
    "return_5",
    "body_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    "vol_ratio",
    "hour_sin",
    "hour_cos",
]


def resolve_train_dataset(cfg: dict, csv_path: str | Path | None = None) -> Path:
    """Resolve the single dataset file used for training to avoid mixing timeframes/symbols."""
    if csv_path is not None:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Specified training dataset not found: {path}")
        return path

    configured = cfg.get("paths", {}).get("train_dataset")
    if configured:
        path = Path(configured)
        if not path.exists():
            raise FileNotFoundError(
                f"Configured paths.train_dataset not found: {path}. "
                "Update configs/config.yaml or pass --csv explicitly."
            )
        return path

    raw_dir = Path(cfg["paths"]["raw_dir"])
    timeframe = cfg.get("market", {}).get("timeframe", "5m")
    tf_matches = sorted(raw_dir.glob(f"*_{timeframe}.csv"))
    candidates = tf_matches or sorted(raw_dir.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No CSV datasets found in {raw_dir}. Run scripts/download_dataset.py or add an XAUUSD CSV first."
        )
    return candidates[0]


def _prepare_file(csv_path: Path, cfg: dict) -> pd.DataFrame:
    feat_cfg = cfg["features"]
    risk_cfg = cfg["risk"]
    df = load_ohlcv_csv(csv_path)
    df = add_indicators(
        df,
        ema_fast=feat_cfg["ema_fast"],
        ema_slow=feat_cfg["ema_slow"],
        rsi_period=feat_cfg["rsi_period"],
        atr_period=feat_cfg["atr_period"],
    )
    return add_triple_barrier_labels(
        df,
        lookahead_bars=feat_cfg["lookahead_bars"],
        atr_sl_multiplier=risk_cfg["atr_sl_multiplier"],
        min_risk_reward=risk_cfg["min_risk_reward"],
    )


def train_baseline(csv_path: str | Path | None = None) -> Path:
    cfg = load_config()
    feat_cfg = cfg["features"]
    risk_cfg = cfg["risk"]
    lookahead = feat_cfg["lookahead_bars"]

    dataset_path = resolve_train_dataset(cfg, csv_path=csv_path)
    print(f"Loading training dataset: {dataset_path}")
    labeled_df = _prepare_file(dataset_path, cfg)

    if "timestamp" in labeled_df.columns and len(labeled_df) > 1:
        diffs = labeled_df["timestamp"].diff().dropna()
        detected_tf = diffs.mode().iloc[0] if not diffs.empty else None
        print(
            f"Date range: {labeled_df['timestamp'].min()} -> {labeled_df['timestamp'].max()} "
            f"| Detected bar interval: {detected_tf}"
        )

    split_idx = int(len(labeled_df) * 0.8)
    train_df = labeled_df.iloc[: max(0, split_idx - lookahead)].reset_index(drop=True)
    test_df = labeled_df.iloc[split_idx:].reset_index(drop=True)
    print(f"Training rows: {len(train_df):,} | Out-of-sample test rows: {len(test_df):,}")

    X_train, y_train = train_df[FEATURE_COLS], train_df["target"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["target"]

    model = HistGradientBoostingClassifier(
        max_iter=300,
        max_depth=6,
        learning_rate=0.05,
        min_samples_leaf=30,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)
    classes = list(model.classes_)

    print("\nValidation Report (out-of-sample, -1=SELL, 0=HOLD, 1=BUY):")
    print(classification_report(y_test, preds, zero_division=0))

    threshold = risk_cfg.get("confidence_threshold", 0.45)
    max_probs = probs.max(axis=1)
    best_classes = np.array([classes[idx] for idx in probs.argmax(axis=1)])
    filtered_signals = pd.Series(
        np.where(max_probs >= threshold, best_classes, 0),
        index=test_df.index,
    )

    bt_res = run_sl_tp_backtest(
        test_df,
        filtered_signals,
        initial_balance=risk_cfg["account_balance"],
        risk_per_trade_pct=risk_cfg["risk_per_trade_pct"],
        atr_sl_multiplier=risk_cfg["atr_sl_multiplier"],
        min_risk_reward=risk_cfg["min_risk_reward"],
        lookahead_bars=lookahead,
        spread=risk_cfg.get("spread", 0.30),
    )
    print(f"Out-of-Sample SL/TP Backtest ({dataset_path.name}):")
    for k, v in bt_res.items():
        print(f"  {k}: {v}")

    models_dir = Path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    model_name = cfg["paths"].get("model_name", "savittrading")
    model_path = models_dir / f"{model_name}.joblib"
    joblib.dump(
        {
            "model": model,
            "model_name": model_name,
            "feature_cols": FEATURE_COLS,
            "classes": classes,
            "symbol": cfg["market"]["symbol"],
            "timeframe": cfg["market"]["timeframe"],
            "train_dataset": str(dataset_path),
        },
        model_path,
    )
    print(f"\nSaved trained model bundle to: {model_path}")
    return model_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train XAU/USD Triple-Barrier ML model")
    parser.add_argument(
        "--csv",
        default=None,
        help="Optional path to a single OHLCV CSV/JSONL dataset (defaults to paths.train_dataset in config.yaml)",
    )
    args = parser.parse_args()
    train_baseline(csv_path=args.csv)


if __name__ == "__main__":
    main()
