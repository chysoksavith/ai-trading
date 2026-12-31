import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, classification_report, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.backtest.engine import run_sl_tp_backtest
from src.data.fetch_data import load_ohlcv_csv, resample_ohlcv
from src.features.indicators import add_indicators, add_triple_barrier_labels
from src.utils.config import load_config

FEATURE_COLS = [
    "ema_diff",
    "ema_200_diff",
    "macd_hist",
    "bb_pos",
    "bb_width",
    "bb_squeeze",
    "rsi",
    "rsi_slope",
    "atr_pct",
    "atr_ratio",
    "return_1",
    "return_5",
    "mom_accel",
    "body_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    "wick_imbalance",
    "engulf_score",
    "dist_roll20_high",
    "dist_roll20_low",
    "sweep_high",
    "sweep_low",
    "dist_pdh",
    "dist_pdl",
    "pd_range_pos",
    "dist_asian_high",
    "dist_asian_low",
    "vol_ratio",
    "hour_of_day",
    "day_of_week",
    "hour_sin",
    "hour_cos",
    "h1_ema50_diff",
    "h1_ema50_slope",
    "h1_rsi",
    "h1_atr_pct",
    "h4_ema50_diff",
    "h4_ema50_slope",
    "h4_rsi",
    "h4_atr_pct",
]


def _predict_ensemble_side(models: dict, X: pd.DataFrame) -> np.ndarray:
    """Average positive-class probabilities across all models in an ensemble dict."""
    preds = [m.predict_proba(X)[:, 1] for m in models.values()]
    return np.mean(preds, axis=0)


def predict_bundle_signals(
    bundle: dict,
    df: pd.DataFrame,
    threshold: float = 0.52,
    session_cfg: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run inference for directional_blend, ensemble_pair, binary_pair, or legacy 3-class model bundles.

    Returns:
        signals: array of {-1, 0, 1} after confidence threshold, optional H4 trend filter, and session filter
        p_buy:   array of BUY probabilities in [0, 1]
        p_sell:  array of SELL probabilities in [0, 1]
        p_hold:  array of HOLD probabilities in [0, 1]
    """
    feature_cols = bundle["feature_cols"]
    X = df[feature_cols]

    if bundle.get("model_type") == "directional_blend":
        p_buy = _predict_ensemble_side(bundle["models_dir"], X)
        p_sell = 1.0 - p_buy
        p_hold = np.clip(1.0 - np.maximum(p_buy, p_sell), 0.0, 1.0)
        signals = np.where(p_buy >= threshold, 1, np.where(p_sell >= threshold, -1, 0))
    elif bundle.get("model_type") == "ensemble_pair":
        p_buy = _predict_ensemble_side(bundle["models_buy"], X)
        p_sell = _predict_ensemble_side(bundle["models_sell"], X)
        p_hold = np.clip(1.0 - np.maximum(p_buy, p_sell), 0.0, 1.0)
        signals = np.where(
            (p_buy >= threshold) & (p_buy > p_sell),
            1,
            np.where((p_sell >= threshold) & (p_sell > p_buy), -1, 0),
        )
    elif bundle.get("model_type") == "binary_pair":
        p_buy = bundle["model_buy"].predict_proba(X)[:, 1]
        p_sell = bundle["model_sell"].predict_proba(X)[:, 1]
        p_hold = np.clip(1.0 - np.maximum(p_buy, p_sell), 0.0, 1.0)
        signals = np.where(
            (p_buy >= threshold) & (p_buy > p_sell),
            1,
            np.where((p_sell >= threshold) & (p_sell > p_buy), -1, 0),
        )
    else:
        probs = bundle["model"].predict_proba(X)
        classes = [int(c) for c in bundle["classes"]]
        idx_buy = classes.index(1) if 1 in classes else None
        idx_sell = classes.index(-1) if -1 in classes else None
        idx_hold = classes.index(0) if 0 in classes else None
        p_buy = probs[:, idx_buy] if idx_buy is not None else np.zeros(len(df))
        p_sell = probs[:, idx_sell] if idx_sell is not None else np.zeros(len(df))
        p_hold = probs[:, idx_hold] if idx_hold is not None else np.clip(1.0 - np.maximum(p_buy, p_sell), 0.0, 1.0)
        max_probs = probs.max(axis=1)
        best_classes = np.array([classes[idx] for idx in probs.argmax(axis=1)])
        signals = np.where(max_probs >= threshold, best_classes, 0)

    if bundle.get("h4_trend_filter", False) and "h4_ema50_diff" in df.columns:
        h4_diff = df["h4_ema50_diff"].to_numpy()
        signals = np.where(
            (signals == 1) & (h4_diff > 0),
            1,
            np.where((signals == -1) & (h4_diff < 0), -1, 0),
        )

    if session_cfg and session_cfg.get("enabled", False) and "timestamp" in df.columns:
        from src.features.indicators import is_in_session

        in_sess = is_in_session(
            df["timestamp"],
            start_hour_utc=int(session_cfg.get("start_hour_utc", 7)),
            end_hour_utc=int(session_cfg.get("end_hour_utc", 20)),
        ).to_numpy()
        signals = np.where(in_sess, signals, 0)

    return signals, p_buy, p_sell, p_hold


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
    timeframe = cfg.get("market", {}).get("timeframe", "15m")
    source_tz = cfg.get("paths", {}).get("train_dataset_tz", "UTC")
    df = load_ohlcv_csv(csv_path, source_tz=source_tz)
    df = resample_ohlcv(df, timeframe)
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


def _make_binary_classifier(model_cfg: dict) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=int(model_cfg.get("max_iter", 500)),
        max_depth=int(model_cfg.get("max_depth", 5)),
        max_leaf_nodes=int(model_cfg.get("max_leaf_nodes", 23)),
        learning_rate=float(model_cfg.get("learning_rate", 0.03)),
        min_samples_leaf=int(model_cfg.get("min_samples_leaf", 200)),
        l2_regularization=float(model_cfg.get("l2_regularization", 5.0)),
        early_stopping=True,
        n_iter_no_change=int(model_cfg.get("n_iter_no_change", 25)),
        scoring="loss",
        random_state=42,
    )


def _fit_side_ensemble(
    model_cfg: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict:
    """Train a 3-model regularized ensemble (HistGBM + LightGBM + XGBoost) with chronological early stopping."""
    max_iter = int(model_cfg.get("max_iter", 500))
    max_depth = int(model_cfg.get("max_depth", 5))
    max_leaves = int(model_cfg.get("max_leaf_nodes", 23))
    lr = float(model_cfg.get("learning_rate", 0.03))
    min_leaf = int(model_cfg.get("min_samples_leaf", 100))
    l2 = float(model_cfg.get("l2_regularization", 5.0))
    patience = int(model_cfg.get("n_iter_no_change", 25))

    models: dict = {}

    # 1. scikit-learn HistGradientBoosting
    hgb = _make_binary_classifier(model_cfg)
    hgb.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    models["histgbm"] = hgb

    # 2. LightGBM
    try:
        import lightgbm as lgb

        lgbm = lgb.LGBMClassifier(
            n_estimators=max_iter,
            max_depth=max_depth,
            num_leaves=max_leaves,
            learning_rate=lr,
            min_child_samples=min_leaf,
            reg_lambda=l2,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        lgbm.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=patience, verbose=False)],
        )
        models["lightgbm"] = lgbm
    except ImportError:
        pass

    # 3. XGBoost
    try:
        import xgboost as xgb

        xgbm = xgb.XGBClassifier(
            n_estimators=max_iter,
            max_depth=max_depth,
            max_leaves=max_leaves,
            grow_policy="lossguide",
            learning_rate=lr,
            min_child_weight=max(10, min_leaf // 2),
            reg_lambda=l2,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            early_stopping_rounds=patience,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        xgbm.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        models["xgboost"] = xgbm
    except ImportError:
        pass

    return models


def _print_ensemble_report(
    name: str,
    models: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Print standard ML training metrics for each base model and the blended ensemble."""
    print(f"\n=== Standard ML Metrics: {name} (models={list(models.keys())}, pos_rate={y_train.mean()*100:.1f}%) ===")
    for m_name, m in models.items():
        p_va = m.predict_proba(X_val)[:, 1]
        p_te = m.predict_proba(X_test)[:, 1]
        n_it = getattr(m, "best_iteration_", getattr(m, "best_iteration", getattr(m, "n_iter_", 0)))
        print(
            f"  [{m_name:8s}] iter={int(n_it):3d} | Val LogLoss={log_loss(y_val, p_va):.4f} AUC={roc_auc_score(y_val, p_va):.4f} "
            f"| Test LogLoss={log_loss(y_test, p_te):.4f} AUC={roc_auc_score(y_test, p_te):.4f}"
        )

    p_tr = _predict_ensemble_side(models, X_train)
    p_va = _predict_ensemble_side(models, X_val)
    p_te = _predict_ensemble_side(models, X_test)

    tr_loss, va_loss, te_loss = log_loss(y_train, p_tr), log_loss(y_val, p_va), log_loss(y_test, p_te)
    tr_auc, va_auc, te_auc = roc_auc_score(y_train, p_tr), roc_auc_score(y_val, p_va), roc_auc_score(y_test, p_te)
    tr_brier, va_brier, te_brier = brier_score_loss(y_train, p_tr), brier_score_loss(y_val, p_va), brier_score_loss(y_test, p_te)
    tr_acc = accuracy_score(y_train, (p_tr >= 0.5).astype(int)) * 100
    va_acc = accuracy_score(y_val, (p_va >= 0.5).astype(int)) * 100
    te_acc = accuracy_score(y_test, (p_te >= 0.5).astype(int)) * 100

    print("  --- Blended Ensemble Summary ---")
    print("  Split | LogLoss | ROC-AUC |  Brier  | Acc@0.5")
    print("  ------+---------+---------+---------+--------")
    print(f"  Train | {tr_loss:7.4f} | {tr_auc:7.4f} | {tr_brier:7.4f} | {tr_acc:6.2f}%")
    print(f"  Val   | {va_loss:7.4f} | {va_auc:7.4f} | {va_brier:7.4f} | {va_acc:6.2f}%")
    print(f"  Test  | {te_loss:7.4f} | {te_auc:7.4f} | {te_brier:7.4f} | {te_acc:6.2f}%")
    print(f"  Overfit Gap (Val - Train LogLoss): {va_loss - tr_loss:+.4f}")


def fit_directional_blend(
    model_cfg: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict:
    """Train a regularized linear + shallow GBDT directional blend (UP vs DOWN on decisive Triple-Barrier outcomes)."""
    logreg_c = float(model_cfg.get("logreg_c", 0.05))
    max_iter = int(model_cfg.get("max_iter", 400))
    max_depth = int(model_cfg.get("max_depth", 3))
    max_leaves = int(model_cfg.get("max_leaf_nodes", 7))
    lr = float(model_cfg.get("learning_rate", 0.02))
    min_leaf = int(model_cfg.get("min_samples_leaf", 200))
    l2 = float(model_cfg.get("l2_regularization", 20.0))
    patience = int(model_cfg.get("n_iter_no_change", 30))
    class_weight = model_cfg.get("class_weight", None)

    models: dict = {}

    logreg = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=logreg_c, max_iter=500, class_weight=class_weight, random_state=42),
    )
    logreg.fit(X_train, y_train)
    models["logreg"] = logreg

    try:
        import lightgbm as lgb

        lgbm = lgb.LGBMClassifier(
            n_estimators=max_iter,
            max_depth=max_depth,
            num_leaves=max_leaves,
            learning_rate=lr,
            min_child_samples=min_leaf,
            reg_lambda=l2,
            subsample=0.7,
            subsample_freq=1,
            colsample_bytree=0.7,
            class_weight=class_weight,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        lgbm.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=patience, verbose=False)],
        )
        models["lightgbm"] = lgbm
    except ImportError:
        hgb = HistGradientBoostingClassifier(
            max_iter=max_iter,
            max_depth=max_depth,
            max_leaf_nodes=max_leaves,
            learning_rate=lr,
            min_samples_leaf=min_leaf,
            l2_regularization=l2,
            early_stopping=True,
            n_iter_no_change=patience,
            scoring="loss",
            random_state=42,
        )
        hgb.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        models["histgbm"] = hgb

    return models


def train_baseline(csv_path: str | Path | None = None, production_refit: bool = False) -> Path:
    from src.features.indicators import is_in_session

    cfg = load_config()
    feat_cfg = cfg["features"]
    risk_cfg = cfg["risk"]
    session_cfg = cfg.get("session", {"enabled": True, "start_hour_utc": 7, "end_hour_utc": 20})
    model_cfg = cfg.get("model", {})
    model_type = model_cfg.get("model_type", "directional_blend")
    h4_trend_filter = bool(risk_cfg.get("h4_trend_filter", False))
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

    # Chronological 70% Train / 15% Validation / 15% Out-of-Sample Test with lookahead purge
    n = len(labeled_df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_slice = labeled_df.iloc[: max(0, train_end - lookahead)].reset_index(drop=True)
    val_full = labeled_df.iloc[train_end: max(train_end, val_end - lookahead)].reset_index(drop=True)
    test_full = labeled_df.iloc[val_end:].reset_index(drop=True)

    # Filter training & early-stopping validation rows to active London/NY session if enabled
    # Keep val_full and test_full contiguous for path-dependent SL/TP backtest simulation
    if session_cfg.get("enabled", True) and "timestamp" in labeled_df.columns:
        start_h = int(session_cfg.get("start_hour_utc", 7))
        end_h = int(session_cfg.get("end_hour_utc", 20))
        train_fit = train_slice[is_in_session(train_slice["timestamp"], start_h, end_h)].reset_index(drop=True)
        val_fit = val_full[is_in_session(val_full["timestamp"], start_h, end_h)].reset_index(drop=True)
        print(f"Session filter enabled: {start_h:02d}:00-{end_h:02d}:00 UTC")
    else:
        train_fit = train_slice
        val_fit = val_full

    print(
        f"Rows -> Train (fit): {len(train_fit):,} | Val (early-stop): {len(val_fit):,} "
        f"| Out-of-sample Test (all bars): {len(test_full):,} | Model type: {model_type}"
    )

    test_eval = (
        test_full[is_in_session(test_full["timestamp"], start_h, end_h)].reset_index(drop=True)
        if (session_cfg.get("enabled", True) and "timestamp" in labeled_df.columns)
        else test_full
    )

    if model_type == "directional_blend":
        tr_dec = train_fit[train_fit["target"] != 0].reset_index(drop=True)
        va_dec = val_fit[val_fit["target"] != 0].reset_index(drop=True)
        te_dec = test_eval[test_eval["target"] != 0].reset_index(drop=True)
        y_tr_dec = (tr_dec["target"] == 1).astype(int)
        y_va_dec = (va_dec["target"] == 1).astype(int)
        y_te_dec = (te_dec["target"] == 1).astype(int)

        models_dir = fit_directional_blend(
            model_cfg,
            tr_dec[FEATURE_COLS],
            y_tr_dec,
            va_dec[FEATURE_COLS],
            y_va_dec,
        )
        _print_ensemble_report(
            "Directional Blend (BUY vs SELL on decisive Triple-Barrier outcomes)",
            models_dir,
            tr_dec[FEATURE_COLS],
            y_tr_dec,
            va_dec[FEATURE_COLS],
            y_va_dec,
            te_dec[FEATURE_COLS],
            y_te_dec,
        )
        bundle = {
            "model_type": "directional_blend",
            "models_dir": models_dir,
            "model_name": cfg["paths"].get("model_name", "savittrading"),
            "feature_cols": FEATURE_COLS,
            "classes": [-1, 0, 1],
            "symbol": cfg["market"]["symbol"],
            "timeframe": cfg["market"]["timeframe"],
            "train_dataset": str(dataset_path),
            "session": session_cfg,
            "h4_trend_filter": h4_trend_filter,
        }
    else:
        X_train = train_fit[FEATURE_COLS]
        X_val = val_fit[FEATURE_COLS]

        models_buy = _fit_side_ensemble(model_cfg, X_train, train_fit["target_buy"], X_val, val_fit["target_buy"])
        models_sell = _fit_side_ensemble(model_cfg, X_train, train_fit["target_sell"], X_val, val_fit["target_sell"])

        _print_ensemble_report(
            "BUY Ensemble (Long TP before SL)",
            models_buy,
            X_train,
            train_fit["target_buy"],
            X_val,
            val_fit["target_buy"],
            test_eval[FEATURE_COLS],
            test_eval["target_buy"],
        )
        _print_ensemble_report(
            "SELL Ensemble (Short TP before SL)",
            models_sell,
            X_train,
            train_fit["target_sell"],
            X_val,
            val_fit["target_sell"],
            test_eval[FEATURE_COLS],
            test_eval["target_sell"],
        )

        bundle = {
            "model_type": "ensemble_pair",
            "models_buy": models_buy,
            "models_sell": models_sell,
            "model_name": cfg["paths"].get("model_name", "savittrading"),
            "feature_cols": FEATURE_COLS,
            "classes": [-1, 0, 1],
            "symbol": cfg["market"]["symbol"],
            "timeframe": cfg["market"]["timeframe"],
            "train_dataset": str(dataset_path),
            "session": session_cfg,
            "h4_trend_filter": h4_trend_filter,
        }

    # Probability threshold sweep on Validation and Out-of-Sample Test
    thresholds = model_cfg.get("threshold_sweep", [0.35, 0.40, 0.45, 0.50, 0.55, 0.60])
    default_threshold = float(risk_cfg.get("confidence_threshold", 0.50))

    print("\n--- Validation Threshold Sweep (for threshold selection) ---")
    for thr in thresholds:
        val_sigs, _, _, _ = predict_bundle_signals(bundle, val_full, threshold=thr, session_cfg=session_cfg)
        res = run_sl_tp_backtest(
            val_full,
            pd.Series(val_sigs, index=val_full.index),
            initial_balance=risk_cfg["account_balance"],
            risk_per_trade_pct=risk_cfg["risk_per_trade_pct"],
            atr_sl_multiplier=risk_cfg["atr_sl_multiplier"],
            min_risk_reward=risk_cfg["min_risk_reward"],
            lookahead_bars=lookahead,
            spread=risk_cfg.get("spread", 0.30),
            slippage=risk_cfg.get("slippage_per_oz", 0.0),
            commission_per_oz=risk_cfg.get("commission_per_oz", 0.0),
            use_bar_spread=bool(risk_cfg.get("use_bar_spread", False)),
            swap_per_oz_per_day=risk_cfg.get("swap_per_oz_per_day", 0.0),
        )
        print(
            f"  thr={thr:.2f} | trades={res['total_trades']:4d} (B:{res['buy_trades']}/S:{res['sell_trades']}) "
            f"| win={res['win_rate_pct']:5.2f}% | PF={res['profit_factor']:5.2f} | expR={res['expectancy_r']:+.3f} "
            f"| DD={res['max_drawdown_pct']:5.2f}% | bal=${res['final_balance']:.2f}"
        )

    print(f"\n--- Out-of-Sample Test Threshold Sweep ({dataset_path.name}) ---")
    for thr in thresholds:
        test_sigs, _, _, _ = predict_bundle_signals(bundle, test_full, threshold=thr, session_cfg=session_cfg)
        res = run_sl_tp_backtest(
            test_full,
            pd.Series(test_sigs, index=test_full.index),
            initial_balance=risk_cfg["account_balance"],
            risk_per_trade_pct=risk_cfg["risk_per_trade_pct"],
            atr_sl_multiplier=risk_cfg["atr_sl_multiplier"],
            min_risk_reward=risk_cfg["min_risk_reward"],
            lookahead_bars=lookahead,
            spread=risk_cfg.get("spread", 0.30),
            slippage=risk_cfg.get("slippage_per_oz", 0.0),
            commission_per_oz=risk_cfg.get("commission_per_oz", 0.0),
            use_bar_spread=bool(risk_cfg.get("use_bar_spread", False)),
            swap_per_oz_per_day=risk_cfg.get("swap_per_oz_per_day", 0.0),
        )
        marker = " <-- config default" if abs(thr - default_threshold) < 1e-9 else ""
        print(
            f"  thr={thr:.2f} | trades={res['total_trades']:4d} (B:{res['buy_trades']}/S:{res['sell_trades']}) "
            f"| win={res['win_rate_pct']:5.2f}% | PF={res['profit_factor']:5.2f} | expR={res['expectancy_r']:+.3f} "
            f"| DD={res['max_drawdown_pct']:5.2f}% | bal=${res['final_balance']:.2f}{marker}"
        )

    test_sigs, _, _, _ = predict_bundle_signals(
        bundle, test_full, threshold=default_threshold, session_cfg=session_cfg
    )
    print(f"\nOut-of-Sample Classification Report @ threshold={default_threshold:.2f} (-1=SELL, 0=HOLD, 1=BUY):")
    print(classification_report(test_full["target"], test_sigs, zero_division=0))

    bundle["trained_through_utc"] = str(train_slice["timestamp"].max()) if "timestamp" in train_slice.columns else None
    bundle["train_mode"] = "split_70_15_15"

    if production_refit:
        print("\n=== Production Refit (using locked hyperparameters on full history up to latest candle) ===")
        prod_split = int(n * 0.88)
        prod_train_slice = labeled_df.iloc[: max(0, prod_split - lookahead)].reset_index(drop=True)
        prod_val_slice = labeled_df.iloc[prod_split:].reset_index(drop=True)
        if session_cfg.get("enabled", True) and "timestamp" in labeled_df.columns:
            prod_train_fit = prod_train_slice[
                is_in_session(prod_train_slice["timestamp"], start_h, end_h)
            ].reset_index(drop=True)
            prod_val_fit = prod_val_slice[
                is_in_session(prod_val_slice["timestamp"], start_h, end_h)
            ].reset_index(drop=True)
        else:
            prod_train_fit = prod_train_slice
            prod_val_fit = prod_val_slice

        if model_type == "directional_blend":
            p_tr_dec = prod_train_fit[prod_train_fit["target"] != 0].reset_index(drop=True)
            p_va_dec = prod_val_fit[prod_val_fit["target"] != 0].reset_index(drop=True)
            bundle["models_dir"] = fit_directional_blend(
                model_cfg,
                p_tr_dec[FEATURE_COLS],
                (p_tr_dec["target"] == 1).astype(int),
                p_va_dec[FEATURE_COLS],
                (p_va_dec["target"] == 1).astype(int),
            )
        else:
            bundle["models_buy"] = _fit_side_ensemble(
                model_cfg,
                prod_train_fit[FEATURE_COLS],
                prod_train_fit["target_buy"],
                prod_val_fit[FEATURE_COLS],
                prod_val_fit["target_buy"],
            )
            bundle["models_sell"] = _fit_side_ensemble(
                model_cfg,
                prod_train_fit[FEATURE_COLS],
                prod_train_fit["target_sell"],
                prod_val_fit[FEATURE_COLS],
                prod_val_fit["target_sell"],
            )

        bundle["trained_through_utc"] = (
            str(labeled_df["timestamp"].max()) if "timestamp" in labeled_df.columns else None
        )
        bundle["train_mode"] = "production_full"
        print(
            f"Production refit rows -> Train: {len(prod_train_fit):,} | Early-Stop Val: {len(prod_val_fit):,} "
            f"| Trained through: {bundle['trained_through_utc']}"
        )

    models_dir = Path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    model_name = cfg["paths"].get("model_name", "savittrading")
    model_path = models_dir / f"{model_name}.joblib"
    joblib.dump(bundle, model_path)
    print(f"Saved trained {model_type} model bundle ({bundle['train_mode']}) to: {model_path}")
    return model_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train XAU/USD Triple-Barrier ML model")
    parser.add_argument(
        "--csv",
        default=None,
        help="Optional path to a single OHLCV CSV/JSONL dataset (defaults to paths.train_dataset in config.yaml)",
    )
    parser.add_argument(
        "--production",
        action="store_true",
        help="After honest OOS evaluation, refit locked hyperparameters on full history up to latest candle",
    )
    args = parser.parse_args()
    train_baseline(csv_path=args.csv, production_refit=args.production)


if __name__ == "__main__":
    main()
