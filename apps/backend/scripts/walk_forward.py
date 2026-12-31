"""Expanding-window yearly walk-forward validator for the XAU/USD Triple-Barrier ML pipeline."""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.backtest.engine import run_sl_tp_backtest
from src.features.indicators import is_in_session
from src.models.train import (
    FEATURE_COLS,
    _fit_side_ensemble,
    _prepare_file,
    fit_directional_blend,
    predict_bundle_signals,
    resolve_train_dataset,
)
from src.utils.config import load_config


def run_walk_forward(
    csv_path: str | Path | None = None,
    threshold: float | None = None,
    start_year: int | None = None,
    train_years: int | None = None,
) -> None:
    cfg = load_config()
    feat_cfg = cfg["features"]
    risk_cfg = cfg["risk"]
    session_cfg = cfg.get("session", {"enabled": True, "start_hour_utc": 7, "end_hour_utc": 20})
    model_cfg = cfg.get("model", {})
    model_type = model_cfg.get("model_type", "directional_blend")
    lookahead = int(feat_cfg["lookahead_bars"])
    thr = float(threshold if threshold is not None else risk_cfg.get("confidence_threshold", 0.52))
    h4_filter = bool(risk_cfg.get("h4_trend_filter", False))

    dataset_path = resolve_train_dataset(cfg, csv_path=csv_path)
    df = _prepare_file(dataset_path, cfg)
    start_h = int(session_cfg.get("start_hour_utc", 7))
    end_h = int(session_cfg.get("end_hour_utc", 20))
    ts_year = df["timestamp"].dt.year
    min_test_year = int(start_year) if start_year is not None else int(ts_year.min()) + 2
    years = sorted(y for y in ts_year.unique() if y >= min_test_year)

    spread_floor = float(risk_cfg.get("spread", 0.30))
    slippage = float(risk_cfg.get("slippage_per_oz", 0.0))
    commission = float(risk_cfg.get("commission_per_oz", 0.0))
    use_bar_spread = bool(risk_cfg.get("use_bar_spread", False))
    swap = float(risk_cfg.get("swap_per_oz_per_day", 0.0))
    win_label = f"rolling-{train_years}y" if train_years else "expanding"

    print(
        f"=== Walk-Forward Validation ({win_label}): {dataset_path.name} | tf={cfg['market']['timeframe']} "
        f"| model={model_type} | SL={risk_cfg['atr_sl_multiplier']}x RR=1:{risk_cfg['min_risk_reward']} "
        f"| thr={thr:.2f} | H4_filter={h4_filter} "
        f"| costs=${spread_floor:.2f}+slip${slippage:.2f}+comm${commission:.2f} ==="
    )

    rows = []
    for y in years:
        if train_years:
            prior_idx = df.index[(ts_year >= y - train_years) & (ts_year < y)]
        else:
            prior_idx = df.index[ts_year < y]
        test_mask = ts_year == y
        if len(prior_idx) < 2000 or test_mask.sum() < 200:
            continue

        val_start = int(len(prior_idx) * 0.85)
        tr = df.iloc[prior_idx[: max(0, val_start - lookahead)]].reset_index(drop=True)
        va = df.iloc[prior_idx[val_start:-lookahead]].reset_index(drop=True)
        te = df.loc[test_mask].reset_index(drop=True)

        tr_s = tr[is_in_session(tr["timestamp"], start_h, end_h)].reset_index(drop=True)
        va_s = va[is_in_session(va["timestamp"], start_h, end_h)].reset_index(drop=True)

        if model_type == "directional_blend":
            tr_d = tr_s[tr_s["target"] != 0].reset_index(drop=True)
            va_d = va_s[va_s["target"] != 0].reset_index(drop=True)
            models_dir = fit_directional_blend(
                model_cfg,
                tr_d[FEATURE_COLS],
                (tr_d["target"] == 1).astype(int),
                va_d[FEATURE_COLS],
                (va_d["target"] == 1).astype(int),
            )
            bundle = {
                "model_type": "directional_blend",
                "models_dir": models_dir,
                "feature_cols": FEATURE_COLS,
                "h4_trend_filter": h4_filter,
            }
        else:
            m_buy = _fit_side_ensemble(model_cfg, tr_s[FEATURE_COLS], tr_s["target_buy"], va_s[FEATURE_COLS], va_s["target_buy"])
            m_sell = _fit_side_ensemble(model_cfg, tr_s[FEATURE_COLS], tr_s["target_sell"], va_s[FEATURE_COLS], va_s["target_sell"])
            bundle = {
                "model_type": "ensemble_pair",
                "models_buy": m_buy,
                "models_sell": m_sell,
                "feature_cols": FEATURE_COLS,
                "h4_trend_filter": h4_filter,
            }

        sigs, p_buy, p_sell, _ = predict_bundle_signals(bundle, te, threshold=thr, session_cfg=session_cfg)
        in_sess = is_in_session(te["timestamp"], start_h, end_h).to_numpy()
        dec = (te["target"] != 0).to_numpy() & in_sess
        dir_auc = roc_auc_score((te["target"][dec] == 1).astype(int), (p_buy - p_sell)[dec]) if dec.sum() > 20 else 0.5

        res = run_sl_tp_backtest(
            te,
            pd.Series(sigs, index=te.index),
            initial_balance=risk_cfg["account_balance"],
            risk_per_trade_pct=risk_cfg["risk_per_trade_pct"],
            atr_sl_multiplier=risk_cfg["atr_sl_multiplier"],
            min_risk_reward=risk_cfg["min_risk_reward"],
            lookahead_bars=lookahead,
            spread=spread_floor,
            slippage=slippage,
            commission_per_oz=commission,
            use_bar_spread=use_bar_spread,
            swap_per_oz_per_day=swap,
        )
        net = res["final_balance"] - risk_cfg["account_balance"]
        rows.append(
            (y, dir_auc, res["total_trades"], res["buy_trades"], res["sell_trades"],
             res["win_rate_pct"], res["profit_factor"], res["expectancy_r"],
             res["max_drawdown_pct"], res["total_costs"], net)
        )
        print(
            f"  {y} | dir_AUC={dir_auc:.4f} | trades={res['total_trades']:3d} (B:{res['buy_trades']:3d}/S:{res['sell_trades']:3d}) "
            f"| win={res['win_rate_pct']:5.2f}% | PF={res['profit_factor']:4.2f} | expR={res['expectancy_r']:+.3f} "
            f"| DD={res['max_drawdown_pct']:5.2f}% | net=${net:+.2f}"
        )

    if rows:
        rdf = pd.DataFrame(rows, columns=["year", "auc", "trades", "buy", "sell", "win", "pf", "expr", "dd", "costs", "net"])
        print(
            f"  SUMMARY | mean_AUC={rdf['auc'].mean():.4f} | total_trades={rdf['trades'].sum():d} "
            f"(B:{rdf['buy'].sum()}/S:{rdf['sell'].sum()}) | mean_win={rdf['win'].mean():.2f}% "
            f"| mean_PF={rdf['pf'].mean():.2f} | min_PF={rdf['pf'].min():.2f} | mean_expR={rdf['expr'].mean():+.3f} "
            f"| total_net=${rdf['net'].sum():+.2f} | max_DD={rdf['dd'].max():.2f}% "
            f"| costs=${rdf['costs'].sum():.2f} | pos_years={(rdf['net'] > 0).sum()}/{len(rdf)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run expanding/rolling yearly walk-forward validation")
    parser.add_argument("--csv", default=None, help="Optional CSV path (defaults to config paths.train_dataset)")
    parser.add_argument("--threshold", type=float, default=None, help="Override risk.confidence_threshold")
    parser.add_argument("--start-year", type=int, default=None, help="First out-of-sample test year")
    parser.add_argument("--train-years", type=int, default=None, help="Use rolling N-year training window instead of expanding")
    args = parser.parse_args()
    run_walk_forward(
        csv_path=args.csv,
        threshold=args.threshold,
        start_year=args.start_year,
        train_years=args.train_years,
    )


if __name__ == "__main__":
    main()
