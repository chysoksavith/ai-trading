import pandas as pd
from src.strategy.risk import TradePlan, build_trade_plan


def explain_setup(row: pd.Series, probability: float, plan: TradePlan) -> dict:
    """Generate a structured trade signal with clear reasons why to enter."""
    reasons = []
    if plan.side == "BUY" and row["ema_fast"] > row["ema_slow"]:
        reasons.append("Uptrend confirmed (fast EMA above slow EMA)")
    elif plan.side == "SELL" and row["ema_fast"] < row["ema_slow"]:
        reasons.append("Downtrend confirmed (fast EMA below slow EMA)")

    if 40 <= row["rsi"] <= 65:
        reasons.append(f"Healthy momentum (RSI at {row['rsi']:.1f})")
    elif row["rsi"] < 35 and plan.side == "BUY":
        reasons.append(f"Oversold bounce zone (RSI at {row['rsi']:.1f})")
    elif row["rsi"] > 65 and plan.side == "SELL":
        reasons.append(f"Overbought pullback zone (RSI at {row['rsi']:.1f})")

    if row.get("atr_ratio", 1.0) > 1.1:
        reasons.append(f"Expanded Gold volatility ({row['atr_ratio']:.2f}x 50-bar ATR)")

    return {
        "side": plan.side,
        "confidence": round(probability * 100, 1),
        "entry": plan.entry,
        "stop_loss": plan.stop_loss,
        "take_profit": plan.take_profit,
        "risk_reward": f"1:{plan.risk_reward:g}",
        "position_size": plan.position_size,
        "mt5_lots": plan.mt5_lots,
        "effective_oz": plan.effective_oz,
        "risk_amount": plan.risk_amount,
        "actual_risk_amount": plan.actual_risk_amount,
        "actual_risk_pct": plan.actual_risk_pct,
        "min_lot_risk_amount": plan.min_lot_risk_amount,
        "min_lot_risk_pct": plan.min_lot_risk_pct,
        "is_size_valid": plan.is_size_valid,
        "min_lot_warning": plan.min_lot_warning,
        "account_type": plan.account_type,
        "contract_size_oz": plan.contract_size_oz,
        "reasons": reasons or ["Model probability exceeded threshold"],
    }


def generate_signal(
    latest_row: pd.Series,
    predicted_class: int,
    class_probability: float,
    threshold: float = 0.45,
    risk_cfg: dict | None = None,
    entry_price: float | None = None,
) -> dict | None:
    """Build a BUY or SELL trade plan when model prediction & confidence pass threshold."""
    if predicted_class not in (1, -1) or class_probability < threshold:
        return None

    side = "BUY" if predicted_class == 1 else "SELL"
    cfg = risk_cfg or {}
    entry = float(entry_price) if entry_price is not None else float(latest_row["close"])
    plan = build_trade_plan(
        side=side,
        entry=entry,
        atr=float(latest_row["atr"]),
        account_balance=float(cfg.get("account_balance", 1000.0)),
        risk_per_trade_pct=float(cfg.get("risk_per_trade_pct", 0.01)),
        atr_sl_multiplier=float(cfg.get("atr_sl_multiplier", 1.5)),
        min_risk_reward=float(cfg.get("min_risk_reward", 2.0)),
        account_type=str(cfg.get("account_type", "standard")),
        contract_size_oz=float(cfg.get("contract_size_oz", 100.0)),
        min_lot=float(cfg.get("min_lot", 0.01)),
        lot_step=float(cfg.get("lot_step", 0.01)),
        max_lot=float(cfg.get("max_lot", 50.0)),
    )
    return explain_setup(latest_row, class_probability, plan)
