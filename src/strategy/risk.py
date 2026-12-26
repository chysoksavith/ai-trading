from dataclasses import dataclass


@dataclass
class TradePlan:
    side: str
    entry: float
    stop_loss: float
    take_profit: float
    risk_reward: float
    position_size: float
    risk_amount: float


def build_trade_plan(
    side: str,
    entry: float,
    atr: float,
    account_balance: float = 1000.0,
    risk_per_trade_pct: float = 0.01,
    atr_sl_multiplier: float = 1.5,
    min_risk_reward: float = 2.0,
) -> TradePlan:
    """Calculate Stop Loss, Take Profit, and position size using ATR."""
    sl_distance = atr * atr_sl_multiplier
    tp_distance = sl_distance * min_risk_reward

    if side.upper() == "BUY":
        stop_loss = entry - sl_distance
        take_profit = entry + tp_distance
    else:
        stop_loss = entry + sl_distance
        take_profit = entry - tp_distance

    risk_amount = account_balance * risk_per_trade_pct
    position_size = risk_amount / sl_distance if sl_distance > 0 else 0.0

    return TradePlan(
        side=side.upper(),
        entry=round(entry, 4),
        stop_loss=round(stop_loss, 4),
        take_profit=round(take_profit, 4),
        risk_reward=min_risk_reward,
        position_size=round(position_size, 6),
        risk_amount=round(risk_amount, 2),
    )
