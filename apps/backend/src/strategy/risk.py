from dataclasses import dataclass
import math


@dataclass
class TradePlan:
    side: str
    entry: float
    stop_loss: float
    take_profit: float
    risk_reward: float
    position_size: float
    risk_amount: float
    mt5_lots: float = 0.0
    effective_oz: float = 0.0
    actual_risk_amount: float = 0.0
    actual_risk_pct: float = 0.0
    min_lot_risk_amount: float = 0.0
    min_lot_risk_pct: float = 0.0
    is_size_valid: bool = True
    min_lot_warning: str | None = None
    account_type: str = "standard"
    contract_size_oz: float = 100.0
    min_lot: float = 0.01
    lot_step: float = 0.01


def resolve_effective_contract_size(
    account_type: str = "standard",
    contract_size_oz: float = 100.0,
) -> float:
    """Return USD-equivalent ounces per 1.00 MT5 lot.

    - Standard/ECN XAUUSD account: 1.00 lot = 100 oz (0.01 lot = 1.0 oz).
    - Cent XAUUSD account: 1.00 cent lot = 1.0 oz USD-equivalent (0.01 cent lot = 0.01 oz).
    """
    acct = str(account_type or "standard").strip().lower()
    base = float(contract_size_oz) if contract_size_oz > 0 else 100.0
    if acct == "cent":
        return base / 100.0 if base >= 50.0 else base
    return base


def _step_precision(step: float) -> int:
    s = f"{step:.8f}".rstrip("0")
    return len(s.split(".")[1]) if "." in s else 0


def build_trade_plan(
    side: str,
    entry: float,
    atr: float,
    account_balance: float = 1000.0,
    risk_per_trade_pct: float = 0.01,
    atr_sl_multiplier: float = 1.5,
    min_risk_reward: float = 2.0,
    account_type: str = "standard",
    contract_size_oz: float = 100.0,
    min_lot: float = 0.01,
    lot_step: float = 0.01,
    max_lot: float = 50.0,
) -> TradePlan:
    """Calculate Stop Loss, Take Profit, exact oz, and broker-safe MT5 lot size using ATR.

    MT5 lots are strictly floored to `lot_step` so actual dollar risk never exceeds the
    configured risk budget. When required lots fall below `min_lot`, `mt5_lots` is set to
    `0.0` and `is_size_valid=False` (with an explicit warning) instead of silently rounding
    up and multiplying account risk.
    """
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

    eff_contract = resolve_effective_contract_size(account_type=account_type, contract_size_oz=contract_size_oz)
    step = float(lot_step) if lot_step > 0 else 0.01
    m_lot = float(min_lot) if min_lot > 0 else 0.01
    hi_lot = float(max_lot) if max_lot > 0 else 50.0
    prec = max(2, _step_precision(step))

    raw_lots = (position_size / eff_contract) if eff_contract > 0 else 0.0
    floored_lots = round(math.floor((raw_lots + 1e-12) / step) * step, prec)

    min_lot_risk_amount = m_lot * eff_contract * sl_distance if sl_distance > 0 else 0.0
    min_lot_risk_pct = (min_lot_risk_amount / account_balance) * 100.0 if account_balance > 0 else 0.0

    acct_clean = str(account_type or "standard").strip().lower()
    if sl_distance <= 0 or raw_lots <= 0:
        is_size_valid = False
        mt5_lots = 0.0
        effective_oz = 0.0
        actual_risk_amount = 0.0
        actual_risk_pct = 0.0
        min_lot_warning = "Invalid ATR/SL distance — cannot compute MT5 lot size."
    elif floored_lots < m_lot:
        is_size_valid = False
        mt5_lots = 0.0
        effective_oz = 0.0
        actual_risk_amount = 0.0
        actual_risk_pct = 0.0
        needed_balance = (min_lot_risk_amount / risk_per_trade_pct) if risk_per_trade_pct > 0 else 0.0
        hint = (
            f"Switch to a Cent account (1 lot = 1 oz) or raise balance >= ${needed_balance:,.0f}."
            if acct_clean != "cent"
            else f"Raise balance >= ${needed_balance:,.0f} or widen risk %."
        )
        min_lot_warning = (
            f"Required {raw_lots:.4f} lots < broker min {m_lot:g} lots "
            f"({m_lot:g} lot risks ${min_lot_risk_amount:.2f} = {min_lot_risk_pct:.2f}% "
            f"vs {risk_per_trade_pct * 100:.2f}% target). {hint}"
        )
    else:
        is_size_valid = True
        mt5_lots = round(min(floored_lots, hi_lot), prec)
        effective_oz = mt5_lots * eff_contract
        actual_risk_amount = effective_oz * sl_distance
        actual_risk_pct = (actual_risk_amount / account_balance) * 100.0 if account_balance > 0 else 0.0
        min_lot_warning = None

    return TradePlan(
        side=side.upper(),
        entry=round(entry, 4),
        stop_loss=round(stop_loss, 4),
        take_profit=round(take_profit, 4),
        risk_reward=min_risk_reward,
        position_size=round(position_size, 6),
        risk_amount=round(risk_amount, 2),
        mt5_lots=mt5_lots,
        effective_oz=round(effective_oz, 4),
        actual_risk_amount=round(actual_risk_amount, 2),
        actual_risk_pct=round(actual_risk_pct, 3),
        min_lot_risk_amount=round(min_lot_risk_amount, 2),
        min_lot_risk_pct=round(min_lot_risk_pct, 2),
        is_size_valid=is_size_valid,
        min_lot_warning=min_lot_warning,
        account_type=acct_clean,
        contract_size_oz=round(eff_contract, 4),
        min_lot=m_lot,
        lot_step=step,
    )
