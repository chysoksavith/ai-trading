import pandas as pd


def run_sl_tp_backtest(
    df: pd.DataFrame,
    signals: pd.Series,
    initial_balance: float = 1000.0,
    risk_per_trade_pct: float = 0.01,
    atr_sl_multiplier: float = 1.5,
    min_risk_reward: float = 2.0,
    lookahead_bars: int = 24,
    spread: float = 0.30,
) -> dict:
    """Path-dependent SL/TP backtester checking future candle high/low against barriers."""
    balance = initial_balance
    peak_balance = initial_balance
    max_drawdown_pct = 0.0

    trades = 0
    wins = 0
    gross_profit = 0.0
    gross_loss = 0.0

    n = len(df)
    i = 0
    while i < n - 1:
        sig = int(signals.iloc[i])
        if sig not in (1, -1):
            i += 1
            continue

        entry = float(df["close"].iloc[i])
        atr = float(df["atr"].iloc[i])
        sl_dist = atr * atr_sl_multiplier
        if sl_dist <= 0:
            i += 1
            continue
        tp_dist = sl_dist * min_risk_reward

        if sig == 1:
            stop_loss = entry - sl_dist
            take_profit = entry + tp_dist
        else:
            stop_loss = entry + sl_dist
            take_profit = entry - tp_dist

        risk_amount = balance * risk_per_trade_pct
        position_size = risk_amount / sl_dist
        spread_cost = spread * position_size

        outcome_pnl = 0.0
        exit_idx = min(i + lookahead_bars, n - 1)

        for j in range(i + 1, min(i + 1 + lookahead_bars, n)):
            high = float(df["high"].iloc[j])
            low = float(df["low"].iloc[j])

            if sig == 1:
                hit_sl = low <= stop_loss
                hit_tp = high >= take_profit
                if hit_sl:
                    outcome_pnl = -risk_amount - spread_cost
                    exit_idx = j
                    break
                if hit_tp:
                    outcome_pnl = (risk_amount * min_risk_reward) - spread_cost
                    exit_idx = j
                    break
            else:
                hit_sl = high >= stop_loss
                hit_tp = low <= take_profit
                if hit_sl:
                    outcome_pnl = -risk_amount - spread_cost
                    exit_idx = j
                    break
                if hit_tp:
                    outcome_pnl = (risk_amount * min_risk_reward) - spread_cost
                    exit_idx = j
                    break
        else:
            # Time-out exit at last bar in lookahead window
            exit_price = float(df["close"].iloc[exit_idx])
            price_diff = (exit_price - entry) if sig == 1 else (entry - exit_price)
            outcome_pnl = (price_diff * position_size) - spread_cost

        balance += outcome_pnl
        trades += 1
        if outcome_pnl > 0:
            wins += 1
            gross_profit += outcome_pnl
        else:
            gross_loss += abs(outcome_pnl)

        peak_balance = max(peak_balance, balance)
        dd_pct = ((peak_balance - balance) / peak_balance) * 100 if peak_balance > 0 else 0.0
        max_drawdown_pct = max(max_drawdown_pct, dd_pct)

        # Jump past exit bar (one open trade at a time)
        i = exit_idx + 1

    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (999.0 if gross_profit > 0 else 0.0)
    return {
        "initial_balance": round(initial_balance, 2),
        "final_balance": round(balance, 2),
        "total_trades": trades,
        "win_rate_pct": round((wins / trades) * 100, 2) if trades else 0.0,
        "profit_factor": round(profit_factor, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
    }


def run_simple_backtest(
    df: pd.DataFrame,
    signals: pd.Series,
    initial_balance: float = 1000.0,
    fee_pct: float = 0.001,
) -> dict:
    """Legacy simple next-bar backtest kept for compatibility."""
    balance = initial_balance
    trades = 0
    wins = 0

    for i in range(len(df) - 1):
        if signals.iloc[i] == 1:
            entry = df["close"].iloc[i]
            exit_price = df["close"].iloc[i + 1]
            pnl_pct = (exit_price - entry) / entry - (2 * fee_pct)
            balance *= 1 + pnl_pct
            trades += 1
            if pnl_pct > 0:
                wins += 1

    return {
        "initial_balance": initial_balance,
        "final_balance": round(balance, 2),
        "total_trades": trades,
        "win_rate_pct": round((wins / trades) * 100, 2) if trades else 0.0,
    }
