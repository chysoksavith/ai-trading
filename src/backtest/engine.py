import numpy as np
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
    slippage: float = 0.0,
    commission_per_oz: float = 0.0,
    use_bar_spread: bool = False,
    swap_per_oz_per_day: float = 0.0,
    gap_fill: bool = True,
) -> dict:
    """Path-dependent SL/TP backtester checking future candle OHLC against barriers.

    Includes conservative same-bar SL-first tie-breaking, optional gap-through SL fills,
    spread (static floor or bar-level `spread_usd`), slippage, commission, and overnight swap.
    """
    balance = float(initial_balance)
    peak_balance = float(initial_balance)
    max_drawdown_pct = 0.0

    trades = 0
    wins = 0
    buy_trades = 0
    sell_trades = 0
    timeout_trades = 0
    gap_exits = 0
    gross_profit = 0.0
    gross_loss = 0.0
    total_costs = 0.0
    r_multiples: list[float] = []

    opens = df["open"].to_numpy(dtype=float) if "open" in df.columns else None
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    atrs = df["atr"].to_numpy(dtype=float)
    sig_arr = signals.to_numpy()
    bar_spreads = (
        pd.to_numeric(df["spread_usd"], errors="coerce").to_numpy(dtype=float)
        if (use_bar_spread and "spread_usd" in df.columns)
        else None
    )
    ts_utc = (
        pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        if "timestamp" in df.columns
        else None
    )
    ts_sec = (
        ts_utc.dt.as_unit("ns").astype("int64").to_numpy() / 1e9
        if ts_utc is not None
        else None
    )

    n = len(df)
    i = 0
    while i < n - 1 and balance > 0:
        sig = int(sig_arr[i])
        if sig not in (1, -1):
            i += 1
            continue

        entry = float(closes[i])
        atr = float(atrs[i])
        sl_dist = atr * atr_sl_multiplier
        if sl_dist <= 0 or np.isnan(sl_dist):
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

        eff_spread = float(spread)
        if bar_spreads is not None and not np.isnan(bar_spreads[i]):
            eff_spread = max(eff_spread, float(bar_spreads[i]))
        entry_cost = (eff_spread + float(slippage) + float(commission_per_oz)) * position_size

        outcome_pnl = 0.0
        exit_idx = min(i + lookahead_bars, n - 1)
        timed_out = True
        gapped = False

        for j in range(i + 1, min(i + 1 + lookahead_bars, n)):
            high = float(highs[j])
            low = float(lows[j])
            bar_open = float(opens[j]) if opens is not None else entry

            if sig == 1:
                if gap_fill and bar_open <= stop_loss:
                    outcome_pnl = (bar_open - entry) * position_size
                    exit_idx = j
                    timed_out = False
                    gapped = True
                    break
                if low <= stop_loss:
                    outcome_pnl = -risk_amount
                    exit_idx = j
                    timed_out = False
                    break
                if high >= take_profit:
                    outcome_pnl = risk_amount * min_risk_reward
                    exit_idx = j
                    timed_out = False
                    break
            else:
                if gap_fill and bar_open >= stop_loss:
                    outcome_pnl = (entry - bar_open) * position_size
                    exit_idx = j
                    timed_out = False
                    gapped = True
                    break
                if high >= stop_loss:
                    outcome_pnl = -risk_amount
                    exit_idx = j
                    timed_out = False
                    break
                if low <= take_profit:
                    outcome_pnl = risk_amount * min_risk_reward
                    exit_idx = j
                    timed_out = False
                    break

        if timed_out:
            exit_price = float(closes[exit_idx])
            price_diff = (exit_price - entry) if sig == 1 else (entry - exit_price)
            outcome_pnl = price_diff * position_size
            timeout_trades += 1
        elif gapped:
            gap_exits += 1

        swap_cost = 0.0
        if swap_per_oz_per_day > 0 and ts_sec is not None:
            hold_days = max(0.0, (ts_sec[exit_idx] - ts_sec[i]) / 86400.0)
            swap_cost = float(swap_per_oz_per_day) * position_size * hold_days

        trade_cost = entry_cost + swap_cost
        total_costs += trade_cost
        outcome_pnl -= trade_cost

        balance += outcome_pnl
        trades += 1
        if sig == 1:
            buy_trades += 1
        else:
            sell_trades += 1

        if risk_amount > 0:
            r_multiples.append(outcome_pnl / risk_amount)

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
    expectancy_r = float(np.mean(r_multiples)) if r_multiples else 0.0
    return {
        "initial_balance": round(float(initial_balance), 2),
        "final_balance": round(balance, 2),
        "total_trades": trades,
        "buy_trades": buy_trades,
        "sell_trades": sell_trades,
        "timeout_trades": timeout_trades,
        "gap_exits": gap_exits,
        "win_rate_pct": round((wins / trades) * 100, 2) if trades else 0.0,
        "profit_factor": round(profit_factor, 2),
        "expectancy_r": round(expectancy_r, 4),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "total_costs": round(total_costs, 2),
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
