"""Live trading risk guardrails and persistent signal/outcome audit journal for demo/live safety."""
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import REPO_ROOT

JOURNAL_DIR = REPO_ROOT / "data" / "journal"
SIGNALS_LOG_PATH = JOURNAL_DIR / "signals.jsonl"


def check_gold_market_hours(now_utc: pd.Timestamp | datetime | None = None) -> tuple[bool, str | None]:
    """Check whether Spot Gold (XAU/USD) is closed (weekend) or inside daily MT5 rollover.

    Returns (is_closed_or_rollover, reason_message).
    - Weekend close: Friday >= 20:45 UTC through Sunday < 22:05 UTC.
    - Daily rollover: Mon-Thu 21:00-22:05 UTC (illiquid spreads & swap charge).
    """
    ts = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")

    dow = int(ts.day_of_week)  # 0=Mon ... 4=Fri, 5=Sat, 6=Sun
    hm = int(ts.hour) * 60 + int(ts.minute)

    if dow == 5:
        return True, "Market closed (Saturday weekend)."
    if dow == 6 and hm < (22 * 60 + 5):
        return True, "Market closed (Sunday pre-open before 22:05 UTC)."
    if dow == 4 and hm >= (20 * 60 + 45):
        return True, "Friday market close protection (after 20:45 UTC — avoid weekend gaps)."
    if dow in (0, 1, 2, 3) and (21 * 60) <= hm < (22 * 60 + 5):
        return True, "Daily Gold rollover window (21:00–22:05 UTC — wide broker spreads)."
    return False, None


def evaluate_risk_guards(
    *,
    spot_spread: float | None = None,
    max_spread_usd: float = 0.80,
    atr_ratio: float = 1.0,
    max_atr_ratio: float = 2.5,
    in_session: bool = True,
    daily_loss_pct: float = 0.0,
    max_daily_loss_pct: float = 1.0,
    consecutive_losses: int = 0,
    max_consecutive_losses: int = 3,
    is_weekend_closed: bool = False,
    market_close_reason: str | None = None,
    is_size_valid: bool = True,
    min_lot_warning: str | None = None,
    entry_drift_atr: float | None = None,
    max_entry_drift_atr: float | None = None,
    feed_blocker: str | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Check pre-trade safety guardrails before allowing an actionable BUY/SELL entry."""
    blockers: list[str] = []
    warn_list: list[str] = list(warnings or [])

    if is_weekend_closed:
        blockers.append(market_close_reason or "Market appears closed (weekend/holiday).")
    if not in_session:
        blockers.append("Outside London/NY active session (14:00–03:00 ICT).")
    if feed_blocker:
        blockers.append(feed_blocker)
    if spot_spread is not None and spot_spread > max_spread_usd:
        blockers.append(f"Spread spike: ${spot_spread:.2f} > max ${max_spread_usd:.2f}/oz.")
    if atr_ratio > max_atr_ratio:
        blockers.append(f"Abnormal volatility spike (news risk): {atr_ratio:.2f}x > max {max_atr_ratio:.2f}x ATR.")
    if not is_size_valid:
        blockers.append(min_lot_warning or "Calculated MT5 lot size is below broker minimum (risk would exceed budget).")
    if (
        entry_drift_atr is not None
        and max_entry_drift_atr is not None
        and entry_drift_atr > max_entry_drift_atr
    ):
        blockers.append(
            f"Entry chase protection: price drifted {entry_drift_atr:.2f}x H1 ATR > max {max_entry_drift_atr:.2f}x."
        )
    if daily_loss_pct >= max_daily_loss_pct:
        blockers.append(f"Daily loss limit hit: -{daily_loss_pct:.2f}% >= -{max_daily_loss_pct:.2f}%.")
    if consecutive_losses >= max_consecutive_losses:
        blockers.append(f"Cooldown active: {consecutive_losses} consecutive losses.")

    return {
        "allowed": len(blockers) == 0,
        "status": "OK" if not blockers else "BLOCKED",
        "blockers": blockers,
        "warnings": warn_list,
        "limits": {
            "max_spread_usd": max_spread_usd,
            "max_atr_ratio": max_atr_ratio,
            "max_daily_loss_pct": max_daily_loss_pct,
            "max_consecutive_losses": max_consecutive_losses,
            "max_entry_drift_atr": max_entry_drift_atr,
        },
    }


def log_signal_event(
    record: dict[str, Any],
    log_path: str | Path | None = None,
) -> bool:
    """Append an actionable signal event to JSONL audit log (deduplicated by event_key)."""
    path = Path(log_path if log_path is not None else SIGNALS_LOG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    event_key = record.get("event_key")

    if event_key and path.exists():
        try:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    existing = json.loads(line)
                    if existing.get("event_key") == event_key:
                        return False
        except Exception:
            pass

    payload = {
        "logged_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        **record,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")
    return True


def record_trade_outcome(
    *,
    outcome_pct: float,
    pnl_usd: float | None = None,
    event_key: str | None = None,
    side: str | None = None,
    exit_reason: str = "manual",
    mt5_ticket: int | None = None,
    closed_at_utc: str | None = None,
    log_path: str | Path | None = None,
) -> bool:
    """Persist a closed trade outcome so daily-loss and consecutive-loss guardrails activate."""
    closed_ts = closed_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    key = event_key or (
        f"MT5_DEAL|{mt5_ticket}" if mt5_ticket is not None else f"MANUAL|{closed_ts}|{outcome_pct:.4f}"
    )
    record: dict[str, Any] = {
        "event_key": key,
        "record_type": "trade_outcome",
        "closed_at_utc": closed_ts,
        "outcome_pct": round(float(outcome_pct), 4),
        "pnl_usd": round(float(pnl_usd), 2) if pnl_usd is not None else None,
        "side": side,
        "exit_reason": exit_reason,
        "mt5_ticket": mt5_ticket,
    }
    return log_signal_event(record, log_path=log_path)


def sync_mt5_closed_deals(
    deals: list[dict[str, Any]],
    account_balance: float,
    log_path: str | Path | None = None,
) -> int:
    """Ingest closed MT5 deals pushed by `mt5_bridge.mq5` into the audit journal (deduped by ticket)."""
    if not deals or account_balance <= 0:
        return 0
    added = 0
    for d in sorted(deals, key=lambda item: str(item.get("close_time_utc", ""))):
        ticket = d.get("ticket")
        profit = d.get("profit_usd")
        if ticket is None or profit is None:
            continue
        profit_val = float(profit)
        outcome_pct = (profit_val / float(account_balance)) * 100.0
        ok = record_trade_outcome(
            outcome_pct=outcome_pct,
            pnl_usd=profit_val,
            event_key=f"MT5_DEAL|{ticket}",
            side=d.get("side"),
            exit_reason=str(d.get("reason", "mt5_sync")),
            mt5_ticket=int(ticket),
            closed_at_utc=str(d.get("close_time_utc", "")) or None,
            log_path=log_path,
        )
        if ok:
            added += 1
    return added


def load_recent_journal_events(
    limit: int = 20,
    log_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return the most recent signal audit records (newest first)."""
    path = Path(log_path if log_path is not None else SIGNALS_LOG_PATH)
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    events.append(json.loads(line))
    except Exception:
        return []
    return list(reversed(events[-limit:]))


def summarize_journal_risk(
    log_path: str | Path | None = None,
    today_utc: str | None = None,
) -> dict[str, Any]:
    """Compute today's realized loss % and consecutive losses from logged demo/live outcomes."""
    path = Path(log_path if log_path is not None else SIGNALS_LOG_PATH)
    if not path.exists():
        return {"daily_loss_pct": 0.0, "consecutive_losses": 0, "closed_trades": 0, "wins": 0, "today_pnl_pct": 0.0}

    today_str = today_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    closed: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("outcome_pct") is not None:
                    closed.append(row)
    except Exception:
        return {"daily_loss_pct": 0.0, "consecutive_losses": 0, "closed_trades": 0, "wins": 0, "today_pnl_pct": 0.0}

    closed.sort(key=lambda r: str(r.get("closed_at_utc") or r.get("logged_at_utc") or ""))

    today_pnl = sum(
        float(r["outcome_pct"])
        for r in closed
        if str(r.get("closed_at_utc") or r.get("logged_at_utc") or "").startswith(today_str)
    )
    consec_losses = 0
    for r in reversed(closed):
        if float(r["outcome_pct"]) < 0:
            consec_losses += 1
        else:
            break
    wins = sum(1 for r in closed if float(r["outcome_pct"]) > 0)
    return {
        "daily_loss_pct": round(max(0.0, -today_pnl), 3),
        "today_pnl_pct": round(today_pnl, 3),
        "consecutive_losses": consec_losses,
        "closed_trades": len(closed),
        "wins": wins,
    }
