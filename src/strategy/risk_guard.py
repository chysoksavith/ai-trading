"""Live trading risk guardrails and persistent signal audit journal for demo/live safety."""
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

JOURNAL_DIR = Path("data/journal")
SIGNALS_LOG_PATH = JOURNAL_DIR / "signals.jsonl"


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
) -> dict[str, Any]:
    """Check pre-trade safety guardrails before allowing an actionable BUY/SELL entry."""
    blockers: list[str] = []

    if is_weekend_closed:
        blockers.append("Market appears closed (weekend/holiday).")
    if not in_session:
        blockers.append("Outside London/NY active session (14:00–03:00 ICT).")
    if spot_spread is not None and spot_spread > max_spread_usd:
        blockers.append(f"Spread spike: ${spot_spread:.2f} > max ${max_spread_usd:.2f}/oz.")
    if atr_ratio > max_atr_ratio:
        blockers.append(f"Abnormal volatility spike (news risk): {atr_ratio:.2f}x > max {max_atr_ratio:.2f}x ATR.")
    if daily_loss_pct >= max_daily_loss_pct:
        blockers.append(f"Daily loss limit hit: -{daily_loss_pct:.2f}% >= -{max_daily_loss_pct:.2f}%.")
    if consecutive_losses >= max_consecutive_losses:
        blockers.append(f"Cooldown active: {consecutive_losses} consecutive losses.")

    return {
        "allowed": len(blockers) == 0,
        "status": "OK" if not blockers else "BLOCKED",
        "blockers": blockers,
        "limits": {
            "max_spread_usd": max_spread_usd,
            "max_atr_ratio": max_atr_ratio,
            "max_daily_loss_pct": max_daily_loss_pct,
            "max_consecutive_losses": max_consecutive_losses,
        },
    }


def log_signal_event(
    record: dict[str, Any],
    log_path: str | Path = SIGNALS_LOG_PATH,
) -> bool:
    """Append an actionable signal event to JSONL audit log (deduplicated by event_key)."""
    path = Path(log_path)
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


def load_recent_journal_events(
    limit: int = 20,
    log_path: str | Path = SIGNALS_LOG_PATH,
) -> list[dict[str, Any]]:
    """Return the most recent signal audit records (newest first)."""
    path = Path(log_path)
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


def summarize_journal_risk(log_path: str | Path = SIGNALS_LOG_PATH) -> dict[str, Any]:
    """Compute today's realized loss % and consecutive losses from logged demo/live outcomes."""
    path = Path(log_path)
    if not path.exists():
        return {"daily_loss_pct": 0.0, "consecutive_losses": 0, "closed_trades": 0, "wins": 0}

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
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
        return {"daily_loss_pct": 0.0, "consecutive_losses": 0, "closed_trades": 0, "wins": 0}

    today_pnl = sum(
        float(r["outcome_pct"])
        for r in closed
        if str(r.get("logged_at_utc", "")).startswith(today_str)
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
        "consecutive_losses": consec_losses,
        "closed_trades": len(closed),
        "wins": wins,
    }
