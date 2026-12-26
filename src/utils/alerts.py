import json
import os
from pathlib import Path
from urllib import error, request

from dotenv import load_dotenv

load_dotenv()

# Persistent deduplication so restarts never re-send the same candle alert
_ALERT_STORE_PATH = Path("data/journal/sent_alerts.json")
_SENT_ALERT_KEYS: set[str] = set()


def _load_alert_keys() -> None:
    if _ALERT_STORE_PATH.exists():
        try:
            data = json.loads(_ALERT_STORE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list):
                _SENT_ALERT_KEYS.update(str(k) for k in data[-500:])
        except Exception:
            pass


def _save_alert_keys() -> None:
    try:
        _ALERT_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
        trimmed = sorted(_SENT_ALERT_KEYS)[-500:]
        _ALERT_STORE_PATH.write_text(json.dumps(trimmed), encoding="utf-8")
    except Exception:
        pass


_load_alert_keys()


def get_telegram_credentials() -> tuple[str | None, str | None]:
    """Read Telegram bot token and chat ID from environment (.env)."""
    load_dotenv()
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_SYSTEM_CHAT_ID") or os.getenv("TELEGRAM_CHAT_ID")
    return (token.strip() if token else None), (chat_id.strip() if chat_id else None)


def format_trade_alert(
    signal: dict,
    timeframe: str = "5m",
    candle_time: str = "",
    symbol_label: str = "XAU/USD",
) -> str:
    """Format a clean, readable Telegram alert for an actionable Gold entry."""
    side = str(signal.get("side", "HOLD")).upper()
    badge = "🟢 BUY" if side == "BUY" else "🔴 SELL"
    entry = float(signal["entry"])
    sl = float(signal["stop_loss"])
    tp = float(signal["take_profit"])
    sl_dist = abs(entry - sl)
    tp_dist = abs(tp - entry)
    risk_amt = float(signal.get("risk_amount", 0.0))
    rr_str = str(signal.get("risk_reward", "1:2"))
    size = signal.get("position_size", 0.0)
    conf = signal.get("confidence", 0.0)
    reasons = signal.get("reasons", [])

    lines = [
        f"{badge} SIGNAL — {symbol_label} ({timeframe})",
        f"Candle: {candle_time}" if candle_time else "",
        f"Confidence: {conf}%",
        "",
        f"Entry: ${entry:.2f}",
        f"Stop Loss (SL): ${sl:.2f} (-${sl_dist:.2f})",
        f"Take Profit (TP): ${tp:.2f} (+${tp_dist:.2f})",
        f"R:R: {rr_str} | Size: {size} oz (Risk: ${risk_amt:.2f})",
    ]
    if reasons:
        lines.append("")
        lines.append("Reasons:")
        for r in reasons[:4]:
            lines.append(f"• {r}")

    return "\n".join(line for line in lines if line is not None).strip()


def send_telegram_message(text: str, timeout: int = 10) -> tuple[bool, str]:
    """Send a plain text message to the configured Telegram chat/group."""
    token, chat_id = get_telegram_credentials()
    if not token or not chat_id:
        return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_SYSTEM_CHAT_ID"

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({"chat_id": chat_id, "text": text}).encode("utf-8")
    req = request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            if body.get("ok"):
                return True, "sent"
            return False, str(body)
    except error.URLError as exc:
        return False, str(exc)
    except Exception as exc:
        return False, str(exc)


def send_trade_alert(
    signal: dict | None,
    timeframe: str = "5m",
    candle_time: str = "",
    symbol_label: str = "XAU/USD",
    deduplicate: bool = True,
) -> tuple[bool, str]:
    """Send a Telegram alert when an actionable BUY/SELL signal occurs (once per candle)."""
    if not signal or signal.get("side") not in ("BUY", "SELL"):
        return False, "not_actionable"

    alert_key = f"{symbol_label}|{timeframe}|{candle_time}|{signal['side']}"
    if deduplicate and alert_key in _SENT_ALERT_KEYS:
        return False, "duplicate_candle"

    msg = format_trade_alert(
        signal=signal,
        timeframe=timeframe,
        candle_time=candle_time,
        symbol_label=symbol_label,
    )
    ok, status = send_telegram_message(msg)
    if ok and deduplicate:
        _SENT_ALERT_KEYS.add(alert_key)
        _save_alert_keys()
    return ok, status
