import type {
  JournalResponse,
  PredictResponse,
  QuoteResponse,
  TerminalSettings,
} from "@/types/trading";

export async function fetchPrediction(
  settings: TerminalSettings,
  refresh = true,
  signal?: AbortSignal
): Promise<PredictResponse> {
  const params = new URLSearchParams({
    symbol: settings.symbol,
    balance: String(settings.balance),
    risk_pct: String(settings.riskPct),
    threshold_pct: String(settings.thresholdPct),
    account_type: settings.accountType,
    refresh: String(refresh),
  });
  const res = await fetch(`/api/predict?${params.toString()}`, {
    cache: "no-store",
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Prediction request failed (${res.status})`);
  }
  return res.json();
}

export async function fetchLiveQuote(
  signal?: AbortSignal
): Promise<QuoteResponse> {
  const res = await fetch("/api/quote", { cache: "no-store", signal });
  if (!res.ok) {
    throw new Error(`Quote request failed (${res.status})`);
  }
  return res.json();
}

export async function fetchJournal(
  limit = 25,
  signal?: AbortSignal
): Promise<JournalResponse> {
  const res = await fetch(`/api/journal?limit=${limit}`, {
    cache: "no-store",
    signal,
  });
  if (!res.ok) {
    throw new Error(`Journal request failed (${res.status})`);
  }
  return res.json();
}

export async function recordTradeOutcome(payload: {
  outcome_pct: number;
  pnl_usd?: number | null;
  side?: string | null;
  exit_reason?: string;
}): Promise<{ ok: boolean }> {
  const res = await fetch("/api/journal/outcome", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Failed to log outcome (${res.status})`);
  }
  return res.json();
}

export async function sendTestTelegramAlert(): Promise<{
  ok: boolean;
  status: string;
}> {
  const res = await fetch("/api/test-alert", { method: "POST" });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Alert failed (${res.status})`);
  }
  return res.json();
}
