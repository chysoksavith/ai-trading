"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, RefreshCw } from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { HeaderBar } from "@/components/trading/header-bar";
import { MarketIntelligence } from "@/components/trading/market-intelligence";
import { PriceChart } from "@/components/trading/price-chart";
import { TradePlanPanel } from "@/components/trading/trade-plan-panel";
import { fetchJournal, fetchLiveQuote, fetchPrediction } from "@/lib/api";
import type {
  JournalResponse,
  PredictResponse,
  SpotQuote,
  TerminalSettings,
} from "@/types/trading";

const DEFAULT_SETTINGS: TerminalSettings = {
  symbol: "GC=F",
  balance: 1000,
  riskPct: 0.5,
  thresholdPct: 58,
  accountType: "auto",
  autoRefresh: true,
};

export function TradingTerminal() {
  const [settings, setSettings] = useState<TerminalSettings>(DEFAULT_SETTINGS);
  const [data, setData] = useState<PredictResponse | null>(null);
  const [journal, setJournal] = useState<JournalResponse | null>(null);
  const [liveQuote, setLiveQuote] = useState<SpotQuote | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const quoteInFlightRef = useRef(false);

  const loadAll = useCallback(
    async (cfg: TerminalSettings, signal?: AbortSignal) => {
      setLoading(true);
      setError(null);
      try {
        const [predRes, journalRes] = await Promise.all([
          fetchPrediction(cfg, true, signal),
          fetchJournal(25, signal).catch(() => null),
        ]);
        if (signal?.aborted) return;
        setData(predRes);
        if (journalRes) setJournal(journalRes);
        if (predRes.spot_quote) setLiveQuote(predRes.spot_quote);
      } catch (err) {
        if (signal?.aborted) return;
        setError(
          err instanceof Error
            ? err.message
            : "Cannot connect to FastAPI backend on port 8000."
        );
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    []
  );

  // Initial load & reload when settings change (cancels duplicate dev StrictMode fetch)
  useEffect(() => {
    const controller = new AbortController();
    loadAll(settings, controller.signal);
    return () => controller.abort();
  }, [settings, loadAll]);

  // Auto-refresh full prediction every 45 seconds (aligned with backend cache TTL)
  useEffect(() => {
    if (!settings.autoRefresh) return;
    const id = setInterval(() => {
      loadAll(settings);
    }, 45_000);
    return () => clearInterval(id);
  }, [settings, loadAll]);

  // Non-overlapping live quote polling every 4 seconds
  useEffect(() => {
    if (!settings.autoRefresh) return;
    const id = setInterval(async () => {
      if (quoteInFlightRef.current) return;
      quoteInFlightRef.current = true;
      try {
        const res = await fetchLiveQuote();
        if (res.ok && res.quote) {
          setLiveQuote(res.quote);
        }
      } catch {
        // Ignore transient quote tick failures
      } finally {
        quoteInFlightRef.current = false;
      }
    }, 4_000);
    return () => clearInterval(id);
  }, [settings.autoRefresh]);

  return (
    <div className="min-h-screen w-full bg-background text-foreground flex flex-col">
      <HeaderBar
        data={data}
        liveQuote={liveQuote}
        settings={settings}
        loading={loading}
        onRefresh={() => loadAll(settings)}
        onUpdateSettings={setSettings}
      />

      <main className="w-full flex-1 px-4 py-4 lg:px-6">
        {error && (
          <Alert variant="destructive" className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <AlertDescription className="text-sm">
                {error} — Start FastAPI:{" "}
                <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs text-foreground">
                  PYTHONPATH=apps/backend .venv/bin/uvicorn src.api.app:app --reload --port 8000
                </code>
              </AlertDescription>
            </div>
            <Button
              variant="outline"
              size="sm"
              onClick={() => loadAll(settings)}
              className="gap-1.5"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry
            </Button>
          </Alert>
        )}

        <div className="grid w-full grid-cols-1 gap-4 xl:grid-cols-12">
          {/* Left 9 cols: Full-width Chart + Overview/Journal */}
          <div className="space-y-4 xl:col-span-9">
            <PriceChart data={data} liveQuote={liveQuote} loading={loading} />
            <MarketIntelligence
              data={data}
              journal={journal}
              onOutcomeLogged={() => loadAll(settings)}
            />
          </div>

          {/* Right 3 cols: Trade Plan & Safety Guard */}
          <div className="xl:col-span-3">
            <TradePlanPanel data={data} loading={loading} />
          </div>
        </div>
      </main>
    </div>
  );
}
