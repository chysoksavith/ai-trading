"use client";

import {
  ArrowDownRight,
  ArrowUpRight,
  Copy,
  Minus,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { toast } from "sonner";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import type { PredictResponse } from "@/types/trading";

interface TradePlanPanelProps {
  data: PredictResponse | null;
  loading: boolean;
}

function summarizeGuardMessage(msg: string): string {
  if (msg.includes("< broker min")) {
    return "Lot size below 0.01 min — switch to Cent or raise balance.";
  }
  if (msg.includes("yfinance futures")) {
    return "Using yfinance feed (MT5 offline).";
  }
  if (msg.length > 90) {
    return `${msg.slice(0, 87)}...`;
  }
  return msg;
}

export function TradePlanPanel({ data, loading }: TradePlanPanelProps) {
  if (loading && !data) {
    return (
      <Card>
        <CardContent className="space-y-4 p-4">
          <Skeleton className="h-14 w-full" />
          <Skeleton className="h-28 w-full" />
          <Skeleton className="h-16 w-full" />
        </CardContent>
      </Card>
    );
  }

  if (!data) return null;

  const p = data.prediction;
  const rg = data.risk_guard;
  const isBuy = p.decision === "BUY";
  const isSell = p.decision === "SELL";

  const buyPct = p.probabilities.BUY;
  const sellPct = p.probabilities.SELL;
  const directionalTotal = buyPct + sellPct;
  const buyShare =
    directionalTotal > 0 ? (buyPct / directionalTotal) * 100 : 50;

  // Deduplicate blockers and warnings (never repeat min_lot_warning twice)
  const uniqueBlockers = Array.from(new Set(rg.blockers));
  if (
    p.min_lot_warning &&
    !uniqueBlockers.some((b) => b === p.min_lot_warning)
  ) {
    uniqueBlockers.push(p.min_lot_warning);
  }
  const uniqueWarnings = Array.from(new Set(rg.warnings)).filter(
    (w) => !uniqueBlockers.includes(w)
  );

  const copyLevel = (label: string, value: string) => {
    navigator.clipboard.writeText(value);
    toast.success(`Copied ${label}: ${value}`);
  };

  return (
    <Card>
      <CardContent className="space-y-5 p-4">
        {/* Signal Header */}
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div
              className={`flex h-9 w-9 items-center justify-center rounded-lg ${
                isBuy
                  ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                  : isSell
                    ? "bg-rose-500/15 text-rose-600 dark:text-rose-400"
                    : "bg-muted text-muted-foreground"
              }`}
            >
              {isBuy ? (
                <ArrowUpRight className="h-5 w-5" />
              ) : isSell ? (
                <ArrowDownRight className="h-5 w-5" />
              ) : (
                <Minus className="h-5 w-5" />
              )}
            </div>
            <div>
              <div className="text-base font-semibold leading-none tracking-tight">
                {p.decision}
              </div>
              <div className="mt-1 text-xs text-muted-foreground">
                {p.is_actionable ? p.risk_reward : `Bias ${p.lean_side} · ${p.risk_reward}`}
              </div>
            </div>
          </div>

          <div className="font-mono text-xl font-bold tabular-nums">
            {p.confidence.toFixed(1)}%
          </div>
        </div>

        {/* Clean 2-side Directional Bar */}
        <div className="space-y-1.5">
          <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-muted">
            <div
              className="bg-emerald-500 transition-all"
              style={{ width: `${buyShare}%` }}
            />
            <div
              className="bg-rose-500 transition-all"
              style={{ width: `${100 - buyShare}%` }}
            />
          </div>
          <div className="flex justify-between font-mono text-[11px] tabular-nums">
            <span className="text-emerald-600 dark:text-emerald-400">
              BUY {buyPct.toFixed(0)}%
            </span>
            <span className="text-rose-600 dark:text-rose-400">
              SELL {sellPct.toFixed(0)}%
            </span>
          </div>
        </div>

        <Separator />

        {/* Clean Levels List (Click to Copy) */}
        <div className="space-y-1.5">
          {(
            [
              {
                label: "Entry",
                value: p.entry.toFixed(2),
                color: "text-amber-600 dark:text-amber-400",
              },
              {
                label: "Stop Loss",
                value: p.stop_loss.toFixed(2),
                color: "text-rose-600 dark:text-rose-400",
              },
              {
                label: "Take Profit",
                value: p.take_profit.toFixed(2),
                color: "text-emerald-600 dark:text-emerald-400",
              },
            ] as const
          ).map((row) => (
            <Button
              key={row.label}
              type="button"
              variant="outline"
              onClick={() => copyLevel(row.label, row.value)}
              className="group h-auto w-full justify-between bg-muted/30 px-3 py-2 font-normal hover:bg-muted/60"
            >
              <span className="text-xs text-muted-foreground">{row.label}</span>
              <span className="flex items-center gap-2 font-mono text-sm font-semibold tabular-nums">
                <span className={row.color}>{row.value}</span>
                <Copy className="h-3 w-3 text-muted-foreground/50 opacity-0 transition group-hover:opacity-100" />
              </span>
            </Button>
          ))}
        </div>

        {/* 3-Stat Position Summary */}
        <div className="grid grid-cols-3 divide-x rounded-md border bg-muted/20 py-2 text-center font-mono text-xs tabular-nums">
          <div className="px-2">
            <div className="font-sans text-[11px] text-muted-foreground">
              Lots
            </div>
            <div className="mt-0.5 font-semibold">{p.mt5_lots.toFixed(2)}</div>
          </div>
          <div className="px-2">
            <div className="font-sans text-[11px] text-muted-foreground">
              Risk
            </div>
            <div className="mt-0.5 font-semibold text-rose-600 dark:text-rose-400">
              -${p.actual_risk_amount.toFixed(2)}
            </div>
          </div>
          <div className="px-2">
            <div className="font-sans text-[11px] text-muted-foreground">
              Target
            </div>
            <div className="mt-0.5 font-semibold text-emerald-600 dark:text-emerald-400">
              +${p.potential_profit.toFixed(2)}
            </div>
          </div>
        </div>

        {/* Compact Guard Status (Deduplicated & Concise) */}
        <div className="space-y-2 pt-0.5">
          <div className="flex items-center justify-between text-xs">
            <span className="flex items-center gap-1.5 text-muted-foreground">
              {rg.allowed ? (
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
              ) : (
                <ShieldAlert className="h-3.5 w-3.5 text-rose-600 dark:text-rose-400" />
              )}
              Guard
            </span>
            <Badge
              variant={rg.allowed ? "secondary" : "destructive"}
              className="font-mono text-[10px] px-1.5 py-0"
            >
              {rg.status}
            </Badge>
          </div>

          {uniqueBlockers.map((msg, i) => (
            <Alert
              key={`b-${i}`}
              variant="destructive"
              title={msg}
              className="py-2 px-3"
            >
              <AlertDescription className="text-xs leading-snug">
                {summarizeGuardMessage(msg)}
              </AlertDescription>
            </Alert>
          ))}

          {uniqueWarnings.map((msg, i) => (
            <p
              key={`w-${i}`}
              title={msg}
              className="text-[11px] leading-snug text-muted-foreground"
            >
              {summarizeGuardMessage(msg)}
            </p>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}
