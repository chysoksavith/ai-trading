"use client";

import { useState } from "react";
import { Plus } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { recordTradeOutcome } from "@/lib/api";
import type { JournalResponse, PredictResponse } from "@/types/trading";

interface MarketIntelligenceProps {
  data: PredictResponse | null;
  journal: JournalResponse | null;
  onOutcomeLogged: () => void;
}

export function MarketIntelligence({
  data,
  journal,
  onOutcomeLogged,
}: MarketIntelligenceProps) {
  const [logOpen, setLogOpen] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [outcomePct, setOutcomePct] = useState("1.0");
  const [pnlUsd, setPnlUsd] = useState("");
  const [side, setSide] = useState("BUY");
  const [exitReason, setExitReason] = useState("tp_hit");

  if (!data) return null;

  const p = data.prediction;
  const m5 = data.m5_entry;
  const jr = journal?.risk_summary ?? data.journal_risk;
  const events = journal?.events ?? [];
  const winRate =
    jr.closed_trades > 0 ? (jr.wins / jr.closed_trades) * 100 : 0;

  const handleLogOutcome = async () => {
    const pct = Number(outcomePct);
    if (Number.isNaN(pct)) {
      toast.error("Enter a valid percentage.");
      return;
    }
    setSubmitting(true);
    try {
      await recordTradeOutcome({
        outcome_pct: pct,
        pnl_usd: pnlUsd.trim() ? Number(pnlUsd) : null,
        side,
        exit_reason: exitReason,
      });
      toast.success("Outcome saved");
      setLogOpen(false);
      onOutcomeLogged();
    } catch (err) {
      toast.error(
        err instanceof Error ? err.message : "Failed to save outcome"
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Card className="py-0 gap-0">
      <Tabs defaultValue="overview" className="w-full">
        <div className="flex items-center justify-between border-b px-3.5 py-2">
          <TabsList className="h-8">
            <TabsTrigger value="overview" className="text-xs px-3">
              Overview
            </TabsTrigger>
            <TabsTrigger value="journal" className="text-xs px-3">
              Journal
            </TabsTrigger>
          </TabsList>

          <Dialog open={logOpen} onOpenChange={setLogOpen}>
            <DialogTrigger
              render={
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-7 gap-1 px-2 text-xs text-muted-foreground hover:text-foreground"
                />
              }
            >
              <Plus className="h-3.5 w-3.5" />
              Log Trade
            </DialogTrigger>
            <DialogContent className="sm:max-w-[360px]">
              <DialogHeader>
                <DialogTitle>Log Trade Outcome</DialogTitle>
                <DialogDescription>
                  Updates daily P&amp;L and loss cooldown stats.
                </DialogDescription>
              </DialogHeader>
              <div className="grid gap-3 py-2">
                <div className="grid grid-cols-2 gap-3">
                  <div className="space-y-1.5">
                    <Label htmlFor="outcomePct">Outcome (%)</Label>
                    <Input
                      id="outcomePct"
                      type="number"
                      step="0.1"
                      value={outcomePct}
                      onChange={(e) => setOutcomePct(e.target.value)}
                      className="font-mono"
                    />
                  </div>
                  <div className="space-y-1.5">
                    <Label htmlFor="pnlUsd">P&amp;L ($)</Label>
                    <Input
                      id="pnlUsd"
                      type="number"
                      step="0.01"
                      value={pnlUsd}
                      onChange={(e) => setPnlUsd(e.target.value)}
                      placeholder="Optional"
                      className="font-mono"
                    />
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div className="space-y-1.5">
                    <Label htmlFor="side">Side</Label>
                    <Select
                      value={side}
                      onValueChange={(val) => {
                        if (val) setSide(val);
                      }}
                    >
                      <SelectTrigger id="side">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="BUY">BUY</SelectItem>
                        <SelectItem value="SELL">SELL</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-1.5">
                    <Label htmlFor="exitReason">Exit</Label>
                    <Select
                      value={exitReason}
                      onValueChange={(val) => {
                        if (val) setExitReason(val);
                      }}
                    >
                      <SelectTrigger id="exitReason">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="tp_hit">TP Hit</SelectItem>
                        <SelectItem value="sl_hit">SL Hit</SelectItem>
                        <SelectItem value="manual">Manual</SelectItem>
                        <SelectItem value="breakeven">Breakeven</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                </div>
              </div>
              <DialogFooter>
                <Button variant="outline" onClick={() => setLogOpen(false)}>
                  Cancel
                </Button>
                <Button onClick={handleLogOutcome} disabled={submitting}>
                  {submitting ? "Saving..." : "Save"}
                </Button>
              </DialogFooter>
            </DialogContent>
          </Dialog>
        </div>

        <CardContent className="p-4">
          <TabsContent value="overview" className="mt-0 space-y-4">
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 font-mono text-xs">
              <div className="rounded-md bg-muted/50 px-3 py-2">
                <div className="font-sans text-[11px] text-muted-foreground">
                  M5 Entry
                </div>
                <div className="mt-0.5 font-semibold">
                  {m5?.status || "NO_DATA"}
                  {m5?.trigger ? ` · ${m5.trigger}` : ""}
                </div>
              </div>
              <div className="rounded-md bg-muted/50 px-3 py-2">
                <div className="font-sans text-[11px] text-muted-foreground">
                  Trend (1H / 4H)
                </div>
                <div className="mt-0.5 font-semibold">
                  {p.h1_trend} / {p.h4_trend}
                </div>
              </div>
              <div className="rounded-md bg-muted/50 px-3 py-2">
                <div className="font-sans text-[11px] text-muted-foreground">
                  RSI (14)
                </div>
                <div className="mt-0.5 font-semibold">{p.rsi.toFixed(1)}</div>
              </div>
              <div className="rounded-md bg-muted/50 px-3 py-2">
                <div className="font-sans text-[11px] text-muted-foreground">
                  Volatility
                </div>
                <div className="mt-0.5 font-semibold">
                  {p.atr_ratio.toFixed(2)}x ATR
                </div>
              </div>
            </div>

            <ul className="space-y-1.5 text-xs text-muted-foreground">
              {p.reasons.map((reason, idx) => (
                <li key={idx} className="flex items-start gap-2">
                  <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-amber-500" />
                  <span>{reason}</span>
                </li>
              ))}
            </ul>
          </TabsContent>

          <TabsContent value="journal" className="mt-0 space-y-3">
            <div className="flex flex-wrap items-center gap-4 font-mono text-xs text-muted-foreground">
              <span>
                Today{" "}
                <strong
                  className={
                    jr.today_pnl_pct >= 0
                      ? "text-emerald-600 dark:text-emerald-400"
                      : "text-rose-600 dark:text-rose-400"
                  }
                >
                  {jr.today_pnl_pct >= 0 ? "+" : ""}
                  {jr.today_pnl_pct.toFixed(2)}%
                </strong>
              </span>
              <span>
                Win Rate{" "}
                <strong className="text-foreground">
                  {winRate.toFixed(0)}%
                </strong>
              </span>
              <span>
                Trades{" "}
                <strong className="text-foreground">{jr.closed_trades}</strong>
              </span>
              <span>
                Loss Streak{" "}
                <strong className="text-foreground">
                  {jr.consecutive_losses}
                </strong>
              </span>
            </div>

            <ScrollArea className="h-[190px] rounded-md border">
              <Table>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead className="text-xs">Time</TableHead>
                    <TableHead className="text-xs">Side</TableHead>
                    <TableHead className="text-xs">Entry</TableHead>
                    <TableHead className="text-right text-xs">Result</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody className="font-mono text-xs">
                  {events.length === 0 ? (
                    <TableRow>
                      <TableCell
                        colSpan={4}
                        className="h-20 text-center font-sans text-muted-foreground"
                      >
                        No journal entries yet.
                      </TableCell>
                    </TableRow>
                  ) : (
                    events.map((ev, i) => {
                      const sideStr = String(
                        ev.side || ev.decision || "—"
                      ).toUpperCase();
                      const timeStr = String(
                        ev.closed_at_utc || ev.logged_at_utc || "—"
                      )
                        .replace("T", " ")
                        .slice(0, 16);
                      const hasOutcome =
                        ev.outcome_pct !== null && ev.outcome_pct !== undefined;
                      return (
                        <TableRow key={`${ev.event_key || i}`}>
                          <TableCell className="text-muted-foreground">
                            {timeStr}
                          </TableCell>
                          <TableCell
                            className={
                              sideStr === "BUY"
                                ? "text-emerald-600 dark:text-emerald-400"
                                : sideStr === "SELL"
                                  ? "text-rose-600 dark:text-rose-400"
                                  : "text-muted-foreground"
                            }
                          >
                            {sideStr}
                          </TableCell>
                          <TableCell>
                            {typeof ev.entry === "number"
                              ? ev.entry.toFixed(2)
                              : "—"}
                          </TableCell>
                          <TableCell className="text-right">
                            {hasOutcome ? (
                              <span
                                className={
                                  Number(ev.outcome_pct) >= 0
                                    ? "text-emerald-600 dark:text-emerald-400"
                                    : "text-rose-600 dark:text-rose-400"
                                }
                              >
                                {Number(ev.outcome_pct) >= 0 ? "+" : ""}
                                {Number(ev.outcome_pct).toFixed(2)}%
                              </span>
                            ) : (
                              <span className="text-muted-foreground">—</span>
                            )}
                          </TableCell>
                        </TableRow>
                      );
                    })
                  )}
                </TableBody>
              </Table>
            </ScrollArea>
          </TabsContent>
        </CardContent>
      </Tabs>
    </Card>
  );
}
