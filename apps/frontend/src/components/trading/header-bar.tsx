"use client";

import { useState } from "react";
import { Bell, Moon, RefreshCw, Settings2, Sun } from "lucide-react";
import { useTheme } from "next-themes";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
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
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Switch } from "@/components/ui/switch";
import { sendTestTelegramAlert } from "@/lib/api";
import type {
  PredictResponse,
  SpotQuote,
  TerminalSettings,
} from "@/types/trading";

interface HeaderBarProps {
  data: PredictResponse | null;
  liveQuote: SpotQuote | null;
  settings: TerminalSettings;
  loading: boolean;
  onRefresh: () => void;
  onUpdateSettings: (next: TerminalSettings) => void;
}

export function HeaderBar({
  data,
  liveQuote,
  settings,
  loading,
  onRefresh,
  onUpdateSettings,
}: HeaderBarProps) {
  const { resolvedTheme, setTheme } = useTheme();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [draft, setDraft] = useState<TerminalSettings>(settings);
  const [testingAlert, setTestingAlert] = useState(false);

  const quote = liveQuote ?? data?.spot_quote ?? null;
  const price = quote?.mid ?? data?.prediction.close ?? null;
  const changePct = data?.change_pct ?? 0;
  const isPositive = changePct >= 0;

  const handleOpenSettings = (open: boolean) => {
    if (open) setDraft(settings);
    setSettingsOpen(open);
  };

  const handleSaveSettings = () => {
    onUpdateSettings({
      ...draft,
      balance: Math.max(10, Number(draft.balance) || 1000),
      riskPct: Math.min(10, Math.max(0.1, Number(draft.riskPct) || 0.5)),
      thresholdPct: Math.min(
        95,
        Math.max(20, Number(draft.thresholdPct) || 58)
      ),
    });
    setSettingsOpen(false);
    toast.success("Settings saved");
  };

  const handleTestAlert = async () => {
    setTestingAlert(true);
    try {
      const res = await sendTestTelegramAlert();
      toast.success(`Telegram alert sent (${res.status})`);
    } catch (err) {
      toast.error(
        err instanceof Error ? err.message : "Failed to send Telegram alert"
      );
    } finally {
      setTestingAlert(false);
    }
  };

  const toggleTheme = () => {
    setTheme(resolvedTheme === "dark" ? "light" : "dark");
  };

  return (
    <header className="sticky top-0 z-30 w-full border-b bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/80">
      <div className="flex w-full items-center justify-between gap-4 px-4 py-2.5 lg:px-6">
        {/* Left: Symbol + Live Price */}
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-amber-500" />
            <span className="text-sm font-semibold tracking-tight">
              XAU/USD
            </span>
          </div>

          <div className="flex items-baseline gap-2.5 font-mono tabular-nums">
            <span className="text-lg font-bold">
              {price !== null ? price.toFixed(2) : "—"}
            </span>
            {data && (
              <span
                className={`text-xs font-medium ${
                  isPositive
                    ? "text-emerald-600 dark:text-emerald-400"
                    : "text-rose-600 dark:text-rose-400"
                }`}
              >
                {isPositive ? "+" : ""}
                {changePct.toFixed(2)}%
              </span>
            )}
          </div>

          {quote && (
            <div className="hidden items-center gap-3 font-mono text-xs text-muted-foreground tabular-nums md:flex">
              <span>
                B <span className="text-foreground">{quote.bid.toFixed(2)}</span>
              </span>
              <span>
                A <span className="text-foreground">{quote.ask.toFixed(2)}</span>
              </span>
              <span>
                Spd{" "}
                <span className="text-amber-600 dark:text-amber-400">
                  {quote.spread.toFixed(2)}
                </span>
              </span>
            </div>
          )}
        </div>

        {/* Right: Status + Theme + Controls */}
        <div className="flex items-center gap-2">
          <div className="hidden items-center gap-1.5 pr-1 sm:flex">
            <Badge variant="outline" className="font-normal text-xs gap-1.5">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  data?.mt5_connected ? "bg-emerald-500" : "bg-amber-500"
                }`}
              />
              {data?.mt5_connected ? "MT5" : data?.source || "Live"}
            </Badge>
            {data && (
              <Badge variant="secondary" className="font-normal text-xs">
                {data.in_session ? "Session" : "Off-Hours"}
              </Badge>
            )}
          </div>

          <Button
            variant="ghost"
            size="icon"
            className="h-8 w-8"
            onClick={toggleTheme}
            title="Toggle light/dark mode"
          >
            <Sun className="h-4 w-4 scale-100 rotate-0 transition-all dark:scale-0 dark:-rotate-90" />
            <Moon className="absolute h-4 w-4 scale-0 rotate-90 transition-all dark:scale-100 dark:rotate-0" />
            <span className="sr-only">Toggle theme</span>
          </Button>

          <Button
            variant="ghost"
            size="icon"
            className="h-8 w-8"
            onClick={onRefresh}
            disabled={loading}
            title="Refresh"
          >
            <RefreshCw
              className={`h-4 w-4 ${loading ? "animate-spin" : ""}`}
            />
          </Button>

          <Dialog open={settingsOpen} onOpenChange={handleOpenSettings}>
            <DialogTrigger
              render={
                <Button
                  variant="outline"
                  size="sm"
                  className="h-8 gap-1.5 px-2.5 text-xs"
                />
              }
            >
              <Settings2 className="h-3.5 w-3.5" />
              Settings
            </DialogTrigger>
            <DialogContent className="sm:max-w-[400px]">
              <DialogHeader>
                <DialogTitle>Terminal Settings</DialogTitle>
                <DialogDescription>
                  Position sizing, threshold, and live feed preferences.
                </DialogDescription>
              </DialogHeader>

              <div className="grid gap-4 py-2">
                <div className="grid grid-cols-2 gap-3">
                  <div className="space-y-1.5">
                    <Label htmlFor="balance">Balance ($)</Label>
                    <Input
                      id="balance"
                      type="number"
                      min={10}
                      step={50}
                      value={draft.balance}
                      onChange={(e) =>
                        setDraft({ ...draft, balance: Number(e.target.value) })
                      }
                      className="font-mono"
                    />
                  </div>
                  <div className="space-y-1.5">
                    <Label htmlFor="riskPct">Risk (%)</Label>
                    <Input
                      id="riskPct"
                      type="number"
                      min={0.1}
                      max={10}
                      step={0.1}
                      value={draft.riskPct}
                      onChange={(e) =>
                        setDraft({ ...draft, riskPct: Number(e.target.value) })
                      }
                      className="font-mono"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="space-y-1.5">
                    <Label htmlFor="thresholdPct">Confidence (%)</Label>
                    <Input
                      id="thresholdPct"
                      type="number"
                      min={20}
                      max={95}
                      step={1}
                      value={draft.thresholdPct}
                      onChange={(e) =>
                        setDraft({
                          ...draft,
                          thresholdPct: Number(e.target.value),
                        })
                      }
                      className="font-mono"
                    />
                  </div>
                  <div className="space-y-1.5">
                    <Label htmlFor="accountType">Account</Label>
                    <Select
                      value={draft.accountType}
                      onValueChange={(val) => {
                        if (
                          val === "auto" ||
                          val === "standard" ||
                          val === "cent"
                        ) {
                          setDraft({ ...draft, accountType: val });
                        }
                      }}
                    >
                      <SelectTrigger id="accountType">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="auto">Auto</SelectItem>
                        <SelectItem value="standard">Standard</SelectItem>
                        <SelectItem value="cent">Cent</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                </div>

                <div className="flex items-center justify-between rounded-md border px-3 py-2">
                  <Label
                    htmlFor="auto-refresh"
                    className="text-xs cursor-pointer"
                  >
                    Auto-refresh live ticks &amp; signals
                  </Label>
                  <Switch
                    id="auto-refresh"
                    checked={draft.autoRefresh}
                    onCheckedChange={(checked) =>
                      setDraft({ ...draft, autoRefresh: checked })
                    }
                  />
                </div>

                <Separator />

                <Button
                  variant="outline"
                  size="sm"
                  onClick={handleTestAlert}
                  disabled={testingAlert}
                  className="w-full gap-2"
                >
                  <Bell className="h-3.5 w-3.5" />
                  {testingAlert ? "Sending..." : "Send Test Telegram Alert"}
                </Button>
              </div>

              <DialogFooter>
                <Button
                  variant="outline"
                  onClick={() => setSettingsOpen(false)}
                >
                  Cancel
                </Button>
                <Button onClick={handleSaveSettings}>Save</Button>
              </DialogFooter>
            </DialogContent>
          </Dialog>
        </div>
      </div>
    </header>
  );
}
