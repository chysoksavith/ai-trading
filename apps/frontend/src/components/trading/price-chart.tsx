"use client";

import { useEffect, useRef, useState } from "react";
import {
  CandlestickSeries,
  ColorType,
  createChart,
  createSeriesMarkers,
  LineSeries,
  LineStyle,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type SeriesMarker,
  type Time,
} from "lightweight-charts";
import { useTheme } from "next-themes";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import type {
  CandlePoint,
  LinePoint,
  PredictResponse,
  SpotQuote,
} from "@/types/trading";

interface PriceChartProps {
  data: PredictResponse | null;
  liveQuote: SpotQuote | null;
  loading: boolean;
}

function dedupeByTime<T extends { time: number }>(items: T[]): T[] {
  const map = new Map<number, T>();
  for (const item of items) {
    if (Number.isFinite(item.time)) {
      map.set(item.time, item);
    }
  }
  return Array.from(map.values()).sort((a, b) => a.time - b.time);
}

function getChartThemeOptions(isDark: boolean) {
  return {
    layout: {
      background: {
        type: ColorType.Solid as const,
        color: isDark ? "#13161c" : "#fbfaf7",
      },
      textColor: isDark ? "#9da4b0" : "#5c606a",
      fontFamily: "var(--font-geist-mono), monospace",
      fontSize: 11,
    },
    grid: {
      vertLines: {
        color: isDark ? "rgba(255, 255, 255, 0.05)" : "rgba(35, 38, 45, 0.06)",
      },
      horzLines: {
        color: isDark ? "rgba(255, 255, 255, 0.05)" : "rgba(35, 38, 45, 0.06)",
      },
    },
    crosshair: {
      vertLine: {
        color: isDark ? "rgba(245, 158, 11, 0.45)" : "rgba(180, 115, 10, 0.45)",
        labelBackgroundColor: isDark ? "#272b34" : "#2f333c",
      },
      horzLine: {
        color: isDark ? "rgba(245, 158, 11, 0.45)" : "rgba(180, 115, 10, 0.45)",
        labelBackgroundColor: isDark ? "#272b34" : "#2f333c",
      },
    },
    rightPriceScale: {
      borderColor: isDark ? "rgba(255, 255, 255, 0.1)" : "rgba(35, 38, 45, 0.12)",
      scaleMargins: { top: 0.1, bottom: 0.1 },
    },
    timeScale: {
      borderColor: isDark ? "rgba(255, 255, 255, 0.1)" : "rgba(35, 38, 45, 0.12)",
      timeVisible: true,
      secondsVisible: false,
    },
  };
}

export function PriceChart({ data, liveQuote, loading }: PriceChartProps) {
  const { resolvedTheme } = useTheme();
  const isDark = resolvedTheme !== "light";

  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const emaFastRef = useRef<ISeriesApi<"Line"> | null>(null);
  const emaSlowRef = useRef<ISeriesApi<"Line"> | null>(null);
  const markersPluginRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);
  const priceLinesRef = useRef<IPriceLine[]>([]);
  const lastCandleRef = useRef<CandlePoint | null>(null);

  const [activeTf, setActiveTf] = useState<"1h" | "5m">("1h");
  const [showLevels, setShowLevels] = useState(true);
  const [showMarkers, setShowMarkers] = useState(true);

  const hasM5Chart = Boolean(data?.m5_chart && data.m5_chart.candles.length > 0);
  const effectiveTf = activeTf === "5m" && hasM5Chart ? "5m" : "1h";

  // Initialize chart once
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const chart = createChart(el, {
      ...getChartThemeOptions(true),
      width: el.clientWidth || 800,
      height: el.clientHeight || 540,
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#10b981",
      downColor: "#ef4444",
      borderUpColor: "#10b981",
      borderDownColor: "#ef4444",
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
    });

    const emaFast = chart.addSeries(LineSeries, {
      color: "rgba(245, 158, 11, 0.9)",
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    const emaSlow = chart.addSeries(LineSeries, {
      color: "rgba(14, 165, 233, 0.85)",
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    const markersPlugin = createSeriesMarkers(candleSeries, []);

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    emaFastRef.current = emaFast;
    emaSlowRef.current = emaSlow;
    markersPluginRef.current = markersPlugin;

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          chart.applyOptions({ width, height });
        }
      }
    });
    resizeObserver.observe(el);

    return () => {
      resizeObserver.disconnect();
      chart.remove();
      chartRef.current = null;
      candleSeriesRef.current = null;
      emaFastRef.current = null;
      emaSlowRef.current = null;
      markersPluginRef.current = null;
      priceLinesRef.current = [];
    };
  }, []);

  // Sync chart theme with shadcn Light/Dark mode
  useEffect(() => {
    chartRef.current?.applyOptions(getChartThemeOptions(isDark));
  }, [isDark]);

  // Update series data, markers, and SL/TP lines
  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    const emaFast = emaFastRef.current;
    const emaSlow = emaSlowRef.current;
    const markersPlugin = markersPluginRef.current;
    const chart = chartRef.current;

    if (!data || !candleSeries || !emaFast || !emaSlow || !markersPlugin || !chart) {
      return;
    }

    const rawCandles: CandlePoint[] =
      effectiveTf === "5m" && data.m5_chart
        ? data.m5_chart.candles
        : data.candles;
    const rawEmaFast: LinePoint[] =
      effectiveTf === "5m" && data.m5_chart
        ? data.m5_chart.ema_fast
        : data.ema_fast;
    const rawEmaSlow: LinePoint[] =
      effectiveTf === "5m" && data.m5_chart
        ? data.m5_chart.ema_slow
        : data.ema_slow;
    const rawMarkers =
      effectiveTf === "5m" && data.m5_chart
        ? data.m5_chart.markers
        : data.markers;

    const candles = dedupeByTime(rawCandles);
    const emaFastPts = dedupeByTime(rawEmaFast);
    const emaSlowPts = dedupeByTime(rawEmaSlow);

    candleSeries.setData(
      candles.map((c) => ({ ...c, time: c.time as Time }))
    );
    emaFast.setData(
      emaFastPts.map((p) => ({ time: p.time as Time, value: p.value }))
    );
    emaSlow.setData(
      emaSlowPts.map((p) => ({ time: p.time as Time, value: p.value }))
    );

    if (candles.length > 0) {
      lastCandleRef.current = { ...candles[candles.length - 1] };
    }

    if (showMarkers) {
      const sortedMarkers = [...rawMarkers].sort((a, b) => a.time - b.time);
      const formatted: SeriesMarker<Time>[] = sortedMarkers.map((m) => ({
        time: m.time as Time,
        position: m.position,
        color: m.color,
        shape: m.shape,
        text: m.text,
      }));
      markersPlugin.setMarkers(formatted);
    } else {
      markersPlugin.setMarkers([]);
    }

    for (const line of priceLinesRef.current) {
      candleSeries.removePriceLine(line);
    }
    priceLinesRef.current = [];

    if (showLevels && data.prediction) {
      const p = data.prediction;
      const lineStyle = p.is_actionable ? LineStyle.Solid : LineStyle.Dashed;

      priceLinesRef.current = [
        candleSeries.createPriceLine({
          price: p.entry,
          color: "#f59e0b",
          lineWidth: p.is_actionable ? 2 : 1,
          lineStyle,
          axisLabelVisible: true,
          title: "ENTRY",
        }),
        candleSeries.createPriceLine({
          price: p.stop_loss,
          color: "#ef4444",
          lineWidth: p.is_actionable ? 2 : 1,
          lineStyle,
          axisLabelVisible: true,
          title: "SL",
        }),
        candleSeries.createPriceLine({
          price: p.take_profit,
          color: "#10b981",
          lineWidth: p.is_actionable ? 2 : 1,
          lineStyle,
          axisLabelVisible: true,
          title: "TP",
        }),
      ];
    }

    chart.timeScale().fitContent();
  }, [data, effectiveTf, showLevels, showMarkers]);

  // Apply live quote ticks to forming candle
  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    const last = lastCandleRef.current;
    if (!candleSeries || !last || !liveQuote) return;

    const tick = liveQuote.mid;
    const updated = {
      time: last.time as Time,
      open: last.open,
      high: Math.max(last.high, tick),
      low: Math.min(last.low, tick),
      close: tick,
    };
    lastCandleRef.current = {
      ...last,
      high: updated.high,
      low: updated.low,
      close: updated.close,
    };
    candleSeries.update(updated);
  }, [liveQuote]);

  return (
    <Card className="overflow-hidden py-0 gap-0">
      <div className="flex items-center justify-between border-b px-3.5 py-2">
        <div className="flex items-center gap-1">
          <Button
            variant={effectiveTf === "1h" ? "secondary" : "ghost"}
            size="sm"
            className="h-7 px-2.5 font-mono text-xs"
            onClick={() => setActiveTf("1h")}
          >
            1H
          </Button>
          <Button
            variant={effectiveTf === "5m" ? "secondary" : "ghost"}
            size="sm"
            className="h-7 px-2.5 font-mono text-xs"
            disabled={!hasM5Chart}
            onClick={() => setActiveTf("5m")}
          >
            5M
          </Button>
        </div>

        <div className="flex items-center gap-1">
          <Button
            variant={showLevels ? "secondary" : "ghost"}
            size="sm"
            className="h-7 px-2.5 text-xs"
            onClick={() => setShowLevels((v) => !v)}
          >
            SL/TP
          </Button>
          <Button
            variant={showMarkers ? "secondary" : "ghost"}
            size="sm"
            className="h-7 px-2.5 text-xs"
            onClick={() => setShowMarkers((v) => !v)}
          >
            Signals
          </Button>
        </div>
      </div>

      <div className="relative h-[540px] w-full bg-card">
        <div ref={containerRef} className="h-full w-full" />
        {loading && !data && (
          <div className="absolute inset-0 z-10 flex flex-col justify-center gap-3 bg-card p-6">
            <Skeleton className="h-5 w-40" />
            <Skeleton className="h-full w-full" />
          </div>
        )}
      </div>
    </Card>
  );
}
