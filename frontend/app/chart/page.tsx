"use client";

import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import BargainMap from "./BargainMap";

import AuthGate from "../../components/AuthGate";
import { buildWebSocketUrl, fetchApi, handleWebSocketAuthClose } from "../../lib/api";
import {
  constrainChartRange, liveChartRange, mergeChartSeries, panChartRange, visibleRsiRange, zoomChartRange, type ChartRange,
} from "../../lib/chart-navigation";
import { formatDateTimeEu, parseTimestampMs, toDisplayTimezoneNaiveString, toUtcIsoString } from "../../lib/datetime";
type Candle = {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
};

type Marker = {
  entry_market?:{label:string; allocation_pct:number; directions:number[]|null};
  time: string;
  price: number;
  side?: string;
  reason?: string;
  net_pnl?: number | null;
};

type IndicatorPoint = {
  time: string;
  value: number | null;
};

type ChartPayload = {
  symbol: string;
  interval: string;
  requested_interval?: string;
  period: string;
  candles: Candle[];
  rsi_levels?: {
    long_tp?: number | null;
    short_tp?: number | null;
  };
  entry_rule_spec?: {
    long?: {
      rsi_open_threshold?: number | null;
    };
    short?: {
      rsi_open_threshold?: number | null;
    };
  };
  markers: {
    entries: Marker[];
    exits: Marker[];
    stop_loss: Marker[];
    take_profit: Marker[];
    liquidation: Marker[];
  };
  current_levels: Array<{ type: string; price: number }>;
  indicator_spec?: {
    ema?: {
      period?: number;
      interval?: string;
    };
    rsi?: {
      period?: number;
      interval?: string;
    };
    bollinger?: {
      period?: number;
      std_mult?: number;
      interval?: string;
    };
  };
  open_position: {
    side?: string;
    entry?: number | null;
    sl?: number | null;
    tp?: number | null;
    trail_price?: number | null;
    liq_price?: number | null;
    size?: number | null;
    time?: string | null;
    trail_active?: boolean;
  } | null;
  indicators: {
    ema?: IndicatorPoint[];
    bollinger?: {
      upper: IndicatorPoint[];
      middle: IndicatorPoint[];
      lower: IndicatorPoint[];
    };
    rsi?: IndicatorPoint[];
  };
  equity_curve: Array<{ time: string; balance: number }>;
  range_start: string | null;
  range_end: string | null;
  warnings: string[];
};

type LiveOpenTradeInfo = {
  side: "long" | "short";
  entry: number;
  sl: number | null;
  tp: number | null;
  trail_active: boolean;
  trail_price: number | null;
  entry_time: string;
  unrealized_pnl: number | null;
  unrealized_pnl_pct: number | null;
  roi_pct: number | null;
};

type LiveTrailingState = {
  trail_active: boolean;
  trail_max: number | null;
  trail_min: number | null;
  trail_price: number | null;
  tp: number | null;
  sl: number | null;
};

type LiveStatusPayload = {
  symbol: string | null;
  last_price: number | null;
  last_price_updated_at?: string | null;
  last_update_timestamp: string | null;
  open_trade_info: LiveOpenTradeInfo | null;
  trailing_state: LiveTrailingState | null;
};

function normalizeTimeString(value: string | null | undefined): string | null {
  if (typeof value !== "string") {
    return null;
  }
  return toUtcIsoString(value);
}

function normalizeIndicatorPoints(points: IndicatorPoint[] | undefined): IndicatorPoint[] {
  if (!Array.isArray(points)) {
    return [];
  }
  return points
    .map((point) => ({
      ...point,
      time: normalizeTimeString(point.time) ?? point.time,
    }))
    .filter((point) => typeof point.time === "string" && point.time.length > 0);
}

function normalizeMarkers(markers: Marker[] | undefined): Marker[] {
  if (!Array.isArray(markers)) {
    return [];
  }
  return markers
    .map((marker) => ({
      ...marker,
      time: normalizeTimeString(marker.time) ?? marker.time,
    }))
    .filter((marker) => typeof marker.time === "string" && marker.time.length > 0);
}

function normalizeChartPayload(payload: ChartPayload): ChartPayload {
  return {
    ...payload,
    candles: payload.candles.map((candle) => ({
      ...candle,
      time: normalizeTimeString(candle.time) ?? candle.time,
    })),
    markers: {
      entries: normalizeMarkers(payload.markers?.entries),
      exits: normalizeMarkers(payload.markers?.exits),
      stop_loss: normalizeMarkers(payload.markers?.stop_loss),
      take_profit: normalizeMarkers(payload.markers?.take_profit),
      liquidation: normalizeMarkers(payload.markers?.liquidation),
    },
    open_position: payload.open_position
      ? {
          ...payload.open_position,
          time: normalizeTimeString(payload.open_position.time ?? null),
        }
      : null,
    indicators: {
      ema: normalizeIndicatorPoints(payload.indicators?.ema),
      bollinger: payload.indicators?.bollinger
        ? {
            upper: normalizeIndicatorPoints(payload.indicators.bollinger.upper),
            middle: normalizeIndicatorPoints(payload.indicators.bollinger.middle),
            lower: normalizeIndicatorPoints(payload.indicators.bollinger.lower),
          }
        : undefined,
      rsi: normalizeIndicatorPoints(payload.indicators?.rsi),
    },
    equity_curve: payload.equity_curve.map((point) => ({
      ...point,
      time: normalizeTimeString(point.time) ?? point.time,
    })),
    range_start: normalizeTimeString(payload.range_start),
    range_end: normalizeTimeString(payload.range_end),
  };
}

function mergeChartPayload(older: ChartPayload, newer: ChartPayload): ChartPayload {
  const candles = mergeChartSeries(older.candles, newer.candles);
  const a = older.indicators.bollinger;
  const b = newer.indicators.bollinger;
  return {
    ...newer,
    candles,
    range_start: candles[0]?.time ?? newer.range_start,
    range_end: [older.range_end, newer.range_end].filter(Boolean).sort().at(-1) ?? null,
    markers: {
      entries: mergeChartSeries(older.markers.entries, newer.markers.entries),
      exits: mergeChartSeries(older.markers.exits, newer.markers.exits),
      stop_loss: mergeChartSeries(older.markers.stop_loss, newer.markers.stop_loss),
      take_profit: mergeChartSeries(older.markers.take_profit, newer.markers.take_profit),
      liquidation: mergeChartSeries(older.markers.liquidation, newer.markers.liquidation),
    },
    indicators: {
      ema: mergeChartSeries(older.indicators.ema, newer.indicators.ema),
      rsi: mergeChartSeries(older.indicators.rsi, newer.indicators.rsi),
      bollinger: a || b ? {
        upper: mergeChartSeries(a?.upper, b?.upper),
        middle: mergeChartSeries(a?.middle, b?.middle),
        lower: mergeChartSeries(a?.lower, b?.lower),
      } : undefined,
    },
    equity_curve: mergeChartSeries(older.equity_curve, newer.equity_curve),
  };
}

function normalizeLiveStatusPayload(payload: LiveStatusPayload): LiveStatusPayload {
  return {
    ...payload,
    last_price_updated_at: normalizeTimeString(payload.last_price_updated_at ?? null),
    last_update_timestamp: normalizeTimeString(payload.last_update_timestamp),
    open_trade_info: payload.open_trade_info
      ? {
          ...payload.open_trade_info,
          entry_time: normalizeTimeString(payload.open_trade_info.entry_time) ?? payload.open_trade_info.entry_time,
        }
      : null,
  };
}

type ChartLegendItem = {
  key: string;
  label: string;
  swatchClassName: string;
  value?: string | null;
  description?: string;
};

const CHART_WINDOWS = [
  { label: "1H", period: "1h", interval: "1m" },
  { label: "6H", period: "6h", interval: "1m" },
  { label: "1D", period: "1d", interval: "1m" },
  { label: "1W", period: "1w", interval: "15m" },
  { label: "1M", period: "4w", interval: "1h" },
  { label: "3M", period: "12w", interval: "4h" },
  { label: "1Y", period: "52w", interval: "1d" },
];
const POLL_MS = 15000;
const MINUTE_MS = 60000;
const WS_RECONNECT_MS = 5000;
const RSI_PANE_TOP = 0.22;
const PRICE_PANE_BOTTOM = 0.30;
const CHART_THEME = {
  upCandle: "#34d399",
  downCandle: "#f87171",
  longEntry: "#22c55e",
  shortEntry: "#ef4444",
  neutralMarker: "#9ca3af",
  exitOutline: "#e5e7eb",
  openPosition: "#ffb020",
  ema: "#38bdf8",
  bbUpperLower: "#a78bfa",
  bbMiddle: "#c4b5fd",
  slLevel: "#fb7185",
  tpLevel: "#4ade80",
  equity: "#9ca3af",
  rsi: "#f59e0b",
  bg: "#0d141d",
  text: "#e6edf6",
  mutedText: "#9db0c8",
  rsiUpper: "#ef4444",
  rsiLower: "#22c55e",
  livePrice: "#d8dee8",
  livePricePositive: "#34d399",
  livePriceNegative: "#fb7185",
} as const;

const HOVER_PRICE_FORMAT = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const HOVER_SMALL_PRICE_FORMAT = new Intl.NumberFormat("en-US", { maximumFractionDigits: 8 });
const HOVER_VALUE_FORMAT = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

function formatHoverPrice(price: number): string {
  return (Math.abs(price) >= 100 ? HOVER_PRICE_FORMAT : HOVER_SMALL_PRICE_FORMAT).format(price);
}

function indexHoverPoints<T extends { time: string }>(points: T[]) {
  return points.flatMap((point) => {
    const timestamp = parseTimestampMs(point.time);
    return timestamp === null ? [] : [{ timestamp, point }];
  }).sort((a, b) => a.timestamp - b.timestamp);
}

function hoverPointAt<T>(points: Array<{ timestamp: number; point: T }>, timestamp: number): T | undefined {
  let low = 0;
  let high = points.length;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (points[middle].timestamp <= timestamp) low = middle + 1;
    else high = middle;
  }
  return points[low - 1]?.point;
}

function buildMarketHover(data: ChartPayload, includeIndicators: boolean) {
  const candles = indexHoverPoints(data.candles);
  const equity = indexHoverPoints(data.equity_curve.filter((point) => Number.isFinite(point.balance)));
  const rsi = indexHoverPoints(includeIndicators
    ? (data.indicators.rsi ?? []).filter(({ value }) => value !== null && Number.isFinite(value))
    : []);
  return (time: string, candleAtTime?: Candle): string => {
    const timestamp = parseTimestampMs(time);
    if (timestamp === null) return "";
    const candle = candleAtTime ?? hoverPointAt(candles, timestamp);
    const balance = hoverPointAt(equity, timestamp)?.balance;
    const rsiValue = hoverPointAt(rsi, timestamp)?.value;
    const lines = [`<b>${formatDateTimeEu(time)}</b>`];
    if (candle) {
      const { open, high, low, close } = candle;
      lines.push(
        `O ${formatHoverPrice(open)} · H ${formatHoverPrice(high)}`,
        `L ${formatHoverPrice(low)} · C ${formatHoverPrice(close)}`,
      );
    }
    const summary = [
      balance === undefined ? null : `Equity $${HOVER_VALUE_FORMAT.format(balance)}`,
      rsiValue == null ? null : `RSI ${HOVER_VALUE_FORMAT.format(rsiValue)}`,
    ].filter(Boolean).join(" · ");
    if (summary) lines.push(summary);
    return lines.join("<br>");
  };
}

function buildTradeHover(marker: Marker, kind: "Entry" | "Open Trade" | "Exit"): string {
  const side = marker.side?.toLowerCase();
  const direction = side === "long" || side === "short" ? `${side.toUpperCase()} · ` : "";
  const lines = [
    `<b>${direction}${kind}</b>`,
    `${formatDateTimeEu(marker.time)} · $${formatHoverPrice(marker.price)}`,
  ];
  if (marker.entry_market) {
    const m = marker.entry_market;
    lines.push(`${m.label} · ${m.allocation_pct}% allocation`);
    m.directions?.forEach((v,i)=>lines.push(`${["Trend","Efficiency","Direction"][i]}: ${v>0?"Up":v<0?"Down":"Mixed"}`));
  }
  if (kind === "Exit") {
    const reason = (marker.reason ?? "").match(/[a-z0-9]+/gi)?.map((word) =>
      word.charAt(0).toUpperCase() + word.slice(1).toLowerCase()
    ).join(" ");
    lines.push(`${reason ? `${reason} · ` : ""}Net ${formatSignedUsd(marker.net_pnl)}`);
  }
  return lines.join("<br>");
}

function formatSignedUsd(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "PnL N/A";
  }
  const absValue = Math.abs(value);
  const formatted = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(absValue);
  const sign = value > 0 ? "+" : value < 0 ? "-" : "";
  return `PnL ${sign}$${formatted}`;
}

function formatSignedPercent(value: number | null | undefined): string | null {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return null;
  }
  const absValue = Math.abs(value);
  const formatted = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(absValue);
  const sign = value > 0 ? "+" : value < 0 ? "-" : "";
  return `${sign}${formatted}%`;
}

function formatChartDecimal(
  value: number | null | undefined,
  options?: {
    minimumFractionDigits?: number;
    maximumFractionDigits?: number;
    prefix?: string;
  }
): string | null {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return null;
  }
  const formatted = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: options?.minimumFractionDigits ?? 2,
    maximumFractionDigits: options?.maximumFractionDigits ?? 2,
  }).format(value);
  return `${options?.prefix ?? ""}${formatted}`;
}

function resolveLivePriceTone(unrealizedPnl: number | null | undefined): "neutral" | "positive" | "negative" {
  if (typeof unrealizedPnl !== "number" || !Number.isFinite(unrealizedPnl) || unrealizedPnl === 0) {
    return "neutral";
  }
  return unrealizedPnl > 0 ? "positive" : "negative";
}

function resolveLivePriceColor(tone: "neutral" | "positive" | "negative"): string {
  if (tone === "positive") {
    return CHART_THEME.livePricePositive;
  }
  if (tone === "negative") {
    return CHART_THEME.livePriceNegative;
  }
  return CHART_THEME.livePrice;
}

function getTradeTriangleSymbol(side?: string | null): "triangle-up" | "triangle-down" {
  return String(side || "").trim().toLowerCase() === "short" ? "triangle-down" : "triangle-up";
}

function buildTradeEntryMarker(side: string | null | undefined, size: number): {
  color: string;
  symbol: "triangle-up" | "triangle-down";
  size: number;
} {
  return {
    color: CHART_THEME.openPosition,
    symbol: getTradeTriangleSymbol(side),
    size,
  };
}

function buildCurrentLevelShapes(
  levels: Array<{ type: string; price: number }>,
  currentPrice: number | null,
  currentPriceColor: string = CHART_THEME.livePrice
): Array<Record<string, unknown>> {
  const shapes: Array<Record<string, unknown>> = levels.map((level) => ({
    type: "line",
    xref: "paper",
    yref: "y",
    x0: 0,
    x1: 1,
    y0: level.price,
    y1: level.price,
    line: {
      color: level.type === "sl" ? CHART_THEME.slLevel : CHART_THEME.tpLevel,
      width: level.type === "trail" ? 1.25 : 1,
      dash: level.type === "sl" ? "dot" : level.type === "trail" ? "dashdot" : "dash",
    },
  }));

  if (typeof currentPrice === "number" && Number.isFinite(currentPrice)) {
    shapes.push({
      type: "line",
      xref: "paper",
      yref: "y",
      x0: 0,
      x1: 1,
      y0: currentPrice,
      y1: currentPrice,
      line: {
        color: currentPriceColor,
        width: 1,
        dash: "dot",
      },
    });
  }

  return shapes;
}

function buildLiveDecisionBadge(
  currentPrice: number | null,
  chartData?: ChartPayload | null,
  compact = false,
  currentPricePaper: number | null = null
): { shapes: Array<Record<string, unknown>>; annotations: Array<Record<string, unknown>> } {
  if (
    typeof currentPrice !== "number" ||
    !Number.isFinite(currentPrice) ||
    !chartData ||
    typeof currentPricePaper !== "number" ||
    !Number.isFinite(currentPricePaper)
  ) {
    return { shapes: [], annotations: [] };
  }

  const latestEma = findLatestIndicatorValue(chartData.indicators?.ema);
  const latestRsi = findLatestIndicatorValue(chartData.indicators?.rsi);
  const latestBbl = findLatestIndicatorValue(chartData.indicators?.bollinger?.lower);
  const latestBbu = findLatestIndicatorValue(chartData.indicators?.bollinger?.upper);
  const longRsiOpenThreshold = chartData.entry_rule_spec?.long?.rsi_open_threshold;
  const shortRsiOpenThreshold = chartData.entry_rule_spec?.short?.rsi_open_threshold;

  if (
    typeof latestEma !== "number" ||
    !Number.isFinite(latestEma) ||
    typeof latestRsi !== "number" ||
    !Number.isFinite(latestRsi)
  ) {
    return { shapes: [], annotations: [] };
  }

  const crossedLowerBand =
    typeof latestBbl === "number" && Number.isFinite(latestBbl) && currentPrice < latestBbl;
  const crossedUpperBand =
    typeof latestBbu === "number" && Number.isFinite(latestBbu) && currentPrice > latestBbu;

  let sideContext: "long" | "short";
  let bandOk = false;
  if (crossedLowerBand) {
    sideContext = "long";
    bandOk = true;
  } else if (crossedUpperBand) {
    sideContext = "short";
    bandOk = true;
  } else if (currentPrice >= latestEma) {
    sideContext = "long";
  } else {
    sideContext = "short";
  }

  const emaOk = bandOk ? (sideContext === "long" ? currentPrice >= latestEma : currentPrice < latestEma) : true;
  const rsiThreshold = sideContext === "long" ? longRsiOpenThreshold : shortRsiOpenThreshold;
  const rsiOk =
    typeof rsiThreshold === "number" &&
    Number.isFinite(rsiThreshold) &&
    (sideContext === "long" ? latestRsi < rsiThreshold : latestRsi > rsiThreshold);

  const sections = [
    { label: compact ? "B" : "BB", ok: bandOk },
    { label: compact ? "E" : "EMA", ok: emaOk },
    { label: compact ? "R" : "RSI", ok: rsiOk },
  ];
  const xStart = compact ? 0.03 : 0.032;
  const sectionWidth = compact ? 0.030 : 0.034;
  const totalWidth = sectionWidth * sections.length;
  const halfHeight = compact ? 0.028 : 0.022;
  const yCenter = Math.max(halfHeight + 0.01, Math.min(1 - halfHeight - 0.01, currentPricePaper));
  const y0 = yCenter - halfHeight;
  const y1 = yCenter + halfHeight;
  const sectionShapes = sections.map((section, index) => {
    const x0 = xStart + index * sectionWidth;
    const x1 = x0 + sectionWidth;
    return {
      type: "rect",
      xref: "paper",
      yref: "y domain",
      x0,
      x1,
      y0,
      y1,
      line: {
        color: "rgba(244, 248, 252, 0.95)",
        width: 1,
      },
      fillcolor: section.ok ? "rgba(132, 204, 22, 0.62)" : "rgba(220, 68, 68, 0.48)",
      layer: "above",
    };
  });
  const sectionAnnotations = sections.map((section, index) => ({
    xref: "paper",
    yref: "y domain",
    x: xStart + index * sectionWidth + sectionWidth / 2,
    y: yCenter,
    xanchor: "center",
    yanchor: "middle",
    text: section.label,
    showarrow: false,
    font: {
      color: "#f8fafc",
      size: compact ? 9 : 10,
      family: "var(--font-geist-mono), monospace",
    },
    bgcolor: "rgba(0,0,0,0)",
    bordercolor: "rgba(0,0,0,0)",
    borderwidth: 0,
  }));

  return {
    shapes: [
      {
        type: "rect",
        xref: "paper",
        yref: "y domain",
        x0: xStart,
        x1: xStart + totalWidth,
        y0,
        y1,
        line: {
          color: "rgba(244, 248, 252, 0.95)",
          width: 1,
        },
        fillcolor: "rgba(15, 21, 32, 0.96)",
        layer: "above",
      },
      ...sectionShapes,
    ],
    annotations: sectionAnnotations,
  };
}

function buildLivePriceAnnotations(
  currentPrice: number | null,
  openTrade: LiveOpenTradeInfo | null | undefined,
  _chartData?: ChartPayload | null,
  _compact = false
): Array<Record<string, unknown>> {
  if (typeof currentPrice !== "number" || !Number.isFinite(currentPrice)) {
    return [];
  }

  if (!openTrade) {
    return [];
  }

  const tone = resolveLivePriceTone(openTrade.unrealized_pnl);
  const color = resolveLivePriceColor(tone);
  const pnlText = formatSignedUsd(openTrade.unrealized_pnl);
  const roiText = formatSignedPercent(openTrade.roi_pct ?? openTrade.unrealized_pnl_pct);
  const text = roiText ? `${pnlText}  ROI ${roiText}` : pnlText;

  return [
    {
      xref: "paper",
      x: 0,
      xanchor: "left",
      xshift: 10,
      yref: "y",
      y: currentPrice,
      yanchor: "middle",
      text,
      showarrow: false,
      align: "left",
      font: {
        color: tone === "neutral" ? CHART_THEME.text : "#f4fbff",
        size: 11,
      },
      bordercolor: color,
      borderwidth: 1,
      borderpad: 5,
      bgcolor:
        tone === "positive"
          ? "rgba(20, 62, 44, 0.92)"
          : tone === "negative"
            ? "rgba(77, 24, 30, 0.92)"
            : "rgba(25, 32, 44, 0.9)",
    },
  ];
}

function findLatestIndicatorValue(points: IndicatorPoint[] | undefined): number | null {
  if (!points?.length) {
    return null;
  }

  for (let index = points.length - 1; index >= 0; index -= 1) {
    const value = points[index]?.value;
    if (typeof value === "number" && Number.isFinite(value)) {
      return value;
    }
  }

  return null;
}

function resolveOverlayPrice(chartData: ChartPayload | null, livePrice: number | null): number | null {
  if (typeof livePrice === "number" && Number.isFinite(livePrice)) {
    return livePrice;
  }

  const fallbackClose = chartData?.candles?.[chartData.candles.length - 1]?.close;
  if (typeof fallbackClose === "number" && Number.isFinite(fallbackClose)) {
    return fallbackClose;
  }

  return null;
}

function resolveLiveLevels(data: ChartPayload | null, liveStatus: LiveStatusPayload | null): Array<{ type: string; price: number }> | null {
  if (!data || !liveStatus) {
    return null;
  }

  const liveSymbol = liveStatus.symbol?.trim().toUpperCase();
  if (!liveSymbol || liveSymbol !== data.symbol.trim().toUpperCase()) {
    return null;
  }

  const openTrade = liveStatus.open_trade_info;
  if (!openTrade) {
    return [];
  }

  const levels: Array<{ type: string; price: number }> = [];
  if (typeof openTrade.sl === "number" && Number.isFinite(openTrade.sl)) {
    levels.push({ type: "sl", price: openTrade.sl });
  }

  if (openTrade.trail_active) {
    const liveTrail = typeof liveStatus.trailing_state?.trail_price === "number" && Number.isFinite(liveStatus.trailing_state.trail_price)
      ? liveStatus.trailing_state.trail_price
      : openTrade.trail_price;
    if (typeof liveTrail === "number" && Number.isFinite(liveTrail)) {
      levels.push({ type: "trail", price: liveTrail });
    }
  } else if (typeof openTrade.tp === "number" && Number.isFinite(openTrade.tp)) {
    levels.push({ type: "tp", price: openTrade.tp });
  }

  return levels;
}

function parsePeriodMs(period: string): number {
  const match = /^(\d+)([mhdw])$/i.exec(period.trim());
  if (!match) {
    return 24 * 60 * 60 * 1000;
  }
  const count = Number(match[1]);
  const unit = match[2].toLowerCase();
  const unitToMs: Record<string, number> = {
    m: 60 * 1000,
    h: 60 * 60 * 1000,
    d: 24 * 60 * 60 * 1000,
    w: 7 * 24 * 60 * 60 * 1000,
  };
  return count * (unitToMs[unit] ?? unitToMs.d);
}

function buildRsiPane(data: ChartPayload, caption: string | null) {
  if (!caption) return { shapes: [], annotations: [] };
  const levels = [
    { value: data.rsi_levels?.long_tp, color: CHART_THEME.rsiUpper },
    { value: data.rsi_levels?.short_tp, color: CHART_THEME.rsiLower },
  ];
  const guides = levels.flatMap(({ value, color }) => typeof value === "number" && Number.isFinite(value) ? [{
    type: "line",
    xref: "x domain",
    yref: "y3",
    x0: 0,
    x1: 1,
    y0: value,
    y1: value,
    line: { color, width: 1, dash: "dot" },
  }] : []);
  return {
    shapes: [
      {
        type: "line",
        xref: "x domain",
        yref: "paper",
        x0: 0,
        x1: 1,
        y0: PRICE_PANE_BOTTOM - 0.01,
        y1: PRICE_PANE_BOTTOM - 0.01,
        line: { color: "rgba(151, 168, 194, 0.32)", width: 1 },
      },
      ...guides,
    ],
    annotations: [{
      text: caption,
      xref: "x domain",
      yref: "paper",
      x: 0,
      y: RSI_PANE_TOP + 0.01,
      xanchor: "left",
      yanchor: "bottom",
      showarrow: false,
      font: { color: CHART_THEME.rsi, size: 11 },
    }],
  };
}

function toChartDisplayTime(value: unknown): string | null {
  return toDisplayTimezoneNaiveString(value);
}

function pointsToXY(points: IndicatorPoint[]): { x: string[]; y: Array<number | null> } {
  return {
    x: points.map((point) => toChartDisplayTime(point.time) ?? point.time),
    y: points.map((point) => point.value),
  };
}

function indicatorTraceMode(values: Array<number | null>): "lines" | "lines+markers" {
  const validCount = values.filter((value) => typeof value === "number" && Number.isFinite(value)).length;
  return validCount === 1 ? "lines+markers" : "lines";
}

function collectIndicatorValues(points: IndicatorPoint[] | undefined): Array<{ tsMs: number; value: number }> {
  if (!points?.length) {
    return [];
  }

  return points.flatMap((point) => {
    const tsMs = toTimestampMs(toChartDisplayTime(point.time));
    if (tsMs === null || typeof point.value !== "number" || !Number.isFinite(point.value)) {
      return [];
    }
    return [{ tsMs, value: point.value }];
  });
}

type PlotlyRelayoutEvent = Record<string, unknown>;
type PlotlyEventTarget = HTMLDivElement & {
  _fullLayout?: {
    yaxis?: { range?: [number, number] };
    xaxis?: { range?: string[]; _offset: number; _length: number };
  };
  on?: (event: string, callback: (event: PlotlyRelayoutEvent) => void) => void;
  removeAllListeners?: (event: string) => void;
};

function toTimestampMs(value: unknown): number | null {
  return parseTimestampMs(value);
}

function parseRelayoutXRange(eventData: PlotlyRelayoutEvent): [number, number] | null {
  const directStart = toTimestampMs(eventData["xaxis.range[0]"]);
  const directEnd = toTimestampMs(eventData["xaxis.range[1]"]);
  if (directStart !== null && directEnd !== null) {
    return [directStart, directEnd];
  }

  const rawRange = eventData["xaxis.range"];
  if (!Array.isArray(rawRange) || rawRange.length < 2) {
    return null;
  }
  const arrayStart = toTimestampMs(rawRange[0]);
  const arrayEnd = toTimestampMs(rawRange[1]);
  if (arrayStart === null || arrayEnd === null) {
    return null;
  }
  return [arrayStart, arrayEnd];
}

function buildPriceLegendItems(
  data: ChartPayload | null,
  includeIndicators: boolean
): ChartLegendItem[] {
  if (!data) {
    return [];
  }

  const items: ChartLegendItem[] = [
    { key: "price", label: "Price", swatchClassName: "chart-legend-swatch-price" },
    { key: "open-trade", label: "Trades", swatchClassName: "chart-legend-swatch-open-trade" },
  ];

  if (includeIndicators && data.indicators?.ema?.length) {
    const emaPeriod = data.indicator_spec?.ema?.period ?? 50;
    const emaInterval = data.indicator_spec?.ema?.interval;
    items.push({
      key: "ema",
      label: emaInterval ? `EMA(${emaPeriod}, ${emaInterval})` : `EMA(${emaPeriod})`,
      swatchClassName: "chart-legend-swatch-ema",
    });
  }

  if (includeIndicators && data.indicators?.bollinger) {
    items.push({ key: "bb", label: "BB", description: "Bollinger Bands", swatchClassName: "chart-legend-swatch-bb" });
  }

  return items;
}

function historyDates(range: ChartRange): string {
  // Plot coordinates already represent display-zone wall time.
  const [start, end] = range.map(ms => new Date(ms).toISOString().slice(0, 10).split("-").reverse().join("."));
  return start === end ? start : `${start} - ${end}`;
}

function ChartContent(): JSX.Element {
  const priceChartRef = useRef<HTMLDivElement | null>(null);
  const touchLayerRef = useRef<HTMLDivElement | null>(null);
  const plotlyRef = useRef<any>(null);
  const plotlyImportPromiseRef = useRef<Promise<any> | null>(null);
  const visibleXRangeRef = useRef<ChartRange | null>(null);
  const followLiveRef = useRef(true);
  const goLivePendingRef = useRef(false);
  const chartRequestRef = useRef<AbortController | null>(null);
  const historyRequestRef = useRef<AbortController | null>(null);
  const latestDataRef = useRef<ChartPayload | null>(null);
  const historyBoundaryRef = useRef(false);
  const viewportRef = useRef<{
    setRange: (range: ChartRange) => void;
    goLive: () => void;
    zoom: (factor: number, anchor?: number) => void;
  } | null>(null);
  const priceRenderRef = useRef<Promise<unknown> | null>(null);

  const [windowIndex, setWindowIndex] = useState(2);
  const { period, interval } = CHART_WINDOWS[windowIndex];
  const windowMs = parsePeriodMs(period);
  const [includeIndicators, setIncludeIndicators] = useState<boolean>(true);
  const [historyWindow, setHistoryWindow] = useState("");
  const following = !historyWindow;
  const [historyMessage, setHistoryMessage] = useState("");
  const [chartsExpanded, setChartsExpanded] = useState<boolean>(false);
  const [compactChartUi, setCompactChartUi] = useState<boolean>(false);

  const [response, setResponse] = useState<{ query: string; payload: ChartPayload } | null>(null);
  const [liveStatus, setLiveStatus] = useState<LiveStatusPayload | null>(null);
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(true);
  const [refreshing, setRefreshing] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const isHistorical = !following;
  const chartQuery = new URLSearchParams({
    period, interval, indicators: String(includeIndicators),
  }).toString();
  const data = response?.query === chartQuery ? response.payload : null;
  const intervalAdjusted = Boolean(data?.requested_interval && data.requested_interval !== data.interval);
  const priceLegendItems = buildPriceLegendItems(data, includeIndicators);
  const chartSymbol = response?.payload.symbol ?? "Futures";
  const liveSymbolMatchesChart =
    wsConnected && liveStatus?.symbol?.trim().toUpperCase() === chartSymbol;
  const chartLiveStatus = following && liveSymbolMatchesChart ? liveStatus : null;
  const quote = liveSymbolMatchesChart && Number.isFinite(liveStatus?.last_price) ? liveStatus : null;
  const latestPriceValue = quote?.last_price ?? data?.candles.at(-1)?.close ?? null;
  const quoteTime = quote?.last_price_updated_at ? formatDateTimeEu(quote.last_price_updated_at).slice(11, 16) : "";
  const latestEquityValue = data?.equity_curve?.[data.equity_curve.length - 1]?.balance ?? null;
  const latestRsiValue = includeIndicators ? findLatestIndicatorValue(data?.indicators?.rsi) : null;
  const hasRsi = latestRsiValue !== null;
  const rsiPeriod = data?.indicator_spec?.rsi?.period ?? 11;
  const rsiInterval = data?.indicator_spec?.rsi?.interval;
  const rsiTitle = rsiInterval ? `RSI (${rsiPeriod}, ${rsiInterval})` : `RSI (${rsiPeriod})`;
  const rsiCaption = hasRsi ? `${rsiTitle} · ${formatChartDecimal(latestRsiValue)}` : null;
  if (latestEquityValue !== null) priceLegendItems.push({
    key: "equity", label: "Equity", swatchClassName: "chart-legend-swatch-equity",
    value: formatChartDecimal(latestEquityValue, { prefix: "$" }),
  });

  const ensurePlotly = useCallback(async (): Promise<any> => {
    if (plotlyRef.current) {
      return plotlyRef.current;
    }
    if (!plotlyImportPromiseRef.current) {
      plotlyImportPromiseRef.current = import("plotly.js-dist-min").then((module) => {
        plotlyRef.current = module.default;
        return module.default;
      }).catch((error: unknown) => {
        plotlyImportPromiseRef.current = null;
        throw error;
      });
    }
    return plotlyImportPromiseRef.current;
  }, []);

  const loadChart = useCallback(async (silent = false): Promise<void> => {
    if (silent && chartRequestRef.current) return;
    chartRequestRef.current?.abort();
    const request = new AbortController();
    chartRequestRef.current = request;
    if (!silent) setLoading(true);
    else setRefreshing(true);
    setError(null);
    try {
      const current = latestDataRef.current;
      const query = new URLSearchParams(chartQuery);
      if (silent && current?.candles.length) {
        const step = parsePeriodMs(current.interval);
        const last = parseTimestampMs(current.candles.at(-1)?.time) ?? Date.now();
        const tail = Math.min(windowMs, Math.max(40 * step, Date.now() - last + 4 * step));
        query.set("period", `${Math.ceil(tail / MINUTE_MS)}m`);
        query.set("interval", current.interval);
      }
      let payload = await fetchApi<ChartPayload>(`/api/chart?${query}`, { signal: request.signal });
      if (silent && current && (current.symbol !== payload.symbol || current.interval !== payload.interval)) {
        payload = await fetchApi<ChartPayload>(`/api/chart?${chartQuery}`, { signal: request.signal });
      }
      if (request.signal.aborted) return;
      const next = normalizeChartPayload(payload);
      if (!next.candles.length && current?.candles.length) {
        setError(next.warnings.join(" ") || "Live candles unavailable. Keeping the last chart.");
        return;
      }
      if (current && (current.symbol !== next.symbol || current.interval !== next.interval)) {
        historyRequestRef.current?.abort();
        historyRequestRef.current = null;
        historyBoundaryRef.current = false;
        visibleXRangeRef.current = null;
        followLiveRef.current = true;
        setHistoryMessage("");
        setHistoryWindow("");
      }
      setResponse((previous) => {
        const old = previous?.query === chartQuery ? previous.payload : null;
        return {
          query: chartQuery,
          payload: old && old.symbol === next.symbol && old.interval === next.interval
            ? mergeChartPayload(old, next) : next,
        };
      });
    } catch (err) {
      if (!request.signal.aborted) setError(err instanceof Error ? err.message : "Failed to load chart");
    } finally {
      if (chartRequestRef.current === request) {
        chartRequestRef.current = null;
        setLoading(false);
        setRefreshing(false);
      }
    }
  }, [chartQuery, windowMs]);

  const loadEarlier = useCallback(async (current: ChartPayload): Promise<void> => {
    if (historyRequestRef.current || historyBoundaryRef.current) return;
    const first = parseTimestampMs(current.candles[0]?.time);
    if (first === null || first <= MINUTE_MS) return;
    const request = new AbortController();
    historyRequestRef.current = request;
    setHistoryMessage("Loading older candles…");
    const query = new URLSearchParams(chartQuery);
    query.set("interval", current.interval);
    query.set("period", `${Math.ceil(Math.min(windowMs, 720 * parsePeriodMs(current.interval)) / MINUTE_MS)}m`);
    query.set("end", new Date(first - 1).toISOString());
    try {
      const page = normalizeChartPayload(await fetchApi<ChartPayload>(`/api/chart?${query}`, { signal: request.signal }));
      if (request.signal.aborted) return;
      if (page.symbol !== current.symbol || page.interval !== current.interval) {
        historyBoundaryRef.current = true;
        setHistoryMessage("Older candles require a wider timeframe.");
        return;
      }
      if (!page.candles.some((candle) => (parseTimestampMs(candle.time) ?? Infinity) < first)) {
        const unavailable = page.warnings.some((warning) => /failed|timed out|malformed|unavailable/i.test(warning));
        historyBoundaryRef.current = !unavailable;
        setHistoryMessage(unavailable ? "History unavailable. Drag again to retry." : "Oldest available candles");
        return;
      }
      setResponse((previous) => previous?.query === chartQuery
        && previous.payload.symbol === page.symbol && previous.payload.interval === page.interval
        ? { query: chartQuery, payload: mergeChartPayload(page, previous.payload) } : previous);
      setHistoryMessage("");
    } catch {
      if (!request.signal.aborted) setHistoryMessage("History unavailable. Drag again to retry.");
    } finally {
      if (historyRequestRef.current === request) historyRequestRef.current = null;
    }
  }, [chartQuery, windowMs]);

  useEffect(() => {
    // Start loading Plotly while the first candle request is in flight.
    void ensurePlotly().catch(() => undefined);
  }, [ensurePlotly]);

  useEffect(() => {
    latestDataRef.current = null;
    visibleXRangeRef.current = null;
    followLiveRef.current = true;
    goLivePendingRef.current = false;
    historyBoundaryRef.current = false;
    setHistoryWindow("");
    setHistoryMessage("");
    void loadChart();
    return () => {
      chartRequestRef.current?.abort();
      chartRequestRef.current = null;
      historyRequestRef.current?.abort();
      historyRequestRef.current = null;
    };
  }, [loadChart]);

  useEffect(() => {
    latestDataRef.current = data;
  }, [data]);

  useEffect((): (() => void) => {
    const refresh = (): void => {
      if (document.visibilityState === "visible") void loadChart(true);
    };
    const intervalId = window.setInterval(refresh, POLL_MS);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      window.clearInterval(intervalId);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [loadChart]);

  useEffect((): (() => void) => {
    setWsConnected(false);
    setLiveStatus(null);
    let closedByUser = false;
    let reconnectTimer: number | null = null;
    let socket: WebSocket | null = null;
    let lastOverlayKey: string | null = null;

    const connect = (): void => {
      const wsUrl = buildWebSocketUrl("/ws/status");
      if (!wsUrl) {
        setWsConnected(false);
        return;
      }

      socket = new WebSocket(wsUrl);
      socket.onopen = () => {
        if (!closedByUser) setWsConnected(true);
      };
      socket.onmessage = (event: MessageEvent<string>) => {
        if (closedByUser) return;
        try {
          const payload = JSON.parse(event.data) as { type?: string; data?: LiveStatusPayload };
          if (payload.type === "status" && payload.data) {
            const status = normalizeLiveStatusPayload(payload.data);
            const key = JSON.stringify([status.symbol, status.last_price, status.last_price_updated_at?.slice(0, 16), status.open_trade_info, status.trailing_state]);
            if (key !== lastOverlayKey) {
              lastOverlayKey = key;
              setLiveStatus(status);
            }
          }
        } catch {
          // Ignore malformed WS payloads. Polling still refreshes chart data.
        }
      };
      socket.onclose = ({ code }) => {
        if (closedByUser || handleWebSocketAuthClose(code)) return;
        setWsConnected(false);
        reconnectTimer = window.setTimeout(connect, WS_RECONNECT_MS);
      };
      socket.onerror = () => {
        if (!closedByUser) setWsConnected(false);
      };
    };

    connect();

    return () => {
      closedByUser = true;
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer);
      }
      if (socket && socket.readyState < WebSocket.CLOSING) {
        socket.close();
      }
    };
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") {
      return;
    }

    const viewportMedia = window.matchMedia("(max-width: 760px)");
    const coarsePointerMedia = window.matchMedia("(hover: none), (pointer: coarse)");

    const applyViewportMode = (): void => {
      const isCompact = viewportMedia.matches || coarsePointerMedia.matches;
      setCompactChartUi(isCompact);
    };

    applyViewportMode();

    const handleViewportChange = (): void => applyViewportMode();

    viewportMedia.addEventListener("change", handleViewportChange);
    coarsePointerMedia.addEventListener("change", handleViewportChange);

    return () => {
      viewportMedia.removeEventListener("change", handleViewportChange);
      coarsePointerMedia.removeEventListener("change", handleViewportChange);
    };
  }, []);

  useEffect(() => {
    document.body.classList.toggle("chart-fullscreen-active", chartsExpanded);
    return () => {
      document.body.classList.remove("chart-fullscreen-active");
    };
  }, [chartsExpanded]);

  useEffect(() => {
    if (!chartsExpanded) {
      return;
    }
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === "Escape") {
        setChartsExpanded(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [chartsExpanded]);

  useEffect(() => {
    const figure = priceChartRef.current as PlotlyEventTarget | null;
    if (!figure || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => {
      if (!figure._fullLayout || !figure.clientHeight) return;
      // Plotly may skip a resize while the chart is detached or hidden.
      void plotlyRef.current?.Plots.resize(figure).catch(() => {});
    });
    observer.observe(figure);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const layer = touchLayerRef.current;
    const figure = priceChartRef.current as PlotlyEventTarget | null;
    if (!layer || !figure) return;
    const points = new Map<number, PointerEvent>();
    let gesture: { range: ChartRange; x: number; distance: number } | null = null;
    let moved = false;
    let frame = 0;
    let pending: ChartRange | null = null;
    const geometry = () => {
      const axis = figure._fullLayout?.xaxis;
      const bounds = figure.getBoundingClientRect();
      return { left: bounds.left + (axis?._offset ?? 0), width: axis?._length || bounds.width };
    };
    const centroid = () => {
      const [a, b] = [...points.values()];
      return b ? { x: (a.clientX + b.clientX) / 2, distance: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) }
        : { x: a.clientX, distance: 0 };
    };
    const resetGesture = () => {
      const range = visibleXRangeRef.current ?? parseRelayoutXRange({ "xaxis.range": figure._fullLayout?.xaxis?.range });
      gesture = points.size && range ? { range, ...centroid() } : null;
    };
    const flush = () => {
      frame = 0;
      if (pending) viewportRef.current?.setRange(pending);
      pending = null;
    };
    const down = (event: PointerEvent) => {
      if (event.pointerType !== "touch" || points.size >= 2) return;
      if (!points.size) moved = false;
      points.set(event.pointerId, event);
      if (points.size > 1) moved = true;
      layer.setPointerCapture(event.pointerId);
      resetGesture();
    };
    const move = (event: PointerEvent) => {
      if (!gesture || !points.has(event.pointerId)) return;
      points.set(event.pointerId, event);
      const { x, distance } = centroid();
      const { left, width } = geometry();
      if (!width || (!moved && Math.abs(x - gesture.x) < 5)) return;
      moved = true;
      const factor = distance > 0 && gesture.distance > 0 ? gesture.distance / distance : 1;
      const data = latestDataRef.current;
      const step = parsePeriodMs(data?.interval ?? interval);
      const zoomed = zoomChartRange(gesture.range, factor, (gesture.x - left) / width, step * 8, windowMs * 3);
      pending = panChartRange(zoomed, (gesture.x - x) / width);
      if (!frame) frame = requestAnimationFrame(flush);
    };
    const end = (event: PointerEvent) => {
      if (!points.delete(event.pointerId)) return;
      if (frame) cancelAnimationFrame(frame);
      flush();
      if (!moved && event.type === "pointerup") {
        const target = [...figure.querySelectorAll(".nsewdrag")].find((node) => {
          const rect = node.getBoundingClientRect();
          return event.clientX >= rect.left && event.clientX <= rect.right
            && event.clientY >= rect.top && event.clientY <= rect.bottom;
        });
        target?.dispatchEvent(new MouseEvent("mousemove", {
          bubbles: true, clientX: event.clientX, clientY: event.clientY,
        }));
      }
      resetGesture();
    };
    layer.addEventListener("pointerdown", down);
    layer.addEventListener("pointermove", move);
    layer.addEventListener("pointerup", end);
    layer.addEventListener("pointercancel", end);
    return () => {
      if (frame) cancelAnimationFrame(frame);
      layer.removeEventListener("pointerdown", down);
      layer.removeEventListener("pointermove", move);
      layer.removeEventListener("pointerup", end);
      layer.removeEventListener("pointercancel", end);
    };
  }, [interval, windowMs]);

  useEffect(() => {
    const figure = priceChartRef.current as PlotlyEventTarget | null;
    if (!figure) return;
    const onWheel = (event: WheelEvent): void => {
      const range = visibleXRangeRef.current;
      const view = viewportRef.current;
      const axis = figure._fullLayout?.xaxis;
      if (!range || !view || !axis?._length) return;
      event.preventDefault();
      const scale = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? figure.clientHeight : 1;
      if (Math.abs(event.deltaX) > Math.abs(event.deltaY) && !event.ctrlKey) {
        view.setRange(panChartRange(range, event.deltaX * scale / axis._length));
        return;
      }
      const fraction = (event.clientX - figure.getBoundingClientRect().left - axis._offset) / axis._length;
      view.zoom(Math.exp(Math.max(-1, Math.min(1, event.deltaY * scale / 450))), fraction);
    };
    figure.addEventListener("wheel", onWheel, { capture: true, passive: false });
    return () => figure.removeEventListener("wheel", onWheel, { capture: true });
  }, []);

  const returnToLive = (): void => {
    goLivePendingRef.current = true;
    viewportRef.current?.goLive();
  };

  useEffect(() => {
    let cancelled = false;

    const renderCharts = async (): Promise<void> => {
      if (!data) {
        priceRenderRef.current = null;
        return;
      }
      const Plotly = await ensurePlotly();
      if (cancelled) {
        return;
      }

      const candleX = data.candles.map((candle) => toChartDisplayTime(candle.time) ?? candle.time);
      const candleOpen = data.candles.map((candle) => candle.open);
      const candleHigh = data.candles.map((candle) => candle.high);
      const candleLow = data.candles.map((candle) => candle.low);
      const candleClose = data.candles.map((candle) => candle.close);
      const candleTimesMs = candleX.map((time) => toTimestampMs(time) ?? Number.NaN);
      const chartStartMs = candleTimesMs.find((value) => Number.isFinite(value)) ?? null;
      const lastCandleMs = [...candleTimesMs].reverse().find((value) => Number.isFinite(value)) ?? null;
      const payloadEndMs = toTimestampMs(toChartDisplayTime(data.range_end));
      const chartEndMs = lastCandleMs === null ? payloadEndMs : Math.max(lastCandleMs, payloadEndMs ?? lastCandleMs);
      const previousRange = visibleXRangeRef.current;
      const span = previousRange ? previousRange[1] - previousRange[0] : windowMs;
      const shownRange = chartEndMs !== null && (followLiveRef.current || previousRange === null)
        ? liveChartRange(chartEndMs, span)
        : previousRange;
      visibleXRangeRef.current = shownRange;
      const chartRevisionKey = `${data.symbol}:${data.interval}:${period}`;
      const currentLevels = followLiveRef.current ? data.current_levels : [];
      const priceShapes = buildCurrentLevelShapes(currentLevels, null);
      const dateRange = (range: ChartRange) => range.map((date) => new Date(date).toISOString().slice(0, 23));
      const sharedChartMargins = {
        t: compactChartUi ? 16 : 18,
        r: compactChartUi ? 46 : 60,
        b: compactChartUi ? 37 : 42,
        l: compactChartUi ? 45 : 52,
        autoexpand: false,
      };
      const plotConfig = {
        responsive: true,
        displaylogo: false,
        displayModeBar: false,
        scrollZoom: false,
        doubleClick: false,
      };
      const openPositionTimeMs = toTimestampMs(toChartDisplayTime(data.open_position?.time));
      const openPositionInRange =
        chartStartMs !== null &&
        chartEndMs !== null &&
        typeof openPositionTimeMs === "number" &&
        Number.isFinite(openPositionTimeMs) &&
        openPositionTimeMs >= chartStartMs &&
        openPositionTimeMs <= chartEndMs;

      const marketHover = buildMarketHover(data, includeIndicators);
      const traces: Array<Record<string, unknown>> = [
        {
          type: "candlestick",
          name: "Price",
          x: candleX,
          open: candleOpen,
          high: candleHigh,
          low: candleLow,
          close: candleClose,
          hoverinfo: "text",
          hovertext: data.candles.map((candle) => marketHover(candle.time, candle)),
          increasing: { line: { color: CHART_THEME.upCandle } },
          decreasing: { line: { color: CHART_THEME.downCandle } },
        },
      ];

      const longEntries = data.markers.entries.filter((marker) => marker.side?.toLowerCase() === "long");
      const shortEntries = data.markers.entries.filter((marker) => marker.side?.toLowerCase() === "short");

      if (longEntries.length) {
        traces.push({
          type: "scatter",
          mode: "markers",
          name: "Long Entries",
          x: longEntries.map((marker) => toChartDisplayTime(marker.time) ?? marker.time),
          y: longEntries.map((marker) => marker.price),
          marker: buildTradeEntryMarker("long", 10),
          hoverinfo: "text",
          hovertext: longEntries.map((marker) => buildTradeHover(marker, "Entry")),
        });
      }
      if (shortEntries.length) {
        traces.push({
          type: "scatter",
          mode: "markers",
          name: "Short Entries",
          x: shortEntries.map((marker) => toChartDisplayTime(marker.time) ?? marker.time),
          y: shortEntries.map((marker) => marker.price),
          marker: buildTradeEntryMarker("short", 10),
          hoverinfo: "text",
          hovertext: shortEntries.map((marker) => buildTradeHover(marker, "Entry")),
        });
      }
      if (data.markers.exits.length) {
        const exitColors = data.markers.exits.map((marker) => {
          if (typeof marker.net_pnl !== "number") {
            return CHART_THEME.neutralMarker;
          }
          return marker.net_pnl >= 0 ? CHART_THEME.longEntry : CHART_THEME.shortEntry;
        });
        traces.push({
          type: "scatter",
          mode: "markers",
          name: "Exits",
          x: data.markers.exits.map((marker) => toChartDisplayTime(marker.time) ?? marker.time),
          y: data.markers.exits.map((marker) => marker.price),
          hoverinfo: "text",
          hovertext: data.markers.exits.map((marker) => buildTradeHover(marker, "Exit")),
          marker: {
            color: exitColors,
            symbol: "x",
            size: 10,
            line: { width: 1.1, color: CHART_THEME.exitOutline },
          },
        });
      }

      if (
        openPositionInRange &&
        data.open_position?.entry !== null &&
        data.open_position?.entry !== undefined &&
        data.open_position?.time
      ) {
        traces.push({
          type: "scatter",
          mode: "markers",
          name: "Open Trade",
          x: [toChartDisplayTime(data.open_position.time) ?? data.open_position.time],
          y: [data.open_position.entry],
          marker: buildTradeEntryMarker(data.open_position.side, 11),
          hoverinfo: "text",
          hovertext: [buildTradeHover({
            time: data.open_position.time, price: data.open_position.entry, side: data.open_position.side,
          }, "Open Trade")],
        });
      }

      if (includeIndicators && data.indicators?.ema?.length) {
        const ema = pointsToXY(data.indicators.ema);
        const emaPeriod = data.indicator_spec?.ema?.period ?? 50;
        const emaInterval = data.indicator_spec?.ema?.interval;
        const emaLabel = emaInterval ? `EMA(${emaPeriod}, ${emaInterval})` : `EMA(${emaPeriod})`;
        traces.push({
          type: "scatter",
          mode: indicatorTraceMode(ema.y),
          name: emaLabel,
          hoverinfo: "skip",
          x: ema.x,
          y: ema.y,
          marker: { color: CHART_THEME.ema, size: 5 },
          line: { color: CHART_THEME.ema, width: 1.4 },
        });
      }

      if (includeIndicators && data.indicators?.bollinger) {
        const upper = pointsToXY(data.indicators.bollinger.upper);
        const middle = pointsToXY(data.indicators.bollinger.middle);
        const lower = pointsToXY(data.indicators.bollinger.lower);
        traces.push(
          {
            type: "scatter",
            mode: indicatorTraceMode(upper.y),
            name: "BB Upper",
            hoverinfo: "skip",
            x: upper.x,
            y: upper.y,
            marker: { color: CHART_THEME.bbUpperLower, size: 5 },
            line: { color: CHART_THEME.bbUpperLower, width: 1, dash: "dot" },
          },
          {
            type: "scatter",
            mode: indicatorTraceMode(middle.y),
            name: "BB Middle",
            hoverinfo: "skip",
            x: middle.x,
            y: middle.y,
            marker: { color: CHART_THEME.bbMiddle, size: 5 },
            line: { color: CHART_THEME.bbMiddle, width: 1, dash: "dash" },
          },
          {
            type: "scatter",
            mode: indicatorTraceMode(lower.y),
            name: "BB Lower",
            hoverinfo: "skip",
            x: lower.x,
            y: lower.y,
            marker: { color: CHART_THEME.bbUpperLower, size: 5 },
            line: { color: CHART_THEME.bbUpperLower, width: 1, dash: "dot" },
          }
        );
      }

      if (data.equity_curve.length) {
        traces.push({
          type: "scatter",
          mode: "lines",
          name: "Equity",
          yaxis: "y2",
          x: data.equity_curve.map((point) => toChartDisplayTime(point.time) ?? point.time),
          y: data.equity_curve.map((point) => point.balance),
          line: { color: CHART_THEME.equity, width: 1.5, shape: "hv" },
          opacity: 0.85,
          hoverinfo: "text",
          hovertext: data.equity_curve.map(({ time }) => marketHover(time)),
        });
      }

      const rsi = hasRsi && data.indicators.rsi ? pointsToXY(data.indicators.rsi) : null;
      if (rsi) {
        traces.push({
          type: "scatter",
          mode: indicatorTraceMode(rsi.y),
          name: rsiTitle,
          yaxis: "y3",
          x: rsi.x,
          y: rsi.y,
          hoverinfo: "text",
          hovertext: data.indicators.rsi?.map(({ time }) => marketHover(time)),
          marker: { color: CHART_THEME.rsi, size: 5 },
          line: { color: CHART_THEME.rsi, width: 1.4 },
        });
      }

      const chartEl = priceChartRef.current as PlotlyEventTarget | null;
      if (!chartEl) return;

      const currentLevelPrices = currentLevels.map(({ price }) => price).filter(Number.isFinite);
      const visibleIndicatorValues = includeIndicators
        ? [
            ...collectIndicatorValues(data.indicators?.ema),
            ...collectIndicatorValues(data.indicators?.bollinger?.upper),
            ...collectIndicatorValues(data.indicators?.bollinger?.middle),
            ...collectIndicatorValues(data.indicators?.bollinger?.lower),
          ]
        : [];
      const rsiPoints = rsi?.x.map((time, index) => ({ tsMs: toTimestampMs(time) ?? NaN, value: rsi.y[index] })) ?? [];
      const rsiGuides = [data.rsi_levels?.long_tp, data.rsi_levels?.short_tp];
      const rsiRangeFor = (range: ChartRange | null): ChartRange | undefined =>
        range && rsi ? visibleRsiRange(rsiPoints, range, rsiGuides) : undefined;

      const visiblePriceRange = (startMs: number | null, endMs: number | null): [number, number] | undefined => {
        if (startMs === null || endMs === null) return undefined;
        let min = Number.POSITIVE_INFINITY;
        let max = Number.NEGATIVE_INFINITY;
        for (let index = 0; index < candleTimesMs.length; index += 1) {
          const ts = candleTimesMs[index];
          if (!Number.isFinite(ts) || ts < startMs || ts > endMs) continue;
          min = Math.min(min, candleLow[index]);
          max = Math.max(max, candleHigh[index]);
        }
        visibleIndicatorValues.forEach(({ tsMs, value }) => {
          if (tsMs < startMs || tsMs > endMs) return;
          min = Math.min(min, value);
          max = Math.max(max, value);
        });
        if (!Number.isFinite(min) || !Number.isFinite(max)) return undefined;
        if (followLiveRef.current) {
          min = Math.min(min, ...currentLevelPrices);
          max = Math.max(max, ...currentLevelPrices);
        }
        const padding = max > min ? (max - min) * 0.03 : Math.max(Math.abs(max) * 0.003, 1);
        return [min - padding, max + padding];
      };

      // All traces share x; only the bottom pane anchors its time labels.
      const rsiPane = buildRsiPane(data, rsiCaption);
      const priceRender = Plotly.react(
        chartEl,
        traces,
        {
          paper_bgcolor: CHART_THEME.bg,
          plot_bgcolor: CHART_THEME.bg,
          font: { color: CHART_THEME.text, family: "Courier Prime, Courier New, monospace" },
          uirevision: chartRevisionKey,
          dragmode: "pan",
          hovermode: "closest",
          hoverdistance: 18,
          hoverlabel: {
            bgcolor: "#101924",
            bordercolor: "#405168",
            font: { color: CHART_THEME.text, size: 11 },
            namelength: 0,
            align: "left",
          },
          xaxis: {
            type: "date",
            anchor: hasRsi ? "y3" : "y",
            rangeslider: { visible: false },
            range: shownRange ? dateRange(shownRange) : undefined,
            automargin: false,
            tickangle: 0,
            nticks: compactChartUi ? 4 : 8,
            tickfont: { size: compactChartUi ? 10 : 11, color: CHART_THEME.mutedText },
            hoverformat: "%d %b %Y, %H:%M",
            tickformatstops: [
              { dtickrange: [null, 86_400_000], value: "%H:%M\n%d %b" },
              { dtickrange: [86_400_000, "M1"], value: "%d %b" },
              { dtickrange: ["M1", null], value: "%b %y" },
            ],
          },
          yaxis: {
            anchor: "x",
            side: "left",
            domain: [hasRsi ? PRICE_PANE_BOTTOM : 0, 1],
            range: visiblePriceRange(shownRange?.[0] ?? chartStartMs, shownRange?.[1] ?? chartEndMs),
            fixedrange: true,
            tickformat: "~s",
            nticks: 6,
          },
          yaxis2: {
            anchor: "x",
            overlaying: "y",
            side: "right",
            showgrid: false,
            zeroline: false,
            fixedrange: true,
            tickfont: { color: CHART_THEME.equity },
            tickprefix: "$",
            tickformat: "~s",
            nticks: 5,
          },
          ...(hasRsi ? {
            yaxis3: {
              anchor: "x",
              side: "right",
              domain: [0, RSI_PANE_TOP],
              range: rsiRangeFor(shownRange) ?? [0, 100],
              nticks: 4,
              tickfont: { color: CHART_THEME.rsi },
              fixedrange: true,
              zeroline: false,
            },
          } : {}),
          showlegend: false,
          margin: sharedChartMargins,
          shapes: [...priceShapes, ...rsiPane.shapes],
          annotations: rsiPane.annotations,
        },
        plotConfig
      );
      priceRenderRef.current = priceRender;
      await priceRender;
      if (cancelled) return;

      let applying = false;
      let queued: ChartRange | null = null;
      const step = parsePeriodMs(data.interval);
      const setFollowingRange = (range: ChartRange, follow: boolean): void => {
        visibleXRangeRef.current = range;
        followLiveRef.current = follow;
        setHistoryWindow(follow ? "" : historyDates(range));
        if (!follow && chartStartMs !== null && range[0] < chartStartMs + (range[1] - range[0]) * 0.2) {
          void loadEarlier(data);
        }
      };
      const flushRange = async (): Promise<void> => {
        if (applying || !queued || cancelled) return;
        applying = true;
        try {
          while (queued && !cancelled) {
            const range = queued;
            queued = null;
            const priceRange = visiblePriceRange(range[0], range[1]);
            const rsiRange = rsiRangeFor(range);
            await Plotly.relayout(chartEl, {
              "xaxis.range": dateRange(range),
              ...(priceRange ? { "yaxis.range": priceRange } : {}),
              ...(rsiRange ? { "yaxis3.range": rsiRange } : {}),
            });
          }
        } catch {
          // The figure may be replaced while Plotly is processing a gesture.
        } finally {
          applying = false;
        }
      };
      const setRange = (requested: ChartRange): void => {
        if (chartStartMs === null || chartEndMs === null || requested[1] <= requested[0]) return;
        const span = Math.max(step * 8, Math.min(windowMs * 3, requested[1] - requested[0]));
        const range = constrainChartRange([requested[0], requested[0] + span], chartStartMs, chartEndMs, !historyBoundaryRef.current);
        setFollowingRange(range, range[1] >= chartEndMs - span * 0.018);
        queued = range;
        void flushRange();
      };
      const goLive = (): void => {
        if (chartEndMs === null) return;
        goLivePendingRef.current = false;
        setRange(liveChartRange(chartEndMs, windowMs));
      };
      viewportRef.current = {
        setRange,
        goLive,
        zoom: (factor, anchor = 0.5) => {
          const range = visibleXRangeRef.current;
          if (range) setRange(zoomChartRange(range, factor, anchor, step * 8, windowMs * 3));
        },
      };
      chartEl.removeAllListeners?.("plotly_relayout");
      chartEl.on?.("plotly_relayout", (eventData: PlotlyRelayoutEvent) => {
        if (applying) return;
        if (eventData["xaxis.autorange"] === true) {
          goLive();
          return;
        }
        const range = parseRelayoutXRange(eventData);
        if (range) setRange(range);
      });
      if (goLivePendingRef.current) goLive();
    };

    void renderCharts().catch((err: unknown) => {
      if (!cancelled) setError(err instanceof Error ? err.message : "Failed to render chart");
    });

    return () => {
      cancelled = true;
      viewportRef.current = null;
    };
  }, [compactChartUi, data, includeIndicators, period, windowMs, hasRsi, rsiTitle, rsiCaption, ensurePlotly, loadEarlier]);

  useEffect(() => {
    let cancelled = false;

    const applyLiveOverlay = async (): Promise<void> => {
      if (!data || !priceChartRef.current) {
        return;
      }

      const Plotly = await ensurePlotly();
      await priceRenderRef.current;
      if (cancelled || !priceChartRef.current) {
        return;
      }

      const liveCurrentPrice = chartLiveStatus?.last_price ?? null;
      const overlayPrice = isHistorical ? null : resolveOverlayPrice(data, liveCurrentPrice);
      const liveOpenTrade = chartLiveStatus?.open_trade_info ?? null;
      const priceTone = resolveLivePriceTone(liveOpenTrade?.unrealized_pnl);
      const plotNode = priceChartRef.current as PlotlyEventTarget;
      const yRange = plotNode._fullLayout?.yaxis?.range;
      const currentPricePaper =
        typeof overlayPrice === "number" &&
        Number.isFinite(overlayPrice) &&
        Array.isArray(yRange) &&
        yRange.length === 2 &&
        Number.isFinite(yRange[0]) &&
        Number.isFinite(yRange[1]) &&
        yRange[1] !== yRange[0]
          ? (overlayPrice - yRange[0]) / (yRange[1] - yRange[0])
          : null;
      const decisionBadge = !liveOpenTrade
        ? buildLiveDecisionBadge(overlayPrice, data, compactChartUi, currentPricePaper)
        : { shapes: [], annotations: [] };
      const priceShapes = [
        ...buildCurrentLevelShapes(
          isHistorical ? [] : resolveLiveLevels(data, chartLiveStatus) ?? data.current_levels,
          overlayPrice,
          resolveLivePriceColor(priceTone)
        ),
        ...decisionBadge.shapes,
      ];
      const priceAnnotations = buildLivePriceAnnotations(overlayPrice, liveOpenTrade, data, compactChartUi);
      const rsiPane = buildRsiPane(data, rsiCaption);
      await Plotly.relayout(priceChartRef.current, {
        shapes: [...priceShapes, ...rsiPane.shapes],
        annotations: [...decisionBadge.annotations, ...priceAnnotations, ...rsiPane.annotations],
      });
    };

    void applyLiveOverlay().catch((err: unknown) => {
      if (!cancelled) setError(err instanceof Error ? err.message : "Failed to render live overlay");
    });

    return () => {
      cancelled = true;
    };
  }, [compactChartUi, data, chartLiveStatus, isHistorical, rsiCaption, ensurePlotly]);

  return (
    <section className="panel page-shell chart-page-shell">
      <p className="dialog-scrooge">
        {isHistorical ? `I've turned back the map to ${historyWindow}.`
          : data ? `Here's how ${chartSymbol} moved and where I traded.` : "I'm drawing the market map."}
      </p>
      <section className={`market-map-workspace${chartsExpanded ? " market-map-workspace-fullscreen" : ""}`} aria-label="Market Map">
        <header className="market-map-header">
          <div className="market-map-quote">
            <div className="market-map-price">
              <h2>{chartSymbol}</h2>
              <strong>{formatChartDecimal(latestPriceValue) ?? "—"}</strong>
              <span className={`chart-view-status${following && quote ? " chart-view-status-live" : ""}`}>
                {isHistorical ? "History" : !data ? "Waiting" : "Latest"}
              </span>
            </div>
            <span className="market-map-caption">
              {quote ? `Last quote ${quoteTime}` : "Last close"}
              {data?.interval ? ` · ${data.interval} candles` : ""}
              {intervalAdjusted ? " · Auto" : ""}
            </span>
          </div>
          <div className="market-map-utilities">
            <button
              type="button"
              className="market-map-tool"
              aria-pressed={includeIndicators}
              onClick={() => setIncludeIndicators((visible) => !visible)}
            >
              Indicators
            </button>
            <button
              type="button"
              className="market-map-tool market-map-fullscreen-toggle"
              onClick={() => setChartsExpanded((open) => !open)}
            >
              {chartsExpanded ? "Exit fullscreen" : "Fullscreen"}
            </button>
          </div>
        </header>

        <div className="market-map-toolbar">
          <div className="market-map-timeframes" role="group" aria-label="Chart timeframe">
            {CHART_WINDOWS.map(({ label, period }, index) => (
              <button
                key={period}
                type="button"
                className="market-map-timeframe"
                aria-pressed={index === windowIndex}
                onClick={() => setWindowIndex(index)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="market-map-viewport-tools" role="group" aria-label="Chart view">
            <button type="button" className="market-map-tool market-map-zoom" aria-label="Zoom out" onClick={() => viewportRef.current?.zoom(1.3)}>-</button>
            <button type="button" className="market-map-tool market-map-zoom" aria-label="Zoom in" onClick={() => viewportRef.current?.zoom(0.77)}>+</button>
            <button
              type="button"
              className="market-map-tool market-map-live-edge"
              data-following={following}
              aria-label={following ? "Reset view" : "Go to live"}
              title={following ? "Reset view" : "Go to live"}
              onClick={returnToLive}
            >
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                {following ? (
                  <path d="M3 11a9 9 0 1 1 2 7M3 5v6h6" />
                ) : (
                  <path d="M3 12h13m-5-5 5 5-5 5M21 5v14" />
                )}
              </svg>
            </button>
          </div>
        </div>
        <div className="chart-stack">
          <section className="chart-panel chart-panel-price">
            <header className="chart-panel-head">
              <div className="chart-panel-title-wrap">
                <h3 className="chart-panel-title">{chartsExpanded ? `${chartSymbol} · Price & Equity` : "Price & Equity"}</h3>
                <span className="market-map-caption" role="status">
                  {loading ? "Loading candles…" : refreshing ? "Updating candles…" : ""}
                </span>
              </div>
              {priceLegendItems.length ? (
                <div className="chart-panel-legend-wrap">
                  <div className="chart-panel-legend" aria-label="Price chart legend">
                    {priceLegendItems.map((item) => (
                      <span key={item.key} className="chart-legend-item" title={item.description}>
                        <span className={`chart-legend-swatch ${item.swatchClassName}`} aria-hidden="true" />
                        <span className="chart-legend-label">{item.label}</span>
                        {item.value ? <span className="chart-legend-subvalue">{item.value}</span> : null}
                      </span>
                    ))}
                  </div>
                </div>
              ) : null}
            </header>
            <div
              className={`chart-surface chart-surface-lg${hasRsi ? " market-map-with-rsi" : ""}`}
              style={{ visibility: data ? undefined : "hidden" }}
              role="region"
              aria-label="Price and equity chart. Arrow keys pan, plus or minus zoom, Home returns to live."
              tabIndex={0}
              onKeyDown={(event) => {
                  if (event.key === "Home") {
                    event.preventDefault();
                    returnToLive();
                    return;
                  }
                const view = viewportRef.current;
                const range = visibleXRangeRef.current;
                if (!view || !range) return;
                if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
                  view.setRange(panChartRange(range, event.key === "ArrowLeft" ? -0.22 : 0.22));
                } else if (event.key === "+" || event.key === "=") view.zoom(0.77);
                else if (event.key === "-") view.zoom(1.3);
                else return;
                event.preventDefault();
              }}
            >
              <div ref={priceChartRef} className="market-map-plot" />
              <div ref={touchLayerRef} className="market-map-touch-layer" aria-hidden="true" />
            </div>
          </section>
        </div>
        <footer className="market-map-footer">
          <span>
            <span className="market-map-mouse-hint">Drag to pan · Scroll to zoom</span>
            <span className="market-map-touch-hint">Swipe to pan · Pinch to zoom</span>
          </span>
          <span role="status">{historyMessage || (following ? "Following latest" : historyWindow)}</span>
        </footer>
        {error ? <p className="dialog-scrooge dialog-scrooge-error">{error}</p> : null}
      </section>

      {data?.warnings.length ? (
        <>
          <h2>Red Flags</h2>
          <ul className="warning-list">
            {data.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </>
      ) : null}
    </section>
  );
}

function SelectedMap() {
  const id = useSearchParams().get("bargain");
  return id ? <BargainMap key={id} id={id}/> : <ChartContent/>;
}

export default function ChartPage(): JSX.Element {
  return (
    <AuthGate>
      <Suspense fallback={<p>Opening Market Map…</p>}><SelectedMap /></Suspense>
    </AuthGate>
  );
}
