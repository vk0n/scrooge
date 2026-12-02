"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import AuthGate from "../../components/AuthGate";
import { buildWebSocketUrl, fetchApi } from "../../lib/api";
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
  source?: string;
  requested_source?: string;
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

const PERIOD_OPTIONS = ["15m", "30m", "1h", "2h", "3h", "4h", "6h", "12h", "1d", "3d", "1w", "2w", "4w", "12w", "26w", "52w"];
const INTERVAL_OPTIONS = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "3d", "1w"];
const SOURCE_OPTIONS = ["auto", "dataset", "binance"] as const;
const POLL_MS = 60000;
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

function clampVisibleXRange(
  range: [number, number] | null,
  minMs: number,
  maxMs: number
): [number, number] | null {
  if (!range) {
    return null;
  }

  const overlapStart = Math.max(range[0], minMs);
  const overlapEnd = Math.min(range[1], maxMs);
  if (!Number.isFinite(overlapStart) || !Number.isFinite(overlapEnd) || overlapEnd <= overlapStart) {
    return null;
  }

  return [overlapStart, overlapEnd];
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
  _fullLayout?: { yaxis?: { range?: [number, number] } };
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

function ChartContent(): JSX.Element {
  const priceChartRef = useRef<HTMLDivElement | null>(null);
  const plotlyRef = useRef<any>(null);
  const plotlyImportPromiseRef = useRef<Promise<any> | null>(null);
  const visibleXRangeRef = useRef<[number, number] | null>(null);
  const chartRequestRef = useRef<AbortController | null>(null);
  const priceRenderRef = useRef<Promise<unknown> | null>(null);

  const [period, setPeriod] = useState<string>("1d");
  const [interval, setInterval] = useState<string>("1m");
  const [source, setSource] = useState<string>("auto");
  const [includeIndicators, setIncludeIndicators] = useState<boolean>(true);
  const [autoRefresh, setAutoRefresh] = useState<boolean>(true);
  const [scoutControlsExpanded, setScoutControlsExpanded] = useState(false);
  const [endCursorMs, setEndCursorMs] = useState<number | null>(null);
  const [chartsExpanded, setChartsExpanded] = useState<boolean>(false);
  const [compactChartUi, setCompactChartUi] = useState<boolean>(false);

  const [response, setResponse] = useState<{ query: string; payload: ChartPayload } | null>(null);
  const [liveStatus, setLiveStatus] = useState<LiveStatusPayload | null>(null);
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(true);
  const [refreshing, setRefreshing] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const isHistorical = endCursorMs !== null;
  const candlesAutoRefresh = autoRefresh && !isHistorical;
  const chartQuery = new URLSearchParams({
    period, interval, source, indicators: String(includeIndicators),
    ...(isHistorical ? { end: new Date(endCursorMs).toISOString() } : {}),
  }).toString();
  const data = response?.query === chartQuery ? response.payload : null;
  const intervalAdjusted = Boolean(data?.requested_interval && data.requested_interval !== data.interval);
  const priceLegendItems = buildPriceLegendItems(data, includeIndicators);
  const chartSymbol = response?.payload.symbol ?? "Futures";
  const liveSymbolMatchesChart =
    !isHistorical && wsConnected && liveStatus?.symbol?.trim().toUpperCase() === chartSymbol;
  const latestPriceValue =
    liveSymbolMatchesChart && typeof liveStatus?.last_price === "number" && Number.isFinite(liveStatus.last_price)
      ? liveStatus.last_price
      : data?.candles?.[data.candles.length - 1]?.close ?? null;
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
      const payload = await fetchApi<ChartPayload>(`/api/chart?${chartQuery}`, { signal: request.signal });
      if (!request.signal.aborted) setResponse({ query: chartQuery, payload: normalizeChartPayload(payload) });
    } catch (err) {
      if (!request.signal.aborted) setError(err instanceof Error ? err.message : "Failed to load chart");
    } finally {
      if (chartRequestRef.current === request) {
        chartRequestRef.current = null;
        setLoading(false);
        setRefreshing(false);
      }
    }
  }, [chartQuery]);

  useEffect(() => {
    // Start loading Plotly while the first candle request is in flight.
    void ensurePlotly().catch(() => undefined);
  }, [ensurePlotly]);

  useEffect(() => {
    void loadChart();
    return () => {
      chartRequestRef.current?.abort();
      chartRequestRef.current = null;
    };
  }, [loadChart]);

  useEffect((): (() => void) => {
    if (!candlesAutoRefresh) {
      return () => undefined;
    }
    const refresh = (): void => {
      if (document.visibilityState === "visible") void loadChart(true);
    };
    const intervalId = window.setInterval(refresh, POLL_MS);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      window.clearInterval(intervalId);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [candlesAutoRefresh, loadChart]);

  useEffect(() => {
    visibleXRangeRef.current = null;
  }, [data?.symbol, period, interval, source, endCursorMs]);

  useEffect((): (() => void) => {
    setWsConnected(false);
    setLiveStatus(null);
    if (isHistorical) return () => undefined;
    let closedByUser = false;
    let reconnectTimer: number | null = null;
    let socket: WebSocket | null = null;
    let lastOverlayKey: string | null = null;

    const connect = (): void => {
      const wsUrl = buildWebSocketUrl("/ws/status", { include_logs: "false" });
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
            const key = JSON.stringify([status.symbol, status.last_price, status.open_trade_info, status.trailing_state]);
            if (key !== lastOverlayKey) {
              lastOverlayKey = key;
              setLiveStatus(status);
            }
          }
        } catch {
          // Ignore malformed WS payloads. Polling still refreshes chart data.
        }
      };
      socket.onclose = () => {
        if (closedByUser) return;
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
  }, [isHistorical]);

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
      const boundedVisibleRange =
        chartStartMs !== null && chartEndMs !== null
          ? clampVisibleXRange(visibleXRangeRef.current, chartStartMs, chartEndMs)
          : null;
      visibleXRangeRef.current = boundedVisibleRange;

      const chartRevisionKey = `${data.symbol}:${data.interval}:${period}:${source}:${endCursorMs ?? "live"}`;
      const currentLevels = isHistorical ? [] : data.current_levels;
      const priceShapes = buildCurrentLevelShapes(currentLevels, null);
      const initialXRange = boundedVisibleRange
        ? [
            new Date(boundedVisibleRange[0]).toISOString().slice(0, 19),
            new Date(boundedVisibleRange[1]).toISOString().slice(0, 19),
          ]
        : undefined;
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
        displayModeBar: compactChartUi ? false : "hover",
        scrollZoom: !compactChartUi,
        doubleClick: "reset+autosize",
      };
      const openPositionTimeMs = toTimestampMs(toChartDisplayTime(data.open_position?.time));
      const openPositionInRange =
        !isHistorical &&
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

      if (hasRsi && data.indicators.rsi) {
        const rsi = pointsToXY(data.indicators.rsi);
        traces.push({
          type: "scatter",
          mode: indicatorTraceMode(rsi.y),
          name: rsiTitle,
          yaxis: "y3",
          x: rsi.x,
          y: rsi.y,
          hoverinfo: "text",
          hovertext: data.indicators.rsi.map(({ time }) => marketHover(time)),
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
        min = Math.min(min, ...currentLevelPrices);
        max = Math.max(max, ...currentLevelPrices);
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
            range: initialXRange,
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
            range: visiblePriceRange(boundedVisibleRange?.[0] ?? chartStartMs, boundedVisibleRange?.[1] ?? chartEndMs),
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
              range: [0, 100],
              tickvals: [0, 50, 100],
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

      chartEl.removeAllListeners?.("plotly_relayout");
      chartEl.on?.("plotly_relayout", (eventData: PlotlyRelayoutEvent) => {
        const reset = eventData["xaxis.autorange"] === true;
        const range = reset ? null : parseRelayoutXRange(eventData);
        if (!reset && !range) return;
        visibleXRangeRef.current = range;
        const yRange = visiblePriceRange(range?.[0] ?? chartStartMs, range?.[1] ?? chartEndMs);
        if (yRange) void Plotly.relayout(chartEl, { "yaxis.range": yRange });
      });
    };

    void renderCharts().catch((err: unknown) => {
      if (!cancelled) setError(err instanceof Error ? err.message : "Failed to render chart");
    });

    return () => {
      cancelled = true;
    };
  }, [compactChartUi, data, includeIndicators, period, source, endCursorMs, isHistorical, hasRsi, rsiTitle, rsiCaption, ensurePlotly]);

  useEffect(() => {
    let cancelled = false;

    const applyLiveOverlay = async (): Promise<void> => {
      if (isHistorical || !data || !priceChartRef.current) {
        return;
      }

      const Plotly = await ensurePlotly();
      await priceRenderRef.current;
      if (cancelled || !priceChartRef.current) {
        return;
      }

      const liveCurrentPrice = liveSymbolMatchesChart ? liveStatus?.last_price ?? null : null;
      const overlayPrice = resolveOverlayPrice(data, liveCurrentPrice);
      const liveOpenTrade = liveSymbolMatchesChart ? liveStatus?.open_trade_info ?? null : null;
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
          resolveLiveLevels(data, liveSymbolMatchesChart ? liveStatus : null) ?? data.current_levels,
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
  }, [compactChartUi, data, liveStatus, liveSymbolMatchesChart, isHistorical, rsiCaption, ensurePlotly]);

  return (
    <section className="panel page-shell chart-page-shell">
      <p className="dialog-scrooge">Read-only map of candles, trades, and vault curve.</p>
      <section className="market-map-card" aria-label="Market Map controls">
        <header className="market-map-head">
          <div className="market-map-quote">
            <div className="market-map-quote-head">
              <span className="market-map-eyebrow">Market Map</span>
              <span
                className={`chart-view-status${candlesAutoRefresh ? " chart-view-status-live" : ""}`}
                title={candlesAutoRefresh ? `Candles refresh every ${POLL_MS / 1000}s` : undefined}
              >
                {isHistorical ? "Historical" : candlesAutoRefresh ? "Live" : "Latest · manual"}
              </span>
            </div>
            <div className="market-map-price">
              <h2>{chartSymbol}</h2>
              <strong>{formatChartDecimal(latestPriceValue) ?? "—"}</strong>
            </div>
            <span className="market-map-caption">
              {liveSymbolMatchesChart && liveStatus?.last_price != null ? "Live quote" : "Candle close"}
              {data?.interval ? ` · ${data.interval} candles` : ""}
              {intervalAdjusted ? (
                <span title={`Requested ${data?.requested_interval}; adjusted to fit the candle limit`}> · Auto</span>
              ) : null}
            </span>
          </div>
          <div className="market-map-tools">
            <div className="market-map-time-controls" role="group" aria-label="Chart window and history">
              <label className="market-map-window">
                <span>Window</span>
                <select value={period} onChange={(event) => setPeriod(event.target.value)}>
                  {PERIOD_OPTIONS.map((option) => <option key={option} value={option}>{option}</option>)}
                </select>
              </label>
              <div className="market-map-history">
                <button
                  type="button"
                  className="dialog-user-btn chart-toolbar-btn"
                  onClick={() => {
                    const stepMs = parsePeriodMs(period);
                    setEndCursorMs((previous) => (previous ?? Date.now()) - stepMs);
                  }}
                >
                  Earlier
                </button>
                <button
                  type="button"
                  className="dialog-user-btn chart-toolbar-btn"
                  disabled={!isHistorical}
                  onClick={() => {
                    const stepMs = parsePeriodMs(period);
                    setEndCursorMs((previous) => {
                      if (previous === null || previous + stepMs >= Date.now()) return null;
                      return previous + stepMs;
                    });
                  }}
                >
                  Later
                </button>
                <button
                  type="button"
                  className="dialog-user-btn chart-toolbar-btn"
                  disabled={!isHistorical}
                  onClick={() => setEndCursorMs(null)}
                >
                  Now
                </button>
              </div>
            </div>
            <div className="market-map-actions" role="group" aria-label="Chart actions">
              <button type="button" className="market-map-action" onClick={() => void loadChart()}>
                Scout Now
              </button>
              <button type="button" className="market-map-action" onClick={() => setChartsExpanded(true)}>
                Fullscreen
              </button>
              <button
                type="button"
                className="market-map-action market-map-settings-toggle"
                aria-expanded={scoutControlsExpanded}
                aria-controls="market-map-settings"
                onClick={() => setScoutControlsExpanded((expanded) => !expanded)}
              >
                Scout Controls
              </button>
            </div>
          </div>
        </header>

        <div id="market-map-settings" className="market-map-settings" hidden={!scoutControlsExpanded}>
          <div className="market-map-feed-controls">
            <label htmlFor="chart-interval" className="field-stack dialog-user-field chart-control-field">
              Candle Step
              <select id="chart-interval" value={interval} onChange={(event) => setInterval(event.target.value)}>
                {INTERVAL_OPTIONS.map((option) => <option key={option} value={option}>{option}</option>)}
              </select>
            </label>
            <label htmlFor="chart-source" className="field-stack dialog-user-field chart-control-field">
              Feed
              <select id="chart-source" value={source} onChange={(event) => setSource(event.target.value)}>
                {SOURCE_OPTIONS.map((option) => <option key={option} value={option}>{option}</option>)}
              </select>
            </label>
          </div>
          <div className="market-map-options">
            <label htmlFor="chart-indicators" className="field-inline dialog-user-toggle chart-toolbar-toggle">
              <input
                id="chart-indicators"
                type="checkbox"
                className="dialog-user-check"
                checked={includeIndicators}
                onChange={(event) => setIncludeIndicators(event.target.checked)}
              />
              Show Indicators
            </label>
            <label htmlFor="chart-autorefresh" className="field-inline dialog-user-toggle chart-toolbar-toggle">
              <input
                id="chart-autorefresh"
                type="checkbox"
                className="dialog-user-check"
                checked={autoRefresh}
                disabled={isHistorical}
                onChange={(event) => {
                  setAutoRefresh(event.target.checked);
                  if (event.target.checked) void loadChart(true);
                }}
              />
              {isHistorical ? "Auto Scout paused" : `Auto Scout (${POLL_MS / 1000}s)`}
            </label>
          </div>
        </div>
      </section>

      {error ? <p className="dialog-scrooge dialog-scrooge-error">{error}</p> : null}
      <div className={`chart-stack ${chartsExpanded ? "chart-stack-fullscreen" : ""}`}>
        {chartsExpanded ? (
          <button
            type="button"
            className="dialog-user-btn chart-toolbar-btn chart-fullscreen-close"
            onClick={() => setChartsExpanded(false)}
          >
            Exit Fullscreen
          </button>
        ) : null}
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
          >
            <div ref={priceChartRef} className="market-map-plot" />
          </div>
        </section>
      </div>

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

export default function ChartPage(): JSX.Element {
  return (
    <AuthGate>
      <ChartContent />
    </AuthGate>
  );
}
