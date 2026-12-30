"use client";

import { useEffect, useState, type ReactNode } from "react";

import Link from "next/link";
import { sendInstruction, type CommandStatus, type ControlAction, type ControlEndpoint } from "../../lib/futures-instructions";
import { usePanelActive } from "../../components/WorkspaceShell";
import { SectionLinks, useDesk } from "../../components/Desk";
import { useConfirmation, type Decision } from "../../components/Confirmation";
import { fetchApi } from "../../lib/api";
import { subscribeStatus } from "../../lib/status-stream";
import { Parchment } from "../../components/Parchment";
import { buildContractParagraphs, type EditableConfig } from "../../lib/contract";
import { formatDateTimeEu, parseTimestampMs } from "../../lib/datetime";

export type StatusPayload = {
  bot_running_status: string;
  trading_enabled?: boolean;
  futures_guard?: {
    position_id: string | null;
    pending: "Entry" | "Exit" | null;
    stop_status: string | null;
    stop_trigger: number | null;
    issue: string | null;
    review: string | null;
    amount: number | null;
    symbol: string | null;
    entry: number | null;
    checked_at: string | null;
  };
  balance: number | null;
  last_price: number | null;
  last_price_updated_at?: string | null;
  bot_status: UiStatus | null;
  current_position: string | null;
  leverage: number | null;
  symbol: string | null;
  trailing_state: TrailingState | null;
  trade_status: UiStatus | null;
  open_trade_info: OpenTradeInfo | null;
  daily_market?: DailyMarket | null;
  last_update_timestamp: string | null;
  warnings: string[];
};

type UiStatus = {
  code: string;
  label: string;
};

type PositionSide = "long" | "short";
type Allocation = {label:string; automatic_pct:number; manual_label:string; manual_pct:number; estimated_size?:number; estimated_margin?:number};
type DailyMarket = {day:number; directions:number[] | null; long:Allocation; short:Allocation};
type EntryMarket = {label:string; allocation_pct:number; directions:number[] | null};
function directions(votes: number[] | null) {
  return votes?.map((v,i) => `${["Trend","Efficiency","Direction"][i]}: ${v>0?"Up":v<0?"Down":"Mixed"}`).join(" · ") ?? "Daily data unavailable";
}

function MarketIntelligence({market:m}:{market:DailyMarket}) {
  return <details className="asset-intel">
    <summary><strong>Market Intelligence</strong>
      <span className="intel-verdict">{m.long.automatic_pct ? `Long ${m.long.manual_pct}% · Short ${m.short.manual_pct}%` :
        `${m.long.label} · Automatic entries paused · Manual ${m.long.manual_pct}%`}</span>
      <span className="treasury-asset-panel-chevron" aria-hidden="true" /></summary>
    <div className="daily-sizing">
      <p>BTCUSDT Spot · {m.directions ? `${new Date(m.day*86400000).toISOString().slice(0,10)} UTC · ${directions(m.directions)}` : "Waiting for a daily close"}</p>
      <table aria-label="Share of base position size">
        <thead><tr><th>Base stake</th><th>Automatic</th><th>Manual</th></tr></thead>
        <tbody>{(["long","short"] as const).map(side => <tr key={side}>
          <th scope="row">{side.toUpperCase()}</th>
          <td>{m[side].label} · {m[side].automatic_pct ? `${m[side].automatic_pct}%`:"Paused"}</td>
          <td>{m[side].manual_label} · {m[side].manual_pct}%</td>
        </tr>)}</tbody>
      </table>
    </div>
  </details>;
}

type OpenTradeInfo = {
  entry_market?:EntryMarket;
  trigger?:string;
  side: PositionSide;
  size: number;
  entry: number;
  break_even_price: number | null;
  sl: number | null;
  tp: number | null;
  liq_price: number | null;
  trail_active: boolean;
  trail_price: number | null;
  trail_max: number | null;
  trail_min: number | null;
  entry_time: string;
  unrealized_pnl: number | null;
  unrealized_pnl_pct: number | null;
  position_notional: number | null;
  margin_used: number | null;
  roi_pct: number | null;
  distance_to_sl_pct: number | null;
  distance_to_tp_pct: number | null;
  updated_at: string | null;
  extreme_rsi_threshold?: number | null;
  extreme_rsi_price_estimate?: number | null;
  extreme_rsi_interval?: string | null;
  extreme_rsi_current_value?: number | null;
};

type TrailingState = {
  trail_active: boolean;
  trail_max: number | null;
  trail_min: number | null;
  trail_price: number | null;
  tp: number | null;
  sl: number | null;
};

type TradeSuggestionSide = "buy" | "sell";
type ControlActionLike = ControlAction | ControlEndpoint;

type TradeHistoryItem = {
  entry_market?:EntryMarket;
  side: PositionSide;
  size: number | null;
  entry: number | null;
  margin_used?: number | null;
  roi_pct?: number | null;
  sl: number | null;
  tp: number | null;
  liq_price?: number | null;
  trail_active?: boolean | null;
  trail_price?: number | null;
  time?: string | null;
  entry_time: string | null;
  exit: number | null;
  exit_time: string | null;
  exit_reason: string | null;
  net_pnl: number | null;
  gross_pnl?: number | null;
  fee: number | null;
  trigger?: string | null;
  stake_mode?: string | null;
  entry_rsi?: number | null;
  via_tail_guard?: boolean | null;
  exit_rsi?: number | null;
  exit_threshold?: number | null;
};

type TradeHistoryResponse = {
  path: string;
  lookback_days_applied: number | null;
  page: number;
  page_size: number;
  total_trades: number;
  total_pages: number;
  has_previous_page: boolean;
  has_next_page: boolean;
  returned_trades: number;
  trades: TradeHistoryItem[];
  warnings: string[];
};

type TradePerformanceSummaryResponse = {
  path: string;
  lookback_days_applied: number | null;
  total_trades: number;
  winning_trades: number;
  losing_trades: number;
  breakeven_trades: number;
  win_rate_pct: number | null;
  net_pnl_total: number;
  warnings: string[];
};

type PerformanceWindowKey = "30d" | "90d" | "180d" | "365d" | "all";

const POLL_MS = 60000;
const COMMAND_POLL_MS = 2000;
const INSTRUCTION_TOAST_AUTO_DISMISS_MS = 3000;
const TRADE_HISTORY_PAGE_SIZE = 3;
const PERFORMANCE_WINDOWS: Array<{
  key: PerformanceWindowKey;
  label: string;
  lookbackDays: number | null;
  proseLabel: string;
}> = [
  { key: "30d", label: "30D", lookbackDays: 30, proseLabel: "last 30 days" },
  { key: "90d", label: "3M", lookbackDays: 90, proseLabel: "last 3 months" },
  { key: "180d", label: "6M", lookbackDays: 180, proseLabel: "last 6 months" },
  { key: "365d", label: "1Y", lookbackDays: 365, proseLabel: "last year" },
  { key: "all", label: "ALL", lookbackDays: null, proseLabel: "all time" },
];
const COMMON_QUOTE_ASSETS = ["USDT", "USDC", "FDUSD", "BUSD", "BTC", "ETH", "BNB", "EUR", "TRY", "USD"];

function formatNumberValue(
  value: number | null | undefined,
  options: {
    minimumFractionDigits?: number;
    maximumFractionDigits?: number;
  } = {}
): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "N/A";
  }
  return new Intl.NumberFormat("en-US", {
    minimumFractionDigits: options.minimumFractionDigits ?? 0,
    maximumFractionDigits: options.maximumFractionDigits ?? 2
  }).format(value);
}

function displayValue(value: unknown): string {
  if (value === null || value === undefined) {
    return "N/A";
  }
  if (typeof value === "number") {
    return formatNumberValue(value);
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  return String(value);
}

function statusBadgeClass(status: UiStatus | null): string {
  if (!status) {
    return "badge badge-muted";
  }
  if (status.code === "managing_open_trade") {
    return "badge badge-good";
  }
  if (status.code === "looking_for_buy_opportunity" || status.code === "looking_for_sell_opportunity") {
    return "badge badge-warn";
  }
  if (status.code === "resting") {
    return "badge badge-bad";
  }
  return "badge badge-muted";
}

function statusIntentBadgeClass(status: UiStatus | null): string | null {
  if (status?.code === "looking_for_buy_opportunity") {
    return "badge badge-good";
  }
  if (status?.code === "looking_for_sell_opportunity") {
    return "badge badge-bad";
  }
  if (status?.code === "resting") {
    return "badge badge-muted";
  }
  return null;
}

function statusIntentBadgeText(status: UiStatus | null): string | null {
  if (status?.code === "looking_for_buy_opportunity" || status?.code === "looking_for_sell_opportunity") {
    return "🔎";
  }
  if (status?.code === "resting") {
    return "😴";
  }
  return null;
}

function normalizePositionSide(side: unknown): PositionSide | null {
  const normalized = typeof side === "string" ? side.trim().toLowerCase() : "";
  if (normalized === "long" || normalized === "short") {
    return normalized;
  }
  return null;
}

function positionSummaryBadgeClass(
  hasOpenPosition: boolean,
  roiPercent: number | null
): string {
  if (hasOpenPosition) {
    if (roiPercent === null) {
      return "position-upnl-badge position-upnl-badge-neutral";
    }
    if (roiPercent < 0) {
      return "position-upnl-badge position-upnl-badge-negative";
    }
    return "position-upnl-badge position-upnl-badge-positive";
  }
  return "position-upnl-badge position-upnl-badge-neutral";
}

function positionSummaryBadgeText(
  hasOpenPosition: boolean,
  roiPercent: number | null
): string | null {
  if (hasOpenPosition) {
    return formatPercent(roiPercent);
  }
  return null;
}

function positionSideBadgeClass(side: unknown): string {
  const normalized = normalizePositionSide(side);
  if (normalized === "long") {
    return "badge badge-good";
  }
  if (normalized === "short") {
    return "badge badge-bad";
  }
  return "badge badge-muted";
}

function formatPositionSide(side: unknown): string {
  if (side === null || side === undefined) {
    return "N/A";
  }
  const normalized = normalizePositionSide(side);
  if (normalized === "long") {
    return "BUY";
  }
  if (normalized === "short") {
    return "SELL";
  }
  const fallback = String(side).trim();
  return fallback ? fallback.toUpperCase() : "N/A";
}

function unrealizedPnlClass(value: number | null): string {
  if (value === null) {
    return "metric-value floating-pnl-value value-neutral";
  }
  if (value > 0) {
    return "metric-value floating-pnl-value value-positive";
  }
  if (value < 0) {
    return "metric-value floating-pnl-value value-negative";
  }
  return "metric-value floating-pnl-value value-neutral";
}

function formatUnrealizedPnlUsd(value: number | null): string {
  if (value === null) {
    return "N/A";
  }
  if (!Number.isFinite(value)) {
    return "N/A";
  }
  const absolute = formatNumberValue(Math.abs(value), {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  });
  if (value > 0) {
    return `+$${absolute}`;
  }
  if (value < 0) {
    return `-$${absolute}`;
  }
  return "$0.00";
}

function formatUsd(value: number | null): string {
  if (value === null || !Number.isFinite(value)) {
    return "N/A";
  }
  return `$${formatNumberValue(value, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function renderUsdMetricValue(value: number | null): ReactNode {
  if (value === null || !Number.isFinite(value)) {
    return "N/A";
  }
  return (
    <>
      {formatNumberValue(value, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
      <span className="vault-dollar" aria-hidden="true">
        $
      </span>
    </>
  );
}

function formatVaultAmount(value: number | null): string {
  return formatNumberValue(value, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function formatPrice(value: number | null | undefined): string {
  return formatNumberValue(value, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function formatLeverage(value: number | null | undefined): string {
  const formatted = formatNumberValue(value, { minimumFractionDigits: 0, maximumFractionDigits: 2 });
  return formatted === "N/A" ? "N/A" : `x${formatted}`;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function clampPercent(value: number): number {
  return Math.max(0, Math.min(100, value));
}

function successRateColor(value: number | null): string {
  if (value === null || !Number.isFinite(value)) {
    return "#c6cfdd";
  }

  const clamped = clampPercent(value);
  if (clamped <= 20) {
    return "#f6465d";
  }
  if (clamped >= 80) {
    return "#0ecb81";
  }

  const normalized = (clamped - 20) / 60;
  const hue = normalized * 120;
  return `hsl(${hue.toFixed(1)} 86% 60%)`;
}

function buildTradeProgressTrackBackground(entryPercent: number, slPercent: number): string {
  const entry = clampPercent(entryPercent);
  const safetyNet = clampPercent(slPercent);

  if (safetyNet >= entry - 0.2) {
    const warmApproach = clampPercent(Math.max(0, entry - 6));
    const entryBlend = clampPercent(entry + Math.max(6, (safetyNet - entry) * 0.18));
    const greenRise = clampPercent(safetyNet + Math.max(8, (100 - safetyNet) * 0.18));
    const greenMid = clampPercent(safetyNet + (100 - safetyNet) * 0.46);
    return `linear-gradient(90deg,
      rgba(104, 100, 74, 0.22) 0%,
      rgba(128, 122, 84, 0.24) ${warmApproach}%,
      rgba(212, 179, 98, 0.28) ${entry}%,
      rgba(167, 172, 111, 0.28) ${entryBlend}%,
      rgba(94, 152, 108, 0.4) ${safetyNet}%,
      rgba(78, 173, 121, 0.54) ${greenRise}%,
      rgba(103, 214, 148, 0.68) ${greenMid}%,
      rgba(123, 233, 163, 0.74) 100%)`;
  }

  const leftMid = clampPercent(entry * 0.42);
  const leftNear = clampPercent(Math.max(0, entry - 11));
  const rightNear = clampPercent(Math.min(100, entry + 8));
  const rightMid = clampPercent(entry + (100 - entry) * 0.4);
  return `linear-gradient(90deg,
    rgba(177, 61, 76, 0.52) 0%,
    rgba(173, 71, 83, 0.46) ${leftMid}%,
    rgba(150, 93, 79, 0.34) ${leftNear}%,
    rgba(212, 178, 98, 0.26) ${entry}%,
    rgba(160, 151, 100, 0.24) ${rightNear}%,
    rgba(91, 145, 105, 0.36) ${rightMid}%,
    rgba(67, 146, 109, 0.48) 100%)`;
}

type TradeProgressMarkerKey = "sl" | "entry" | "tp" | "trail" | "peak";

type TradeProgressMarker = {
  key: TradeProgressMarkerKey;
  label: string;
  value: number;
  percent: number;
};

type TradeProgressSnapshot = {
  mode: "normal" | "trail";
  slPercent: number;
  entryPercent: number;
  tpPercent: number;
  trailPercent: number | null;
  currentPercent: number | null;
  currentLabelPercent: number | null;
  currentTone: "positive" | "negative" | "neutral";
  currentLabel: string;
  markers: TradeProgressMarker[];
};

function computeTradeProgress(
  sl: number | null,
  entry: number | null,
  tp: number | null,
  current: number | null,
  options?: {
    trailPrice?: number | null;
    trailPeakPrice?: number | null;
    tailGuardArmed?: boolean;
    side?: PositionSide | null;
  }
): TradeProgressSnapshot | null {
  const tailGuardArmed = Boolean(options?.tailGuardArmed);
  const trailPrice = isFiniteNumber(options?.trailPrice) ? options?.trailPrice ?? null : null;
  const trailPeakPrice = isFiniteNumber(options?.trailPeakPrice) ? options?.trailPeakPrice ?? null : null;
  const side = options?.side ?? null;

  if (
    tailGuardArmed &&
    side &&
    isFiniteNumber(entry) &&
    trailPrice !== null &&
    isFiniteNumber(current) &&
    trailPeakPrice !== null
  ) {
    const isLong = side === "long";
    const markers = [
      { key: "entry" as const, label: "Entry", value: entry },
      { key: "trail" as const, label: "Trail", value: trailPrice },
      { key: "peak" as const, label: isLong ? "Max" : "Min", value: trailPeakPrice }
    ].sort((left, right) => (isLong ? left.value - right.value : right.value - left.value));

    const leftValue = markers[0]?.value;
    const rightValue = markers[markers.length - 1]?.value;
    const span = rightValue - leftValue;
    if (!Number.isFinite(span) || span === 0) {
      return null;
    }

    const toPercent = (value: number): number => ((value - leftValue) / span) * 100;
    const normalizedMarkers = markers.map((marker) => ({
      ...marker,
      percent: clampPercent(toPercent(marker.value))
    }));
    const entryRaw = toPercent(entry);
    const trailRaw = toPercent(trailPrice);
    const currentRaw = toPercent(current);
    const currentPercent = clampPercent(currentRaw);
    let currentTone: TradeProgressSnapshot["currentTone"] = "neutral";
    if (currentRaw > trailRaw + 0.2) {
      currentTone = "positive";
    } else if (currentRaw < trailRaw - 0.2) {
      currentTone = "negative";
    }

    return {
      mode: "trail",
      slPercent: clampPercent(trailRaw),
      entryPercent: clampPercent(entryRaw),
      tpPercent: clampPercent(toPercent(trailPeakPrice)),
      trailPercent: clampPercent(trailRaw),
      currentPercent,
      currentLabelPercent: Math.max(8, Math.min(92, currentPercent)),
      currentTone,
      currentLabel: "Now",
      markers: normalizedMarkers
    };
  }

  if (!isFiniteNumber(sl) || !isFiniteNumber(entry) || !isFiniteNumber(tp) || sl === tp) {
    return null;
  }

  const isLong = tp > entry;
  const markers = [
    { key: "sl" as const, label: "SN" as const, value: sl },
    { key: "entry" as const, label: "Entry" as const, value: entry },
    { key: "tp" as const, label: "TM" as const, value: tp }
  ].sort((left, right) => (isLong ? left.value - right.value : right.value - left.value));

  const leftValue = markers[0]?.value;
  const rightValue = markers[markers.length - 1]?.value;
  const span = rightValue - leftValue;
  if (!Number.isFinite(span) || span === 0) {
    return null;
  }

  const toPercent = (value: number): number => ((value - leftValue) / span) * 100;
  const normalizedMarkers = markers.map((marker) => ({
    ...marker,
    percent: clampPercent(toPercent(marker.value))
  }));
  const entryRaw = toPercent(entry);
  const slRaw = toPercent(sl);
  const tpRaw = toPercent(tp);
  const currentRaw = isFiniteNumber(current) ? toPercent(current) : null;
  const currentPercent = currentRaw === null ? null : clampPercent(currentRaw);

  let currentTone: TradeProgressSnapshot["currentTone"] = "neutral";
  if (currentRaw !== null) {
    if (currentRaw > entryRaw + 0.2) {
      currentTone = "positive";
    } else if (currentRaw < entryRaw - 0.2) {
      currentTone = "negative";
    }
  }

  return {
    mode: "normal",
    slPercent: clampPercent(slRaw),
    entryPercent: clampPercent(entryRaw),
    tpPercent: clampPercent(tpRaw),
    trailPercent: null,
    currentPercent,
    currentLabelPercent: currentPercent === null ? null : Math.max(8, Math.min(92, currentPercent)),
    currentTone,
    currentLabel: "Now",
    markers: normalizedMarkers
  };
}

function resolveBaseAsset(symbol: string | null | undefined): string | null {
  if (!symbol) {
    return null;
  }
  const normalized = symbol.trim().toUpperCase();
  if (!normalized) {
    return null;
  }

  for (const quoteAsset of COMMON_QUOTE_ASSETS) {
    if (normalized.endsWith(quoteAsset) && normalized.length > quoteAsset.length) {
      return normalized.slice(0, -quoteAsset.length);
    }
  }
  return normalized;
}

function formatAssetAmount(value: number | null | undefined, symbol: string | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "N/A";
  }
  const formatted = formatNumberValue(Math.abs(value), {
    minimumFractionDigits: 0,
    maximumFractionDigits: 6
  });
  const baseAsset = resolveBaseAsset(symbol);
  return baseAsset ? `${formatted} ${baseAsset}` : formatted;
}

function formatPercent(value: number | null): string {
  if (value === null || !Number.isFinite(value)) {
    return "N/A";
  }
  if (value > 0) {
    return `+${formatNumberValue(value, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%`;
  }
  if (value < 0) {
    return `${formatNumberValue(value, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%`;
  }
  return "0.00%";
}

function formatUnsignedPercent(value: number | null): string {
  if (value === null || !Number.isFinite(value)) {
    return "N/A";
  }
  return `${formatNumberValue(value, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%`;
}

function parseTradeTimestamp(value: string | null | undefined): number | null {
  return parseTimestampMs(value);
}

function formatTradeDuration(entryTime: string | null | undefined, exitTime: string | null | undefined): string {
  const entryTimestamp = parseTradeTimestamp(entryTime);
  const exitTimestamp = parseTradeTimestamp(exitTime);
  if (entryTimestamp === null || exitTimestamp === null || exitTimestamp <= entryTimestamp) {
    return "N/A";
  }

  const durationSeconds = Math.round((exitTimestamp - entryTimestamp) / 1000);
  const durationMinutes = Math.floor(durationSeconds / 60);
  const days = Math.floor(durationMinutes / 1440);
  const hours = Math.floor((durationMinutes % 1440) / 60);
  const minutes = durationMinutes % 60;

  if (days > 0) {
    return `${days}d ${hours}h`;
  }
  if (hours > 0) {
    return `${hours}h ${minutes}m`;
  }
  return `${Math.max(1, minutes)}m`;
}

function tradeHistoryToneClass(netPnl: number | null): string {
  if (netPnl === null || !Number.isFinite(netPnl)) {
    return "trade-history-item trade-history-item-neutral";
  }
  if (netPnl > 0) {
    return "trade-history-item trade-history-item-positive";
  }
  if (netPnl < 0) {
    return "trade-history-item trade-history-item-negative";
  }
  return "trade-history-item trade-history-item-neutral";
}

function tradeHistoryPnlPillClass(netPnl: number | null): string {
  if (netPnl === null || !Number.isFinite(netPnl)) {
    return "trade-history-pnl trade-history-pnl-neutral";
  }
  if (netPnl > 0) {
    return "trade-history-pnl trade-history-pnl-positive";
  }
  if (netPnl < 0) {
    return "trade-history-pnl trade-history-pnl-negative";
  }
  return "trade-history-pnl trade-history-pnl-neutral";
}

function formatSignedUsd(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "N/A";
  }
  const absolute = formatNumberValue(Math.abs(value), {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  });
  if (value > 0) {
    return `+$${absolute}`;
  }
  if (value < 0) {
    return `-$${absolute}`;
  }
  return "$0.00";
}

function formatSignedUsdCompact(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "N/A";
  }
  const absolute = formatNumberValue(Math.abs(value), {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  });
  if (value > 0) {
    return `+$${absolute}`;
  }
  if (value < 0) {
    return `-$${absolute}`;
  }
  return "$0.00";
}

function formatExitReason(value: string | null | undefined): string {
  if (!value || typeof value !== "string") {
    return "N/A";
  }
  return value
    .split("_")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

function formatTriggerTrace(value: string | null | undefined): string {
  if (!value || typeof value !== "string") {
    return "I opened this trade on an earlier signal";
  }
  if (value === "manual_suggestion") {
    return "I opened this trade on your instruction";
  }
  if (value === "strategy_rules") {
    return "I opened this trade under our contract";
  }
  return `I opened this trade on ${formatExitReason(value)}`;
}

function formatStakeModeTrace(value: string | null | undefined): string | null {
  if (!value || typeof value !== "string") {
    return null;
  }
  if (value === "half") {
    return "with half stake";
  }
  if (value === "full") {
    return "with full stake";
  }
  return `with ${formatExitReason(value).toLowerCase()}`;
}

function formatTraceNumber(value: number | null | undefined): string | null {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return null;
  }
  return formatNumberValue(value, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function buildTradeOpenTrace(trade: TradeHistoryItem): string {
  const parts: string[] = [formatTriggerTrace(trade.trigger)];
  const stakeModeTrace = formatStakeModeTrace(trade.stake_mode);
  const entryRsiTrace = formatTraceNumber(trade.entry_rsi);

  if (stakeModeTrace) {
    parts.push(stakeModeTrace);
  }
  if (entryRsiTrace) {
    parts.push(`at RSI ${entryRsiTrace}`);
  }

  return `${parts.join(" ")}.`;
}

function buildTradeRoiTrace(roiPct: number | null): string | null {
  if (roiPct === null || !Number.isFinite(roiPct)) {
    return null;
  }
  if (roiPct > 0) {
    return `with ${formatUnsignedPercent(roiPct)} gain`;
  }
  if (roiPct < 0) {
    return `with ${formatUnsignedPercent(Math.abs(roiPct))} loss`;
  }
  return "at break-even";
}

function appendTradeOutcomeTrace(base: string, roiPct: number | null): string {
  const roiTrace = buildTradeRoiTrace(roiPct);
  if (!roiTrace) {
    return `${base}.`;
  }
  return `${base} ${roiTrace}.`;
}

function buildTradeCloseTrace(trade: TradeHistoryItem, roiPct: number | null): string {
  const exitReason = trade.exit_reason ?? "";
  const exitRsiTrace = formatTraceNumber(trade.exit_rsi);
  const exitThresholdTrace = formatTraceNumber(trade.exit_threshold);

  if (!exitReason) {
    return "I have no record of why it closed.";
  }

  if (exitReason === "manual_close") {
    return appendTradeOutcomeTrace("I closed it on your instruction", roiPct);
  }
  if (exitReason === "liquidation") {
    return appendTradeOutcomeTrace("Binance liquidated it", roiPct);
  }
  if (exitReason === "stop_loss") {
    return appendTradeOutcomeTrace("My Safety Net closed it", roiPct);
  }
  if (exitReason === "take_profit" && trade.via_tail_guard) {
    return appendTradeOutcomeTrace("My Tail Guard closed it", roiPct);
  }
  if (exitReason === "take_profit") {
    return appendTradeOutcomeTrace("I closed it at the Treasure Mark", roiPct);
  }
  if (exitReason === "rsi_extreme") {
    if (exitRsiTrace && exitThresholdTrace) {
      return appendTradeOutcomeTrace(`I closed it when RSI reached ${exitRsiTrace} (limit ${exitThresholdTrace})`, roiPct);
    }
    if (exitRsiTrace) {
      return appendTradeOutcomeTrace(`I closed it at RSI ${exitRsiTrace}`, roiPct);
    }
    return appendTradeOutcomeTrace("I closed it at the RSI limit", roiPct);
  }
  return appendTradeOutcomeTrace(`I recorded the exit as ${formatExitReason(trade.exit_reason).toLowerCase()}`, roiPct);
}

function buildTradeNarration(trade: TradeHistoryItem, roiPct: number | null): string {
  return `${buildTradeOpenTrace(trade)} ${buildTradeCloseTrace(trade, roiPct)}`.replace(/\s+/g, " ").trim();
}

function formatDateTimeEuCompact(value: unknown, fallback = "N/A"): string {
  const formatted = formatDateTimeEu(value, fallback);
  if (formatted === fallback) {
    return fallback;
  }

  const fullMatch = formatted.match(/^(\d{2})\.(\d{2})\.\d{4}\s(\d{2}:\d{2}):\d{2}$/);
  if (fullMatch) {
    return `${fullMatch[1]}.${fullMatch[2]} ${fullMatch[3]}`;
  }

  return formatted.replace(/:\d{2}$/, "");
}

function formatDateTimeEuTimeFirst(value: unknown, fallback = "N/A"): string {
  const formatted = formatDateTimeEu(value, fallback);
  if (formatted === fallback) {
    return fallback;
  }

  const fullMatch = formatted.match(/^(\d{2}\.\d{2}\.\d{4})\s(\d{2}:\d{2}:\d{2})$/);
  if (fullMatch) {
    return `${fullMatch[2]} ${fullMatch[1]}`;
  }

  return formatted;
}

type TargetPnlPreview = {
  pnlUsd: number;
  tone: "positive" | "negative" | "neutral";
};

function computeTargetPnlPreview(
  side: "long" | "short" | null,
  entryPrice: number | null,
  positionSize: number | null,
  rawValue: string,
  fallbackTargetPrice: number | null
): TargetPnlPreview | null {
  const trimmed = rawValue.trim();
  const targetPrice = trimmed ? Number(trimmed) : fallbackTargetPrice;
  const safeTargetPrice = typeof targetPrice === "number" && Number.isFinite(targetPrice) ? targetPrice : null;
  if (
    !side ||
    safeTargetPrice === null ||
    safeTargetPrice <= 0 ||
    !isFiniteNumber(entryPrice) ||
    !isFiniteNumber(positionSize)
  ) {
    return null;
  }

  const pnlUsd =
    side === "long" ? (safeTargetPrice - entryPrice) * positionSize : (entryPrice - safeTargetPrice) * positionSize;
  const tone = pnlUsd > 0 ? "positive" : pnlUsd < 0 ? "negative" : "neutral";
  return { pnlUsd, tone };
}

function closePositionButtonClass(unrealizedPnl: number | null): string {
  if (unrealizedPnl === null) {
    return "button-neutral";
  }
  if (unrealizedPnl > 0) {
    return "button-success";
  }
  if (unrealizedPnl < 0) {
    return "button-danger";
  }
  return "button-neutral";
}

function describeExtremeRsiExit(side: PositionSide | null, config: EditableConfig | null): string {
  const params = config?.params;
  if (side === "long") {
    const threshold = params?.rsi_extreme_long;
    return isFiniteNumber(threshold)
      ? `Exit on extreme RSI above ${formatNumberValue(threshold, { minimumFractionDigits: 0, maximumFractionDigits: 2 })}.`
      : "Exit on extreme long RSI.";
  }
  if (side === "short") {
    const threshold = params?.rsi_extreme_short;
    return isFiniteNumber(threshold)
      ? `Exit on extreme RSI below ${formatNumberValue(threshold, { minimumFractionDigits: 0, maximumFractionDigits: 2 })}.`
      : "Exit on extreme short RSI.";
  }
  return "Exit on extreme RSI.";
}

function normalizeControlAction(action: ControlActionLike | null | undefined): ControlAction | null {
  if (!action) {
    return null;
  }

  const normalized = action.replaceAll("-", "_");
  if (
    normalized === "start" ||
    normalized === "stop" ||
    normalized === "restart" ||
    normalized === "close_position" ||
    normalized === "suggest_trade" ||
    normalized === "update_sl" ||
    normalized === "update_tp"
  ) {
    return normalized;
  }

  return null;
}

function instructionActionLabel(action: ControlActionLike | null | undefined): string {
  const normalized = normalizeControlAction(action);
  switch (normalized) {
    case "start":
      return "Open the office";
    case "stop":
      return "Close the office";
    case "restart":
      return "Restart the office";
    case "close_position":
      return "Close the trade";
    case "suggest_trade":
      return "Act on your suggestion";
    case "update_sl":
      return "Reset the Safety Net";
    case "update_tp":
      return "Move the Treasure Mark";
    default:
      return "Carry out your instruction";
  }
}

function isInstructionTerminal(status: string | undefined): boolean {
  return status === "completed" || status === "failed";
}

function isProminentInstruction(action: ControlActionLike | null | undefined): boolean {
  const normalized = normalizeControlAction(action);
  return (
    normalized === "start" ||
    normalized === "stop" ||
    normalized === "restart" ||
    normalized === "close_position" ||
    normalized === "suggest_trade"
  );
}

function instructionStatusTitle(status: string | undefined): string {
  if (status === "completed") {
    return "Instruction processed";
  }
  if (status === "failed") {
    return "Instruction failed";
  }
  return "Instruction in motion";
}

function instructionStatusLabel(status: string | undefined): string {
  if (status === "completed") {
    return "Completed";
  }
  if (status === "failed") {
    return "Failed";
  }
  if (status === "processing") {
    return "Processing";
  }
  return "Pending";
}

function instructionOverlaySummary(action: ControlActionLike | null): string {
  switch (normalizeControlAction(action)) {
    case "start": return "I'm opening the floor.";
    case "stop": return "I'm pausing new trades.";
    case "restart": return "I'm reopening the office with your contract.";
    case "close_position": return "I'm placing the closing order on Binance.";
    case "suggest_trade": return "I'm checking your trade suggestion.";
    default: return "I'm working on your instruction.";
  }
}

function officeGreeting(data: StatusPayload): string {
  if (data.warnings.length) return "I've flagged a problem in the Office.";
  const position = data.open_trade_info;
  const symbol = data.symbol || "the market";
  if (data.trading_enabled === false) {
    return position ? `I've paused new trades. Your ${symbol} ${position.side} is still on my books.` : "I've paused new trades.";
  }
  if (position) return `I have a ${position.side} on ${symbol}.`;
  return data.bot_status ? `I'm watching ${symbol} for an opportunity.` : "Here's my latest report.";
}

export default function OfficePanel({onReport}:{onReport?:(report:StatusPayload)=>void}): JSX.Element {
  const desk = useDesk();
  const [manage,setManage] = useState(false);
  const active = usePanelActive();
  const [data, setData] = useState<StatusPayload | null>(null);
  useEffect(()=>{if(data)onReport?.(data);},[data,onReport]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [wsFallbackActive, setWsFallbackActive] = useState<boolean>(false);
  const [busyAction, setBusyAction] = useState<ControlEndpoint | null>(null);
  const [controlError, setControlError] = useState<string | null>(null);
  const [receipts, setReceipts] = useState<CommandStatus[]>([]);
  const [commandStatus, setCommandStatus] = useState<CommandStatus | null>(null);
  const [dismissedInstructionId, setDismissedInstructionId] = useState<string | null>(null);
  const [pinnedInstructionId, setPinnedInstructionId] = useState<string | null>(null);
  const [showTradeSuggestions, setShowTradeSuggestions] = useState<boolean>(false);
  const [slValue, setSlValue] = useState<string>("");
  const [tpValue, setTpValue] = useState<string>("");
  const [positionExpanded, setPositionExpanded] = useState<boolean>(false);
  const [tradeHistory, setTradeHistory] = useState<TradeHistoryItem[]>([]);
  const [tradeHistoryError, setTradeHistoryError] = useState<string | null>(null);
  const [tradeHistoryLoading, setTradeHistoryLoading] = useState<boolean>(true);
  const [tradeHistoryPage, setTradeHistoryPage] = useState<number>(0);
  const [tradeHistoryTotal, setTradeHistoryTotal] = useState<number>(0);
  const [tradeHistoryPageCount, setTradeHistoryPageCount] = useState<number>(0);
  const [performanceWindow, setPerformanceWindow] = useState<PerformanceWindowKey>("30d");
  const [performanceSummary, setPerformanceSummary] = useState<TradePerformanceSummaryResponse | null>(null);
  const [performanceSummaryError, setPerformanceSummaryError] = useState<string | null>(null);
  const [performanceSummaryLoading, setPerformanceSummaryLoading] = useState<boolean>(true);

  async function loadStatus(silent = false): Promise<void> {
    if (!silent) {
      setLoading(true);
    }
    try {
      const payload = await fetchApi<StatusPayload>("/api/status");
      setData(payload);
      setError(null);
    } catch {
      setError("I couldn't refresh the Office.");
    } finally {
      if (!silent) {
        setLoading(false);
      }
    }
  }

  async function loadTradeHistory(
    windowKey: PerformanceWindowKey,
    page: number,
    silent = false
  ): Promise<void> {
    if (!silent) {
      setTradeHistoryLoading(true);
    }
    const selectedWindow = PERFORMANCE_WINDOWS.find((windowOption) => windowOption.key === windowKey) ?? PERFORMANCE_WINDOWS[0];
    const searchParams = new URLSearchParams({
      page: String(page),
      page_size: String(TRADE_HISTORY_PAGE_SIZE)
    });
    if (selectedWindow.lookbackDays !== null) {
      searchParams.set("lookback_days", String(selectedWindow.lookbackDays));
    }
    try {
      const payload = await fetchApi<TradeHistoryResponse>(`/api/history/trades?${searchParams.toString()}`);
      setTradeHistory(payload.trades);
      setTradeHistoryTotal(payload.total_trades);
      setTradeHistoryPageCount(payload.total_pages);
      setTradeHistoryPage(payload.page);
      setTradeHistoryError(null);
    } catch {
      setTradeHistoryError("I couldn't retrieve my trade history.");
    } finally {
      if (!silent) {
        setTradeHistoryLoading(false);
      }
    }
  }

  async function loadPerformanceSummary(windowKey: PerformanceWindowKey, silent = false): Promise<void> {
    if (!silent) {
      setPerformanceSummaryLoading(true);
    }
    const selectedWindow = PERFORMANCE_WINDOWS.find((windowOption) => windowOption.key === windowKey) ?? PERFORMANCE_WINDOWS[0];
    const query = selectedWindow.lookbackDays === null ? "" : `?lookback_days=${selectedWindow.lookbackDays}`;
    try {
      const payload = await fetchApi<TradePerformanceSummaryResponse>(`/api/history/summary${query}`);
      setPerformanceSummary(payload);
      setPerformanceSummaryError(null);
    } catch (err) {
      setPerformanceSummaryError(err instanceof Error ? err.message : "Failed to load performance");
    } finally {
      if (!silent) {
        setPerformanceSummaryLoading(false);
      }
    }
  }

  async function runControlAction(
    endpoint: ControlEndpoint,
    options?: { decision?: Decision; body?: unknown; closeFloor?: boolean }
  ): Promise<void> {
    if (busyAction || (options?.decision && !await ask(options.decision))) return;
    if (endpoint === "suggest-trade") setShowTradeSuggestions(false);
    setBusyAction(endpoint);
    setControlError(null);
    setCommandStatus(null);
    try {
      await sendInstruction(endpoint, !!options?.closeFloor, {
        submit: (step) => {
          const bound = ["close-position", "update-sl", "update-tp"].includes(step);
          const id = data?.futures_guard?.position_id;
          if (bound && !id) throw new Error("Refresh Office before changing a position.");
          const query = bound ? "?position_id=" + encodeURIComponent(id!) : "";
          return fetchApi<CommandStatus>(`/api/control/${step}${query}`, {
            method: "POST", body: options?.body, signal: AbortSignal.timeout(15000)
          });
        },
        read: (id) => fetchApi<CommandStatus>(`/api/control/commands/${encodeURIComponent(id)}`, {
          signal: AbortSignal.timeout(5000)
        }),
        wait: () => new Promise(resolve => window.setTimeout(resolve, COMMAND_POLL_MS)),
        report: (result) => {
          if (result.action === "stop" || result.action === "close_position" || ["failed", "unknown"].includes(result.status)) {
            setReceipts(previous => previous.some(r => r.command_id === result.command_id)
              ? previous.map(r => r.command_id === result.command_id ? result : r)
              : [...previous, result]);
          } else if (result.status === "completed") {
            setCommandStatus(result);
          }
        }
      });
    } finally {
      setBusyAction(null);
      void loadStatus(true);
    }
  }

  async function runUpdate(endpoint: "update-sl" | "update-tp", rawValue: string): Promise<void> {
    const numericValue = Number(rawValue);
    if (!Number.isFinite(numericValue) || numericValue <= 0) {
      setControlError("I need a price above zero.");
      return;
    }

    const label = endpoint === "update-sl" ? "SL" : "TP";
    await runControlAction(endpoint, {
      body: { value: numericValue },
      decision: {
        title: `Update ${label}`, action: `Set ${label}`,
        message: `I'll change the ${label} for your open Futures trade.`,
        details: [...positionDetails, ["New price", String(numericValue)]]
      }
    });
  }

  async function runBreakEvenSafetyNet(): Promise<void> {
    if (!isFiniteNumber(breakEvenTargetPrice) || breakEvenTargetPrice <= 0) {
      setControlError("I can't verify the break-even price yet.");
      return;
    }

    await runControlAction("update-sl", {
      body: { value: breakEvenTargetPrice },
      decision: {
        title: "Bring the Net to Even", action: "Move Safety Net",
        message: "I'll move your Safety Net to the break-even price.",
        details: [...positionDetails, ["New Safety Net", String(breakEvenTargetPrice)]]
      }
    });
  }

  async function runSuggestedTrade(side: TradeSuggestionSide): Promise<void> {
    const direction = side === "buy" ? "long" : "short";
    const sizing = data?.daily_market?.[direction];
    const details: [string,string][] = [];
    if (sizing) {
      details.push(["Direction",direction.toUpperCase()],["Daily reading",sizing.manual_label],
        ["Manual allocation",`${sizing.manual_pct}%`],["Leverage",formatLeverage(data?.leverage)]);
      if (sizing.estimated_size != null) details.push(["Est. position",formatAssetAmount(sizing.estimated_size,data?.symbol)]);
      if (sizing.estimated_margin != null) details.push(["Est. margin",formatUsd(sizing.estimated_margin)]);
    }
    await runControlAction("suggest-trade", {
      body: { side },
      decision: {
        title: `Suggest a ${side} on ${data?.symbol ?? "the configured pair"}`,
        action: side === "buy" ? "Suggest Buy" : "Suggest Sell",
        details,
        message: `I'll check your ${direction.toUpperCase()} on the next tick and open a real Futures trade if it passes my risk checks.${tradingEnabled ? "" : " I'll also resume trading."}${sizing ? " The final size may vary." : ""}`
      }
    });
  }

  async function runCloseFloorFlow(): Promise<void> {
    await runControlAction("stop", {
      closeFloor: hasOpenPosition,
      decision: {
        title: "Close the Floor", action: hasOpenPosition ? "Close & Pause" : "Pause Trades",
        message: hasOpenPosition
          ? "I'll place the closing order on Binance, then pause new Futures trades. The position can stay open while I wait for the fill."
          : "I'll pause new Futures trades.",
        details: positionDetails, danger: hasOpenPosition
      }
    });
  }

  useEffect(() => {
    if (!active) return;
    return subscribeStatus<StatusPayload>(online => {
      setWsConnected(online);
      setWsFallbackActive(!online);
    }, status => {
      setData(status);
      setError(null);
      setLoading(false);
    });
  }, [active]);

  useEffect(() => {
    if (!active) return;
    void loadTradeHistory(performanceWindow, tradeHistoryPage, false);
    const intervalId = window.setInterval(() => {
      void loadTradeHistory(performanceWindow, tradeHistoryPage, true);
    }, POLL_MS);

    return () => {
      window.clearInterval(intervalId);
    };
  }, [active, performanceWindow, tradeHistoryPage]);

  useEffect(() => {
    if (!active) return;
    void loadPerformanceSummary(performanceWindow, false);
    const intervalId = window.setInterval(() => {
      void loadPerformanceSummary(performanceWindow, true);
    }, POLL_MS);

    return () => {
      window.clearInterval(intervalId);
    };
  }, [active, performanceWindow]);

  useEffect(() => {
    if (!active) return;
    void loadStatus(false);
    if (wsConnected) {
      return () => undefined;
    }
    const intervalId = window.setInterval(() => {
      void loadStatus(true);
    }, POLL_MS);

    return () => {
      window.clearInterval(intervalId);
    };
  }, [active, wsConnected]);

  useEffect(() => {
    if (!commandStatus?.command_id) {
      return;
    }
    setDismissedInstructionId(null);
    setPinnedInstructionId(null);
  }, [commandStatus?.command_id]);

  useEffect(() => {
    if (!commandStatus?.command_id || !isInstructionTerminal(commandStatus.status)) {
      return () => undefined;
    }
    if (dismissedInstructionId === commandStatus.command_id) {
      return () => undefined;
    }
    if (pinnedInstructionId === commandStatus.command_id) {
      return () => undefined;
    }

    const timeoutId = window.setTimeout(() => {
      setDismissedInstructionId(commandStatus.command_id);
    }, INSTRUCTION_TOAST_AUTO_DISMISS_MS);

    return () => {
      window.clearTimeout(timeoutId);
    };
  }, [commandStatus, dismissedInstructionId, pinnedInstructionId]);

  const guard = data?.futures_guard;
  const guardNotice = guard?.issue || guard?.review || (guard?.pending && "Awaiting exchange confirmation.");
  const openTradeInfo = guard?.pending === "Entry" ? null : data?.open_trade_info ?? null;
  const sl = openTradeInfo?.sl ?? null;
  const tp = openTradeInfo?.tp ?? null;
  const liquidationPrice = openTradeInfo?.liq_price ?? null;
  const unrealizedPnl = openTradeInfo?.unrealized_pnl ?? null;
  const roiPercent = openTradeInfo?.roi_pct ?? null;
  const entryPrice = openTradeInfo?.entry ?? null;
  const breakEvenPrice = openTradeInfo?.break_even_price ?? null;
  const breakEvenTargetPrice = isFiniteNumber(breakEvenPrice) ? breakEvenPrice : entryPrice;
  const positionSize = openTradeInfo?.size ?? null;
  const marginUsed = openTradeInfo?.margin_used ?? null;
  const lastPrice = data?.last_price ?? null;
  const openTime = formatDateTimeEuTimeFirst(openTradeInfo?.entry_time ?? null);
  const hasOpenPosition = openTradeInfo !== null;
  const openTradeSide = openTradeInfo?.side ?? null;
  const tradingEnabled = data?.trading_enabled ?? true;
  const { ask, dialog } = useConfirmation(JSON.stringify([
    data?.symbol, tradingEnabled, openTradeInfo?.entry_time, openTradeSide, positionSize, entryPrice, sl, tp, breakEvenPrice
  ]));
  const positionDetails: [string, string][] = openTradeInfo ? [
    ["Position", `${data?.symbol ?? ""} ${openTradeInfo.side.toUpperCase()}`],
    ["Size", String(openTradeInfo.size)], ["Entry", formatPrice(openTradeInfo.entry)],
    ["Last price",formatPrice(lastPrice)],["Floating PnL",formatUnrealizedPnlUsd(unrealizedPnl)]
  ] : [];
  const botStatus = data?.bot_status ?? null;
  const tradeStatus = data?.trade_status ?? null;
  const selectedPerformanceWindow =
    PERFORMANCE_WINDOWS.find((windowOption) => windowOption.key === performanceWindow) ?? PERFORMANCE_WINDOWS[0];
  const tradeHistoryPageIndex = Math.max(0, Math.min(tradeHistoryPage, Math.max(0, tradeHistoryPageCount - 1)));
  const tradeHistoryRangeStart = tradeHistoryTotal > 0 ? tradeHistoryPageIndex * TRADE_HISTORY_PAGE_SIZE + 1 : 0;
  const tradeHistoryRangeEnd =
    tradeHistoryTotal > 0
      ? Math.min(tradeHistoryPageIndex * TRADE_HISTORY_PAGE_SIZE + tradeHistory.length, tradeHistoryTotal)
      : 0;
  const performanceNetPnl = performanceSummary?.net_pnl_total ?? null;
  const performanceWinRate = performanceSummary?.win_rate_pct ?? null;
  const performanceClosedTrades = performanceSummary?.total_trades ?? 0;
  const positionSummaryText = guard?.pending ? `${guard.pending} pending`
    : guard?.issue ? "Reconciliation required" : tradeStatus?.label;
  const positionUpnlBadgeText = positionSummaryBadgeText(hasOpenPosition, roiPercent);
  const showPositionUpnlBadge = positionUpnlBadgeText !== null;
  const positionUpnlBadgeClass = positionSummaryBadgeClass(hasOpenPosition, roiPercent);
  const tradeSummaryDirectionSide = hasOpenPosition ? normalizePositionSide(openTradeSide) : null;
  const statusIntentText = statusIntentBadgeText(botStatus);
  const statusIntentClass = statusIntentBadgeClass(botStatus);
  const tailGuardArmed = Boolean(openTradeInfo?.trail_active || data?.trailing_state?.trail_active);
  const trailGuardPrice = openTradeInfo?.trail_price ?? data?.trailing_state?.trail_price ?? null;
  const trailPeakPrice =
    openTradeSide === "short"
      ? openTradeInfo?.trail_min ?? data?.trailing_state?.trail_min ?? null
      : openTradeInfo?.trail_max ?? data?.trailing_state?.trail_max ?? null;
  const extremeRsiThreshold = openTradeInfo?.extreme_rsi_threshold ?? null;
  const extremeRsiPriceEstimate = openTradeInfo?.extreme_rsi_price_estimate ?? null;
  const extremeRsiInterval = openTradeInfo?.extreme_rsi_interval ?? null;
  const extremeRsiCurrentValue = openTradeInfo?.extreme_rsi_current_value ?? null;
  const effectiveSafetyNetPrice =
    tailGuardArmed && isFiniteNumber(trailGuardPrice) ? trailGuardPrice : sl;
  const tradeProgress = computeTradeProgress(effectiveSafetyNetPrice, entryPrice, tp, lastPrice, {
    trailPrice: trailGuardPrice,
    trailPeakPrice: trailPeakPrice ?? lastPrice,
    tailGuardArmed,
    side: openTradeSide
  });
  const slDraftPreview = computeTargetPnlPreview(openTradeSide, entryPrice, positionSize, slValue, effectiveSafetyNetPrice);
  const tpDraftPreview = computeTargetPnlPreview(openTradeSide, entryPrice, positionSize, tpValue, tp);
  const extremeRsiPreview = computeTargetPnlPreview(openTradeSide, entryPrice, positionSize, "", extremeRsiPriceEstimate);
  const alreadyAtBreakEvenOrBetter =
    !isFiniteNumber(breakEvenTargetPrice) ||
    (openTradeSide === "long" && isFiniteNumber(effectiveSafetyNetPrice) && effectiveSafetyNetPrice >= breakEvenTargetPrice) ||
    (openTradeSide === "short" && isFiniteNumber(effectiveSafetyNetPrice) && effectiveSafetyNetPrice <= breakEvenTargetPrice);
  const showBreakEvenSafetyNetAction =
    hasOpenPosition &&
    !tailGuardArmed &&
    isFiniteNumber(breakEvenTargetPrice) &&
    isFiniteNumber(unrealizedPnl) &&
    unrealizedPnl > 0 &&
    !alreadyAtBreakEvenOrBetter;
  const pendingInstructionAction = busyAction;
  const showInstructionOverlay = busyAction !== "close-position" && busyAction !== "stop" && isProminentInstruction(busyAction);
  const showInstructionToast =
    commandStatus !== null &&
    isInstructionTerminal(commandStatus.status) &&
    dismissedInstructionId !== commandStatus.command_id;
  const toastCanAutoDismiss =
    commandStatus !== null &&
    isInstructionTerminal(commandStatus.status) &&
    pinnedInstructionId !== commandStatus.command_id;
  const toastIsPinned =
    commandStatus !== null &&
    pinnedInstructionId === commandStatus.command_id;

  const desktop = Boolean(desk);
  useEffect(() => {
    setManage(false);
    if (desktop && hasOpenPosition) setPositionExpanded(true);
  }, [desktop, hasOpenPosition, openTradeInfo?.entry_time]);

  useEffect(() => {
    if (!hasOpenPosition) {
      setPositionExpanded(false);
      return;
    }
    setShowTradeSuggestions(false);
  }, [hasOpenPosition]);

  const tradeActions = (
    <div className="position-controls-actions">
      {desk && <button type="button" className="dialog-user-btn" aria-expanded={manage} aria-controls="trade-levels"
        onClick={()=>setManage(!manage)}>{manage?"Hide Controls":"Manage Trade"}</button>}
      <button
        type="button"
        className={`position-close-btn dialog-user-btn ${desk?"button-danger":closePositionButtonClass(unrealizedPnl)}`}
        onClick={() => void runControlAction("close-position", {
          decision: {
            title: "Close This Trade", action: "Close Trade", danger: true,
            message: "I'll place a market order to close this position. I'll record the exit once Binance confirms the fill.",
            details: [...positionDetails,["New entries",tradingEnabled?"Remain enabled":"Remain paused"]]
          }
        })}
        disabled={busyAction !== null || !hasOpenPosition}
      >
        Close<span className="wide-word"> This</span> Trade
      </button>
    </div>
  );

  return (
    <section className="panel page-shell office-panel">
      {showInstructionOverlay ? (
        <div className="instruction-overlay" role="status" aria-live="polite" aria-label="Instruction in motion">
          <div className="instruction-overlay-card">
            <span className="instruction-overlay-seal" aria-hidden="true" />
            <div className="instruction-overlay-copy">
              <span className="instruction-overlay-eyebrow">Instruction in motion</span>
              <strong className="instruction-overlay-title">{instructionActionLabel(pendingInstructionAction)}</strong>
              <p className="instruction-overlay-message">{instructionOverlaySummary(pendingInstructionAction)}</p>
            </div>
          </div>
        </div>
      ) : null}
      {showInstructionToast && commandStatus ? (
        <div
          className={`instruction-toast instruction-toast-${commandStatus.status ?? "pending"}${toastCanAutoDismiss ? " instruction-toast-timer-active" : ""}${toastIsPinned ? " instruction-toast-pinned" : ""}`}
          role="status"
          aria-live="polite"
          onClick={() => {
            if (isInstructionTerminal(commandStatus.status)) {
              setPinnedInstructionId(commandStatus.command_id);
            }
          }}
        >
          {isInstructionTerminal(commandStatus.status) ? (
            <span
              className="instruction-toast-timer-bar"
              style={{ animationDuration: `${INSTRUCTION_TOAST_AUTO_DISMISS_MS}ms` }}
              aria-hidden="true"
            />
          ) : null}
          <div className="instruction-toast-head">
            <div className="instruction-toast-title-group">
              <span className="instruction-toast-title">{instructionStatusTitle(commandStatus.status)}</span>
              <span className="instruction-toast-action">{instructionActionLabel(commandStatus.action)}</span>
            </div>
            <button
              type="button"
              className="instruction-toast-dismiss"
              onClick={(event) => {
                event.stopPropagation();
                setDismissedInstructionId(commandStatus.command_id);
              }}
              aria-label="Dismiss instruction notice"
            >
              ×
            </button>
          </div>
          <p className="dialog-scrooge instruction-toast-message">
            {commandStatus.message || "I'm working on your instruction."}
          </p>
        </div>
      ) : null}
      {receipts.map(receipt => {
        const issue = receipt.status === "failed" || receipt.status === "unknown";
        const pending = !issue && receipt.status !== "completed";
        const close = receipt.action === "close_position";
        return (
          <div key={receipt.command_id} className={`dialog-scrooge office-receipt${issue ? " dialog-scrooge-error" : ""}`} role={issue ? "alert" : "status"}>
            <strong>{close ? "Close This Trade" : receipt.action === "stop" ? "Pause Trades" : instructionActionLabel(receipt.action)}
              {desk && <> · {receipt.status==="unknown"?"Unconfirmed":receipt.status==="completed"?"Processed":instructionStatusLabel(receipt.status)}</>}
            </strong>
            <span>
              {pending ? "I've received your instruction." : issue ? (
                <>{receipt.status === "failed" ? "I couldn't complete your instruction. " : ""}{receipt.message} <Link href="/logs">Ledger</Link></>
              ) : close ? (
                <>I placed the closing order. Check the <Link href="/logs">Ledger</Link> for the fill.</>
              ) : "I've paused new Futures trades."}
            </span>
            {!pending ? (
              <button type="button" className="instruction-toast-dismiss" aria-label="Dismiss instruction notice"
                onClick={() => setReceipts(prev => prev.filter(r => r.command_id !== receipt.command_id))}>
                &times;
              </button>
            ) : null}
          </div>
        );
      })}
      {dialog}
      {controlError ? <p className="dialog-scrooge dialog-scrooge-error">{controlError}</p> : null}
      {loading && !data ? <p className="dialog-scrooge">Let me check my books.</p> : null}
      {error ? <p className="dialog-scrooge dialog-scrooge-error" role="alert">{error}{data && " Here's my last report."}</p> : null}
      {data ? (
        <>
          {desk && <SectionLinks items={[
            ["Trade",".status-strip"],...(data.daily_market ? [["Intelligence",".asset-intel"] as [string,string]] : []),
            ["History",".status-performance-strip"],["Contract",".page-bottom-section"]
          ]}/>}
          {!error && <p className="dialog-scrooge">
            {guardNotice ? "I've blocked new entries while I check the position with Binance." : desk && !data.warnings.length && tradingEnabled && openTradeInfo
              ? `I'm managing a ${openTradeInfo.side.toUpperCase()} on ${data.symbol}.${tailGuardArmed?" The Tail Guard is armed.":""}`
              : officeGreeting(data)}
            {!error && wsFallbackActive ? ` I check for updates every ${POLL_MS / 1000} seconds.` : null}
            {desk && data.warnings.length>0 && <> <a href="#office-flags">Review Red Flags →</a></>}
          </p>}
          <div className="section-block">
            <div className="status-strip">
              {desk && hasOpenPosition && <div className="status-chip desk-pnl">
                <span className="status-chip-label">Floating PnL</span>
                <span className={unrealizedPnlClass(unrealizedPnl)}>{formatUnrealizedPnlUsd(unrealizedPnl)}</span>
              </div>}
              <div className="status-chip">
                <span className="status-chip-label">Status</span>
                <span className="status-chip-value">
                  <span className={statusBadgeClass(botStatus)}>
                    {botStatus?.label ?? "N/A"}
                  </span>
                  {!desk && statusIntentText && statusIntentClass ? (
                    <span className={statusIntentClass}>{statusIntentText}</span>
                  ) : null}
                </span>
              </div>
              <div className="status-chip">
                <span className="status-chip-label">Vault</span>
                <span className="metric-value vault-value">
                  {formatVaultAmount(data.balance)}
                  {typeof data.balance === "number" && Number.isFinite(data.balance) ? (
                    <span className="vault-dollar" aria-hidden="true">
                      $
                    </span>
                  ) : null}
                </span>
              </div>
            </div>
            <p className="status-helper">
              <span className="status-helper-primary">
                <span className="wide-word">Ticker: </span><span className="status-helper-value">{displayValue(data.symbol)}</span>
                <span className="status-helper-separator status-helper-separator-primary" aria-hidden="true">
                  •
                </span>
                <span className="wide-word">Leverage: </span><span className="status-helper-value">{formatLeverage(data.leverage)}</span>
              </span>
              <span className="status-helper-separator status-helper-separator-secondary" aria-hidden="true">
                •
              </span>
              <span className="status-helper-last-price">
                Last<span className="wide-word"> Price</span>: <span className="status-helper-value">{formatPrice(lastPrice)}</span>
              </span>
            </p>
            {guardNotice && (
              <ul className="warning-list" role="status">
                <li>
                  {guardNotice} New Futures entries blocked.
                  {guard?.checked_at && (
                    <> Last check: {guard.symbol} {guard.amount == null ? "unknown" : guard.amount === 0 ? "flat" : `${guard.amount < 0 ? "SHORT" : "LONG"} ${Math.abs(guard.amount)}`}{guard.entry ? ` @ ${formatPrice(guard.entry)}` : ""} ({guard.checked_at} UTC).</>
                  )}
                </li>
              </ul>
            )}
            {guard?.stop_status && (
              <p className="status-helper">
                Fixed exchange stop: {guard.issue || guard.pending ? "Unconfirmed" : guard.stop_status}
                {guard.stop_trigger != null && ` @ ${formatPrice(guard.stop_trigger)} (mark)`}
              </p>
            )}
            {data.daily_market && <MarketIntelligence market={data.daily_market} />}
            {hasOpenPosition && <details
              className="position-accordion position-accordion-featured"
              open={positionExpanded}
              onToggle={(event) => setPositionExpanded(event.currentTarget.open)}
            >
              <summary className="position-accordion-summary">
                <span className="position-summary-title">Current Trade</span>
                {tradeSummaryDirectionSide ? (
                  <span className={`position-summary-side ${positionSideBadgeClass(tradeSummaryDirectionSide)}`}>
                    {formatPositionSide(tradeSummaryDirectionSide)}
                  </span>
                ) : null}
                <span className="position-summary-phrase-wrap">
                  {positionSummaryText && <span className="position-summary-phrase">{positionSummaryText}</span>}
                </span>
                {showPositionUpnlBadge ? (
                  <span className={`position-summary-pnl ${positionUpnlBadgeClass}`}>{positionUpnlBadgeText}</span>
                ) : null}
              </summary>
              <div className="position-accordion-body">
                <p className="trade-opened-meta">
                  <span className="trade-opened-meta-label">Opened:</span>
                  <span className="trade-opened-meta-value">{openTime}</span>
                  {desk && <span>· {formatTradeDuration(openTradeInfo?.entry_time,new Date().toISOString())}</span>}
                  <a className="workspace-only" href="/chart">View on Market Map →</a>
                </p>

                {openTradeInfo?.entry_market && <p className="trade-opened-meta">
                  Entry: {openTradeInfo.trigger === "manual_suggestion" ? "Manual" : "Automatic"} · {openTradeInfo.entry_market.label} · {openTradeInfo.entry_market.allocation_pct}%
                  {" · "}{directions(openTradeInfo.entry_market.directions)}
                </p>}
                <div className="trade-pulse-grid">
                  <div className="kv-item metric-card">
                    <span className="kv-label">Entry Price</span>
                    <span className="metric-value">{formatPrice(entryPrice)}</span>
                  </div>
                  {!desk && <div className="kv-item metric-card">
                    <span className="kv-label">Floating PnL</span>
                    <span className={unrealizedPnlClass(unrealizedPnl)}>{formatUnrealizedPnlUsd(unrealizedPnl)}</span>
                  </div>}
                </div>

                <div className="trade-detail-grid">
                  <div className="kv-item metric-card">
                    <span className="kv-label">Position Size</span>
                    <span className="metric-value">{formatAssetAmount(positionSize, data?.symbol)}</span>
                  </div>
                  <div className="kv-item metric-card">
                    <span className="kv-label">Margin Used</span>
                    <span className="metric-value vault-value">{renderUsdMetricValue(marginUsed)}</span>
                  </div>
                </div>

                {tradeProgress ? (
                  <div className="kv-item trade-progress-card">
                    <div className="trade-progress-header">
                      <span className="kv-label">Trade Progress</span>
                      <span className={`trade-progress-now trade-progress-now-${tradeProgress.currentTone}`}>
                        Now {formatPrice(lastPrice)}
                      </span>
                    </div>
                    <div className="trade-progress-track-shell">
                      <div
                        className="trade-progress-track"
                        aria-label={
                          tradeProgress.mode === "trail"
                            ? "Trade progress from entry to the trail peak with the live price in motion"
                            : "Trade progress from safety net to treasure mark"
                        }
                        style={{
                          background: buildTradeProgressTrackBackground(
                            tradeProgress.entryPercent,
                            tradeProgress.slPercent
                          )
                        }}
                      >
                        {Math.abs(tradeProgress.slPercent - tradeProgress.entryPercent) > 0.6 ? (
                          <span
                            className={`trade-progress-level-marker ${
                              tradeProgress.mode === "trail"
                                ? "trade-progress-level-marker-trail"
                                : "trade-progress-level-marker-sl"
                            }`}
                            style={{ left: `${tradeProgress.slPercent}%` }}
                            aria-hidden="true"
                          >
                            <span className="trade-progress-level-dot" />
                          </span>
                        ) : null}
                        {Math.abs(tradeProgress.tpPercent - tradeProgress.entryPercent) > 0.6 ? (
                          <span
                            className="trade-progress-level-marker trade-progress-level-marker-tp"
                            style={{ left: `${tradeProgress.tpPercent}%` }}
                            aria-hidden="true"
                          >
                            <span className="trade-progress-level-dot" />
                          </span>
                        ) : null}
                        <span
                          className="trade-progress-entry-marker"
                          style={{ left: `${tradeProgress.entryPercent}%` }}
                          aria-hidden="true"
                        >
                          <span className="trade-progress-entry-dot" />
                        </span>
                        {tradeProgress.currentPercent !== null && tradeProgress.currentLabelPercent !== null ? (
                          <>
                            <span
                              className={`trade-progress-current-label trade-progress-current-label-${tradeProgress.currentTone}`}
                              style={{ left: `${tradeProgress.currentLabelPercent}%` }}
                            >
                              Now
                            </span>
                            <span
                              className={`trade-progress-current-marker trade-progress-current-marker-${tradeProgress.currentTone}`}
                              style={{ left: `${tradeProgress.currentPercent}%` }}
                              aria-hidden="true"
                            >
                              <span className="trade-progress-current-dot" />
                            </span>
                          </>
                        ) : null}
                      </div>
                    </div>
                    <div className="trade-progress-legend">
                      {tradeProgress.markers.map((marker, index) => (
                        <div
                          key={marker.key}
                          className={`trade-progress-legend-item trade-progress-legend-item-${marker.key} trade-progress-legend-item-${
                            index === 0 ? "start" : index === tradeProgress.markers.length - 1 ? "end" : "center"
                          }`}
                        >
                          <span className="trade-progress-legend-name">
                            {desk && marker.key==="sl" ? "Safety Net" : desk && marker.key==="tp" ? "Treasure Mark" : marker.label}
                          </span>
                          <span className="trade-progress-legend-value">{formatPrice(marker.value)}</span>
                          {desk && !!lastPrice && ["sl","tp","trail"].includes(marker.key) &&
                            <small>{Math.abs((marker.value/lastPrice-1)*100).toFixed(2)}% away</small>}
                        </div>
                      ))}
                    </div>
                  </div>
                ) : null}

                {desk && <div className="desk-risk">
                  {!tradeProgress && <span>Safety Net <b>{formatPrice(effectiveSafetyNetPrice)}</b></span>}
                  {(!tradeProgress || tradeProgress.mode==="trail") && <span>Treasure Mark <b>{formatPrice(tp)}</b></span>}
                  {isFiniteNumber(breakEvenPrice) && alreadyAtBreakEvenOrBetter && <span>Break-even or better</span>}
                  {liquidationPrice !== null && <span className="trade-danger-line">Liquidation: {formatPrice(liquidationPrice)}</span>}
                </div>}
                {desk && tradeActions}
                <div id="trade-levels" className="trade-manage-grid" hidden={!!desk && !manage}>
                  <div className="kv-item trade-manage-card trade-manage-card-with-quick-btn">
                    <div className="trade-manage-card-head">
                      <span className="kv-label">Safety Net</span>
                      {tailGuardArmed ? (
                        <span
                          className="trade-manage-guard-badge"
                          title="Tail Guard is armed and the Safety Net now follows the live trail."
                          aria-label="Tail Guard is armed"
                        >
                          <span className="trade-manage-guard-icon" aria-hidden="true">
                            🛡️
                          </span>
                        </span>
                      ) : null}
                      {showBreakEvenSafetyNetAction ? (
                        <button
                          type="button"
                          className="dialog-user-btn trade-manage-quick-btn"
                          onClick={() => void runBreakEvenSafetyNet()}
                          disabled={busyAction !== null}
                          title="Bring the Net to Even"
                          aria-label="Bring the Net to Even"
                        >
                          <span className="trade-manage-quick-icon" aria-hidden="true">
                            ⚖️
                          </span>
                        </button>
                      ) : null}
                    </div>
                    <span className="metric-value">{formatPrice(effectiveSafetyNetPrice)}</span>
                    {!tailGuardArmed ? (
                      <div className="trade-edit-row">
                        <label className="field-stack dialog-user-field trade-edit-field">
                          Set Safety Net
                          <input
                            type="number"
                            step="any"
                            min="0"
                            value={slValue}
                            onChange={(event) => setSlValue(event.target.value)}
                            disabled={busyAction !== null || !hasOpenPosition}
                          />
                        </label>
                        <button
                          type="button"
                          className="dialog-user-btn"
                          onClick={() => void runUpdate("update-sl", slValue)}
                          disabled={busyAction !== null || !hasOpenPosition}
                        >
                          Apply Net
                        </button>
                      </div>
                    ) : null}
                    {slDraftPreview ? (
                      <p className={`trade-edit-preview trade-edit-preview-tight floating-pnl-value value-${slDraftPreview.tone}`}>
                        If hit: {formatUnrealizedPnlUsd(slDraftPreview.pnlUsd)}
                      </p>
                    ) : null}
                  </div>

                  <div className="kv-item trade-manage-card">
                    <div className="trade-manage-card-head">
                      <span className="kv-label">Treasure Mark</span>
                    </div>
                    {tailGuardArmed ? (
                      <>
                        <span className="metric-value trade-manage-readonly-value">
                          {isFiniteNumber(extremeRsiPriceEstimate) ? (
                            <>
                              <span>{formatPrice(extremeRsiPriceEstimate)}</span>{" "}
                              <span className="trade-manage-readonly-qualifier">(Estimated)</span>
                            </>
                          ) : (
                            <>
                              <span>N/A</span>{" "}
                              <span className="trade-manage-readonly-qualifier">(Estimated)</span>
                            </>
                          )}
                        </span>
                        <p className="trade-manage-readonly-note">
                          Depends on RSI:{" "}
                          {isFiniteNumber(extremeRsiCurrentValue)
                            ? formatNumberValue(extremeRsiCurrentValue, { minimumFractionDigits: 0, maximumFractionDigits: 2 })
                            : "N/A"}
                          {" / "}
                          {isFiniteNumber(extremeRsiThreshold)
                            ? formatNumberValue(extremeRsiThreshold, { minimumFractionDigits: 0, maximumFractionDigits: 2 })
                            : "N/A"}
                          {extremeRsiInterval ? ` (${extremeRsiInterval})` : ""}
                        </p>
                        {extremeRsiPreview ? (
                          <p className={`trade-edit-preview floating-pnl-value value-${extremeRsiPreview.tone}`}>
                            If hit: {formatUnrealizedPnlUsd(extremeRsiPreview.pnlUsd)}
                          </p>
                        ) : null}
                      </>
                    ) : (
                      <>
                        <span className="metric-value">{formatPrice(tp)}</span>
                        <div className="trade-edit-row">
                          <label className="field-stack dialog-user-field trade-edit-field">
                            Set Treasure Mark
                            <input
                              type="number"
                              step="any"
                              min="0"
                              value={tpValue}
                              onChange={(event) => setTpValue(event.target.value)}
                              disabled={busyAction !== null || !hasOpenPosition}
                            />
                          </label>
                          <button
                            type="button"
                            className="dialog-user-btn"
                            onClick={() => void runUpdate("update-tp", tpValue)}
                            disabled={busyAction !== null || !hasOpenPosition}
                          >
                            Mark Treasure
                          </button>
                        </div>
                        {tpDraftPreview ? (
                          <p className={`trade-edit-preview floating-pnl-value value-${tpDraftPreview.tone}`}>
                            If hit: {formatUnrealizedPnlUsd(tpDraftPreview.pnlUsd)}
                          </p>
                        ) : null}
                      </>
                    )}
                  </div>
                </div>

                {!desk && liquidationPrice !== null ? (
                  <p className="trade-danger-line">Danger line: {formatPrice(liquidationPrice)}</p>
                ) : null}
                {!desk && tradeActions}
              </div>
            </details>}
            <div className={hasOpenPosition ? undefined : "office-idle-actions"}>
              {!hasOpenPosition && !guardNotice ? (
                <div className="trade-suggest-toolbar">
                  <button
                    type="button"
                    className="dialog-user-btn trade-suggest-toggle"
                    onClick={() => setShowTradeSuggestions((prev) => !prev)}
                    disabled={busyAction !== null}
                    aria-expanded={showTradeSuggestions}
                  >
                    Suggest a Trade
                  </button>
                  {showTradeSuggestions ? (
                    <div className="trade-suggest-actions" role="group" aria-label="Trade side">
                      <button
                        type="button"
                        className="dialog-user-btn button-success"
                        onClick={() => void runSuggestedTrade("buy")}
                        disabled={busyAction !== null}
                      >
                        Buy
                      </button>
                      <button
                        type="button"
                        className="dialog-user-btn button-danger"
                        onClick={() => void runSuggestedTrade("sell")}
                        disabled={busyAction !== null}
                      >
                        Sell
                      </button>
                    </div>
                  ) : null}
                </div>
              ) : null}
              <div className="toolbar office-runtime-toolbar">
                {!tradingEnabled ? (
                  <button
                    type="button"
                    className="dialog-user-btn"
                    onClick={() =>
                      void runControlAction("start", {
                        decision: {
                          title: "Open for Business", action: "Resume Trades",
                          message: `I'll resume Futures trading on ${data.symbol ?? "the configured pair"}.`
                        }
                      })
                    }
                    disabled={busyAction !== null || !!guard?.issue || !!guard?.pending}
                  >
                    Open for Business
                  </button>
                ) : (
                  <button
                    type="button"
                    className="dialog-user-btn"
                    onClick={() => void runCloseFloorFlow()}
                    disabled={busyAction !== null}
                  >
                    Close the Floor
                  </button>
                )}
              </div>
            </div>
          </div>
          <div className="section-block">
            <div className="status-performance-strip" aria-live="polite">
              <div className="status-performance-head">
                <span className="status-performance-title">Performance</span>
                <div className="status-performance-window-toggle" role="tablist" aria-label="Performance window">
                  {PERFORMANCE_WINDOWS.map((windowOption) => (
                    <button
                      key={windowOption.key}
                      type="button"
                      className={`status-performance-window-btn${performanceWindow === windowOption.key ? " active" : ""}`}
                      onClick={() => {
                        setTradeHistoryPage(0);
                        setPerformanceWindow(windowOption.key);
                      }}
                      aria-pressed={performanceWindow === windowOption.key}
                    >
                      {windowOption.label}
                    </button>
                  ))}
                </div>
              </div>
              {performanceSummaryError ? (
                <p className="status-performance-note status-performance-note-error">{performanceSummaryError}</p>
              ) : performanceSummaryLoading && !performanceSummary ? (
                <p className="status-performance-note">Reading the ledger for {selectedPerformanceWindow.proseLabel}...</p>
              ) : performanceClosedTrades <= 0 ? (
                <p className="status-performance-note">
                  No closed trades recorded for {selectedPerformanceWindow.proseLabel}.
                </p>
              ) : (
                <div className="status-performance-metrics">
                  <div className="status-performance-metric">
                    <span className="status-performance-metric-label">Result</span>
                    <span
                      className={`status-performance-metric-value ${
                        typeof performanceNetPnl === "number" && performanceNetPnl > 0
                          ? "value-positive"
                          : typeof performanceNetPnl === "number" && performanceNetPnl < 0
                            ? "value-negative"
                            : "value-neutral"
                      }`}
                    >
                      {formatSignedUsdCompact(performanceNetPnl)}
                    </span>
                  </div>
                  <div className="status-performance-metric">
                    <span className="status-performance-metric-label">Closed Trades</span>
                    <span className="status-performance-metric-value status-performance-metric-value-closed-trades">
                      {formatNumberValue(performanceClosedTrades, {
                        minimumFractionDigits: 0,
                        maximumFractionDigits: 0
                      })}
                    </span>
                  </div>
                  <div className="status-performance-metric">
                    <span className="status-performance-metric-label">Success Rate</span>
                    <span
                      className="status-performance-metric-value status-performance-metric-value-success-rate"
                      style={{ color: successRateColor(performanceWinRate) }}
                    >
                      {formatUnsignedPercent(performanceWinRate)}
                    </span>
                  </div>
                </div>
              )}
            </div>
            {tradeHistoryLoading ? (
              <p className="dialog-scrooge dialog-scrooge-compact">I&apos;m checking my trade history.</p>
            ) : tradeHistoryError ? (
              <p className="dialog-scrooge dialog-scrooge-error">{tradeHistoryError}</p>
            ) : tradeHistory.length === 0 ? (
              <div className="trade-history-empty-sheet">
                I haven&apos;t closed any trades in this period.
              </div>
            ) : (
              <div className="trade-history-stack">
                {tradeHistory.map((trade, index) => {
                  const isPositive = typeof trade.net_pnl === "number" && trade.net_pnl > 0;
                  const isNegative = typeof trade.net_pnl === "number" && trade.net_pnl < 0;
                  const sideClass = positionSideBadgeClass(trade.side);
                  const sideLabel = formatPositionSide(trade.side);
                  const summaryTime = formatDateTimeEu(trade.exit_time ?? trade.entry_time ?? trade.time ?? null);
                  const summaryTimeCompact = formatDateTimeEuCompact(
                    trade.exit_time ?? trade.entry_time ?? trade.time ?? null
                  );
                  const durationLabel = formatTradeDuration(trade.entry_time ?? trade.time ?? null, trade.exit_time);
                  const leverageValue =
                    typeof data?.leverage === "number" && Number.isFinite(data.leverage) && data.leverage > 0
                      ? data.leverage
                      : null;
                  const tradeMarginUsed =
                    typeof trade.margin_used === "number" && Number.isFinite(trade.margin_used)
                      ? trade.margin_used
                      : leverageValue !== null &&
                          typeof trade.entry === "number" &&
                          Number.isFinite(trade.entry) &&
                          typeof trade.size === "number" &&
                          Number.isFinite(trade.size)
                        ? Math.abs(trade.entry * trade.size) / leverageValue
                        : null;
                  const tradeRoiPct =
                    typeof trade.roi_pct === "number" && Number.isFinite(trade.roi_pct)
                      ? trade.roi_pct
                      : tradeMarginUsed !== null &&
                          tradeMarginUsed > 0 &&
                          typeof trade.net_pnl === "number" &&
                          Number.isFinite(trade.net_pnl)
                        ? (trade.net_pnl / tradeMarginUsed) * 100
                        : null;

                  return (
                    <details
                      key={`recent-trade-${index}-${trade.entry_time ?? "na"}-${trade.exit_time ?? "na"}`}
                      className={tradeHistoryToneClass(trade.net_pnl)}
                    >
                      <summary className="trade-history-summary">
                        <span className="trade-history-summary-main">
                          <span className={`trade-history-side ${sideClass}`}>{sideLabel}</span>
                          <span className="trade-history-summary-closed-mobile">{summaryTimeCompact}</span>
                          <span className="trade-history-summary-copy">
                            <span className="trade-history-summary-title">
                              {formatExitReason(trade.exit_reason)} at {formatPrice(trade.exit)}
                            </span>
                            <span className="trade-history-summary-meta">
                              {summaryTime} • Entry {formatPrice(trade.entry)}
                            </span>
                          </span>
                        </span>
                        <span className={tradeHistoryPnlPillClass(trade.net_pnl)}>{formatSignedUsd(trade.net_pnl)}</span>
                      </summary>
                      <div className="trade-history-body">
                        <p className="dialog-scrooge trade-history-trace-note">{buildTradeNarration(trade, tradeRoiPct)}</p>
                        {desk && trade.exit_time && <a href={`/chart?at=${encodeURIComponent(trade.exit_time)}`}>View exit on Market Map →</a>}
                        {trade.entry_market && <p className="trade-opened-meta">
                          Entry: {trade.entry_market.label} · {trade.entry_market.allocation_pct}%
                          {" · "}{directions(trade.entry_market.directions)}
                        </p>}
                        <div className="trade-history-composite-grid">
                          <section className="trade-history-composite-card">
                            <div className="trade-history-composite-line">
                              <span className="trade-history-detail-label">Entry</span>
                              <strong>{formatPrice(trade.entry)}</strong>
                            </div>
                            <div className="trade-history-composite-line">
                              <span className="trade-history-detail-label">Exit</span>
                              <strong>{formatPrice(trade.exit)}</strong>
                            </div>
                          </section>
                          <section className="trade-history-composite-card">
                            <div className="trade-history-composite-line">
                              <span className="trade-history-detail-label">Opened</span>
                              <strong>{formatDateTimeEu(trade.entry_time ?? trade.time ?? null)}</strong>
                            </div>
                            <div className="trade-history-composite-line">
                              <span className="trade-history-detail-label">Closed</span>
                              <strong>{summaryTime}</strong>
                            </div>
                            <div className="trade-history-composite-line">
                              <span className="trade-history-detail-label">Duration</span>
                              <strong>{durationLabel}</strong>
                            </div>
                          </section>
                        </div>
                        <div className="trade-history-composite-grid trade-history-composite-grid-secondary">
                          <section className="trade-history-composite-card">
                            <div className="trade-history-composite-stack">
                              <div className="trade-history-composite-line">
                                <span className="trade-history-detail-label">Size</span>
                                <strong>{formatAssetAmount(trade.size, data?.symbol)}</strong>
                              </div>
                              <div className="trade-history-composite-line">
                                <span className="trade-history-detail-label">Margin Used</span>
                                <strong>{formatUsd(tradeMarginUsed)}</strong>
                              </div>
                              <div className="trade-history-composite-line">
                                <span className="trade-history-detail-label">Fee</span>
                                <strong>{formatUsd(trade.fee)}</strong>
                              </div>
                            </div>
                          </section>
                          <section className="trade-history-composite-card">
                            <div className="trade-history-composite-line">
                              <span className="trade-history-detail-label">Safety Net</span>
                              <strong>{formatPrice(trade.sl)}</strong>
                            </div>
                            <div className="trade-history-composite-line">
                              <span className="trade-history-detail-label">Treasure Mark</span>
                              <strong>{formatPrice(trade.tp)}</strong>
                            </div>
                          </section>
                        </div>
                      </div>
                    </details>
                  );
                })}
                {tradeHistoryPageCount > 1 ? (
                  <div className="toolbar trade-history-toolbar">
                    <button
                      type="button"
                      className="dialog-user-btn trade-history-nav-button trade-history-nav-later"
                      onClick={() => setTradeHistoryPage((currentPage) => Math.max(0, currentPage - 1))}
                      disabled={tradeHistoryPageIndex === 0}
                    >
                      Later
                    </button>
                    {tradeHistoryPageIndex > 0 ? (
                      <button
                        type="button"
                        className="dialog-user-btn trade-history-latest-button"
                        onClick={() => setTradeHistoryPage(0)}
                      >
                        Latest
                      </button>
                    ) : null}
                    <span className="trade-history-page-indicator">
                      Showing {tradeHistoryRangeStart}-{tradeHistoryRangeEnd} of {tradeHistoryTotal} for{" "}
                      {selectedPerformanceWindow.proseLabel}
                    </span>
                    <button
                      type="button"
                      className="dialog-user-btn trade-history-nav-button trade-history-nav-earlier"
                      onClick={() =>
                        setTradeHistoryPage((currentPage) => Math.min(Math.max(0, tradeHistoryPageCount - 1), currentPage + 1))
                      }
                      disabled={tradeHistoryPageIndex >= tradeHistoryPageCount - 1}
                    >
                      Earlier
                    </button>
                  </div>
                ) : null}
              </div>
            )}
          </div>
        </>
      ) : null}

      {data?.warnings.length ? (
        <>
          <h2 id="office-flags">Red Flags</h2>
          <ul className="warning-list">
            {data.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </>
      ) : null}

      {data ? (
        <>
          <Parchment<EditableConfig> scope="office" disabled={busyAction !== null}>
            {config => (
              <>
                {buildContractParagraphs(config).map((paragraph, paragraphIndex) => (
                  <p key={`contract-paragraph-${paragraphIndex}`}>
                    {paragraph.map((segment, segmentIndex) =>
                      segment.kind === "value" ? (
                        <span
                          key={`contract-segment-${paragraphIndex}-${segmentIndex}`}
                          className="contract-value"
                          title={segment.path}
                        >
                          {segment.display}
                        </span>
                      ) : segment.kind === "term" ? (
                        <span key={`contract-segment-${paragraphIndex}-${segmentIndex}`} className="contract-term">
                          {segment.text}
                        </span>
                      ) : (
                        <span key={`contract-segment-${paragraphIndex}-${segmentIndex}`}>{segment.text}</span>
                      )
                    )}
                  </p>
                ))}
              </>
            )}
          </Parchment>
        </>
      ) : null}

      {data ? (
        <p className="technical-footnote">Last whisper from the market: {formatDateTimeEu(data.last_update_timestamp)}</p>
      ) : null}
    </section>
  );
}
