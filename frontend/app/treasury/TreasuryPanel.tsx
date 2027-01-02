"use client";

import { Pagination } from "../../components/ui/Pagination";
import { FormEvent, memo, useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { formatDecimal } from "../../lib/decimal-format";
import { financialText } from "../../lib/financial-display";
import Link from "next/link";
import { PanelMessage, useDesk, usePriceIssue } from "../../components/Desk";
import { SpotPlot, plotAxis, useMapFullscreen } from "../chart/SpotPlot";

import { Parchment } from "../../components/Parchment";
import { PanelFeedback, PanelTools } from "../../components/PanelTools";
import { DetailHeader, IconButton } from "../../components/ui";
import { usePanelActive, useViews, type AssetOrder } from "../../components/WorkspaceShell";
import { useConfirmation, type Decision } from "../../components/Confirmation";
import { fetchApi } from "../../lib/api";
import { vaultReserve } from "../../lib/vault-reserve";
import { spotAllocation } from "../../lib/spot_allocation";
import { dailySeries, dailyWindow, nearestPosition } from "../../lib/spot_timeline";
import { confirmedFill, spotEntriesMatch, transferMatches, type TreasuryReceipt } from "../../lib/spot-receipts";
import { formatDateTimeEu } from "../../lib/datetime";
import { AssetMovement } from "./AssetMovement";
import { AssetIntelligence, trend, type DailyMarket, type StrategyReading } from "./AssetIntelligence";

type SpotFeeFuel = {
  started_at_ms: number | null;
  quantity_bnb: number;
  book_value_quote: number;
  manual_fees_quote: number;
  strategy_fees_quote: number;
  untracked_fees_bnb: number;
};

function trackedFeeCost(fuel?: SpotFeeFuel): number {
  return (fuel?.manual_fees_quote ?? 0) + (fuel?.strategy_fees_quote ?? 0);
}

type PortfolioSummary = {
  strategy_vs_hodl?:number|null;
  daily_market?:DailyMarket;
  recovery_pct?:number|null;
  phases?:Record<string,{count:number;committed:number}>;
  total_value: number;
  total_value_day_change: number | null;
  total_value_day_change_pct: number | null;
  invested_capital: number;
  total_gain: number;
  total_gain_pct: number | null;
  assets_at_market: number;
  bargains_total_gain: number;
  holdings_pnl: number | null;
  hodl_component_gain: number;
  open_bargain_pnl: number;
  reserve_deployment_pnl: number;
  closed_bargain_asset_mark: number;
  realized_bargain_cash_gain: number;
  realized_manual_gain: number;
  unrealized_pnl: number;
  unrealized_pnl_pct: number | null;
  vault_reserve: number;
  spot_fee_fuel?: SpotFeeFuel;
  vault_reserve_pct: number | null;
  dry_powder: number;
  dry_powder_pct: number | null;
  vault_reserve_available: number;
  vault_reserve_committed: number;
  vault_reserve_commitments_by_asset?: Array<{ asset_symbol: string; reserved_quote: number }>;
  vault_reserve_commitment_shortfall?: number;
  vault_reserve_retained: number;
  vault_reserve_retained_accrued: number;
  vault_reserve_spendable: number;
  free_cash_retention_pct: number;
  largest_position: PortfolioHolding | null;
  holding_count: number;
  open_swing_count: number;
  closed_swing_count: number;
  total_swing_count: number;
  open_swing_count_day_change: number;
  closed_swing_count_day_change: number;
  total_swing_count_day_change: number;
  open_swing_asset_count: number;
  prices_updated_at: string | null;
  binance_spot_usdt_free: number | null;
  binance_spot_usdt_locked: number | null;
};

function FlipCue(): JSX.Element {
  return (
    <svg className="treasury-flip-cue" viewBox="0 0 16 16" aria-hidden="true" fill="none"
      stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
      <path d="M2 5h12l-3-3M14 11H2l3 3" />
    </svg>
  );
}

function SummaryFlipCard({
  hero = false,
  front,
  back,
  frontLabel,
  backLabel,
}: {
  hero?: boolean;
  front: JSX.Element;
  back: JSX.Element;
  frontLabel: string;
  backLabel: string;
}): JSX.Element {
  const [flipped, setFlipped] = useState<boolean>(false);

  return (
    <button
      type="button"
      className={`treasury-summary-card treasury-summary-card-flip${hero ? " treasury-summary-card-hero" : ""}${flipped ? " treasury-summary-card-flipped" : ""}`}
      aria-label={flipped ? frontLabel : backLabel}
      aria-pressed={flipped}
      onClick={() => setFlipped((current) => !current)}
    >
      <span className="treasury-summary-card-flip-inner">
        <span className="treasury-summary-card-flip-face treasury-summary-card-flip-front" aria-hidden={flipped}>
          {front}
        </span>
        <span className="treasury-summary-card-flip-face treasury-summary-card-flip-back" aria-hidden={!flipped}>
          {back}
        </span>
      </span>
    </button>
  );
}

type PortfolioExchange = {
  venue: string;
  account_type: string;
  status: "ok" | "error" | "unavailable";
  captured_at: string | null;
  last_attempt_at: string | null;
  age_seconds: number | null;
  is_stale: boolean;
  is_balance_verified: boolean;
  can_trade: boolean | null;
  error: string | null;
  balances: Array<{
    asset_symbol: string;
    free: number;
    locked: number;
    total: number;
  }>;
  usdt_free: number | null;
  usdt_locked: number | null;
  spot_execution_enabled: boolean;
  treasury_transfer_enabled: boolean;
};

type SpotOrderIntent = {
  intent_id: string;
  client_order_id: string;
  symbol: string;
  asset_symbol: string;
  quote_symbol: string;
  side: "buy" | "sell";
  requested_quantity: number;
  estimated_price: number;
  estimated_quote_value: number;
  available_quote_quantity: number | null;
  available_asset_quantity: number | null;
  protected_floor_quantity: number | null;
  policy_sellable_quantity: number | null;
  projected_holding_quantity: number | null;
  status: string;
  request?: {
    preview_expires_at_ms?: number;
    use_protected_cash?: boolean;
    estimated_protected_cash_required?: number;
    estimated_committed?:number;
    estimated_spendable?:number;
    projected_gap?:number|null;
    projected_target_quantity?: number | null;
  };
  preview_expires_at_ms?: number;
};

type SpotOrderQueueResponse = {
  command_id: string;
  status: string;
  intent: SpotOrderIntent;
  idempotent_replay: boolean;
};

type TreasuryRules = {
  signal_refresh_seconds: number;
  signal: {
    levels_pct: number[];
    base_tranches_pct: number[];
    accumulation_levels_pct?: number[];
    accumulation_tranches_pct: number[];
  };
  progression: {
    close_profit_pct: number;
    campaign_capacity_pct: number;
    full_deploy_threshold_pct: number;
  };
};

type PortfolioHolding = {
  recovery?:{gap:number;trades:number;accumulation:number};
  asset_symbol: string;
  quote_symbol: string;
  quantity: number;
  average_cost: number | null;
  invested_capital: number;
  market_price: number | null;
  market_price_updated_at: string | null;
  market_value: number | null;
  unrealized_pnl: number | null;
  unrealized_pnl_pct: number | null;
  allocation_pct: number | null;
  is_dry_powder: boolean;
  custody: Record<CustodyLocation, { quantity: number; cost_basis: number }>;
  binance_quantity: number;
  cold_storage_quantity: number;
  unassigned_quantity: number;
  target_quantity: number | null;
  minimum_holding_pct: number | null;
  trading_objective: "accumulate_cash" | "accumulate_asset" | null;
  protected_floor_quantity: number;
  protected_holding_quantity: number;
  amount_below_protected_floor: number;
  immediately_sellable_quantity: number;
  strategy_sellable_quantity: number | null;
  sellable_inventory_is_exchange_verified: boolean;
  exchange_binance_free_quantity: number;
  exchange_binance_locked_quantity: number;
  exchange_binance_total_quantity: number;
  binance_custody_variance: number;
  binance_repair_surplus_quantity?: number;
  binance_unexplained_custody_variance?: number;
  target_delta_quantity: number | null;
  target_delta_pct: number | null;
  initial_quantity: number;
  initial_capital: number;
  accumulated_asset_quantity: number;
  closed_bargain_asset_mark: number | null;
  reserve_deployment_pnl: number | null;
  accumulated_cash_gain: number;
  manual_realized_gain: number;
  manual_entry_cost: number | null;
  effective_entry_cost: number | null;
  target_holdings_gain: number | null;
  bargains_total_gain: number | null;
  manual_realized_cost_basis: number;
  performance_capital: number;
  open_bargain_count: number;
  open_bargain_pnl: number;
  settled_quantity: number;
  market_gain: number | null;
  floating_gain: number | null;
  total_gain: number | null;
  total_gain_pct: number | null;
  rolling_24h_change_pct: number | null;
  intelligence?: StrategyReading;
  spot_trading_state: "locked" | "unlocked";
  spot_trading_state_reason:
    | "execution_disabled"
    | "not_policy_managed"
    | "trading_objective_unset"
    | "invalid_policy"
    | "fully_protected"
    | "policy_allows_trading";
};

type PortfolioTransaction = {
  id: number;
  transaction_id: string;
  executed_at: string;
  tx_type: PortfolioTransactionType;
  asset_symbol: string;
  quote_symbol: string;
  quantity: number;
  price: number | null;
  fee_amount: number | null;
  fee_asset: string | null;
  source: string;
  status: string;
  note: string | null;
  custody_location: CustodyLocation;
  source_custody: CustodyLocation | null;
  destination_custody: CustodyLocation | null;
  spot_quote_leg?: boolean;
  inventory_repair_reclassification?: boolean;
  swing_id?: string | null;
  office_transfer_direction?: "to_office" | "from_office" | null;
};

type PortfolioTimelinePoint = {
  holdings?: { asset_symbol: string; market_value: number | null; market_price?:number|null; quantity?:number|null }[];
  snapshot_date: string;
  captured_at_ms: number;
  total_value: number;
  invested_capital: number;
  strategy_vs_hodl?: number | null;
  unrealized_pnl: number;
  vault_reserve: number;
  dry_powder: number;
};

type BargainFlowPeriod = {
  bucket_days: number;
  buckets: Array<{
    start_date: string;
    end_date: string;
    opened_count: number;
    closed_count: number;
    active_count: number;
  }>;
};

type BargainFlow = { recent: BargainFlowPeriod; history: BargainFlowPeriod };

export type PortfolioPayload = {
  spot_entries?: { paused: boolean; revision: number };
  path: string;
  summary: PortfolioSummary;
  exchange: PortfolioExchange;
  holdings: PortfolioHolding[];
  timeline: PortfolioTimelinePoint[];
  bargain_flow?: BargainFlow;
  transactions: PortfolioTransaction[];
  transaction_count: number;
  transaction_limit: number;
  transaction_offset: number;
  warnings: string[];
};

type CreatePortfolioTransactionResponse = {
  transaction: PortfolioTransaction;
  portfolio: Omit<PortfolioPayload, "warnings">;
  warnings: string[];
};

type SpotSwingExecution = {
  execution_id: string;
  side: "buy" | "sell";
  quantity: number;
  price: number;
  quote_quantity: number | null;
  fee_amount: number | null;
  fee_asset: string | null;
  source: "manual" | "strategy";
  reason_text: string | null;
  executed_at: string;
};

type SpotSwingEconomics = {
  status: "open" | "partially_closed" | "accepting_loss" | "closed";
  origin_side: "buy" | "sell";
  closing_side: "buy" | "sell";
  opening_quantity: number;
  opening_quote_quantity: number;
  closing_quantity: number;
  closing_quote_quantity: number;
  remaining_quantity: number;
  weighted_opening_price: number | null;
  weighted_closing_price: number | null;
  realized_pnl_quote: number;
  realized_pnl_pct: number | null;
  realized_cash_gain_quote: number | null;
  realized_net_asset_change: number | null;
  realized_net_asset_change_pct: number | null;
  realized_asset_gain: number | null;
  target_ratchet_quantity: number;
  unrealized_pnl_quote: number | null;
  unrealized_pnl_pct: number | null;
  fees_by_asset: Record<string, number>;
  unpriced_fees_by_asset: Record<string, number>;
};

type SpotSwing = {
  swing_id: string;
  asset_symbol: string;
  quote_symbol: string;
  origin_side: "buy" | "sell";
  trading_objective: "accumulate_cash" | "accumulate_asset" | null;
  status: SpotSwingEconomics["status"];
  planned_quantity: number | null;
  reference_state: Record<string, unknown>;
  strategy_reason: Record<string, unknown>;
  source: "manual" | "strategy";
  close_reason: string | null;
  opened_at_ms: number;
  closed_at_ms: number | null;
  current_market_price: number | null;
  market_price_updated_at: string | null;
  take_profit_price: number | null;
  take_profit_pct: number | null;
  committed?:number;
  buyback?:Buyback;
  opening_message: string | null;
  age_seconds: number;
  economics: SpotSwingEconomics;
  executions: SpotSwingExecution[];
};

type AssetLedgerEntry =
  | {
      entry_type: "transaction";
      entry_id: string;
      occurred_at_ms: number;
      occurred_at: string;
      free_cash_delta?: number;
      transaction: PortfolioTransaction;
    }
  | {
      entry_type: "cash";
      entry_id: string;
      occurred_at_ms: number;
      occurred_at: string;
      cash_event: {
        event_type: "bargain_settlement";
        amount_quote: number;
        asset_symbol: string;
        quote_symbol: string;
        swing_id: string;
        label: string;
      };
    }
  | {
      entry_type: "swing";
      entry_id: string;
      occurred_at_ms: number;
      occurred_at: string;
      swing: SpotSwing;
    };

type AssetLedgerFilter = "all" | "open" | "closed";
type Buyback = {
  phase:"Static"|"Adaptive"|"Armed"; as_of:number; initial:number; adaptive_at:number;
  adjustment:number|null; deduction:number; goal:number|null; directions:(number|null)[];
  armed_at:number; arm_price:number; arm_goal:number; peak:number; peak_at:number;
  next_at:number; next_step:number; rv:number|null; pullback:number;
};
const utc = (ms:number) => new Date(ms).toISOString().slice(0,16).replace("T"," ")+" UTC";
function BuybackDetails({b,closed}:{b:Buyback;closed:boolean}) {
  return <div className="treasury-swing-metrics">
    <span><small>Initial Goal</small><strong>{formatSignedPercent(b.initial)}</strong></span>
    {(!closed || b.phase!=="Static") && <span><small>{b.phase==="Static" ? "Adaptive from" : "Adaptive since"}</small><strong>{utc(b.adaptive_at)}</strong></span>}
    {b.phase==="Adaptive" && <>
      <span><small>Age deduction</small><strong>−{b.deduction} pp</strong></span>
      {b.directions.map((v,i) => <span key={i}><small>{["BTC trend","Efficiency","Direction"][i]}</small>
        <strong>{trend(v)} · {v==null?"Pending":`${-v} pp`}</strong></span>)}
      <span><small>Goal</small><strong>{b.goal==null?"Pending":formatSignedPercent(b.goal)}</strong></span>
      {!closed && <span><small>Next deduction · −{b.next_step} pp</small><strong>{utc(b.next_at)}</strong></span>}
    </>}
    {b.phase==="Armed" && <>
      <span><small>Armed · {utc(b.armed_at)}</small><strong>{formatCurrency(b.arm_price,6)} · {formatSignedPercent(b.arm_goal)}</strong></span>
      <span><small>Peak · {utc(b.peak_at)}</small><strong>{formatCurrency(b.peak,6)}</strong></span>
      <span><small>Pullback / Required</small><strong>{formatPercent(b.pullback)} / {b.rv==null?"Pending":formatPercent(b.rv)}</strong></span>
      <span><small>Armed duration</small><strong>{formatSwingAge((b.as_of-b.armed_at)/1000)}</strong></span>
    </>}
    {b.phase!=="Static" && <span><small>Last observation</small><strong>{utc(b.as_of)}</strong></span>}
  </div>;
}
type BargainLedgerSort = "date" | "pnl" | "goal" | "age" | "distance" | "armed" | "committed";
type BargainLedgerDirection = "asc" | "desc";

type AssetLedgerPayload = {
  asset_symbol: string;
  quote_symbol: string;
  filter: AssetLedgerFilter;
  sort: BargainLedgerSort;
  direction: BargainLedgerDirection;
  entries: AssetLedgerEntry[];
  entry_count: number;
  entry_limit: number;
  entry_offset: number;
};

type BargainLedgerPayload = {
  filter: AssetLedgerFilter;
  sort: BargainLedgerSort;
  direction: BargainLedgerDirection;
  entries: Array<Extract<AssetLedgerEntry, { entry_type: "swing" }>>;
  entry_count: number;
  entry_limit: number;
  entry_offset: number;
  open_count: number;
  closed_count: number;
  total_count: number;
};

type UpdatePortfolioPolicyResponse = {
  policy: {
    asset_symbol: string;
    quote_symbol: string;
    target_quantity: number;
    minimum_holding_pct: number;
    trading_objective: "accumulate_cash" | "accumulate_asset" | null;
  };
  portfolio: Omit<PortfolioPayload, "warnings">;
  warnings: string[];
};

type UpdateCashPolicyResponse = {
  policy: {
    account_key: string;
    free_cash_retention_pct: number;
    retained_quote_balance: number;
  };
  portfolio: Omit<PortfolioPayload, "warnings">;
  warnings: string[];
};

type TreasuryTransferQueueResponse = {
  command_id: string;
  status: string;
  action: string;
};

type PortfolioTransactionType = "buy" | "sell" | "deposit" | "withdraw" | "adjustment" | "custody_transfer";
type CustodyLocation = "unassigned" | "binance" | "cold_storage";
type CustodyAction = "move" | "bring_in" | "release";
type TreasureIntakeMode = "bring_in" | "buy_binance";
type ReserveAction = "office" | "spendable" | "policy" | "custody" | "fuel";
type RetainedCashDirection = "to_retained" | "to_spendable";

type TreasureIntakeFormState = {
  asset_symbol: string;
  quantity: string;
  price: string;
  quote_symbol: string;
  fee_amount: string;
  fee_asset: string;
  executed_at: string;
  note: string;
  custody_location: CustodyLocation;
};

const EMPTY_INTAKE_FORM: TreasureIntakeFormState = {
  asset_symbol: "",
  quantity: "",
  price: "",
  quote_symbol: "USDT",
  fee_amount: "",
  fee_asset: "USDT",
  executed_at: "",
  note: "",
  custody_location: "unassigned",
};

const CUSTODY_LABELS: Record<CustodyLocation, string> = {
  unassigned: "Unassigned",
  binance: "Binance",
  cold_storage: "Cold Storage",
};

const CUSTODY_LOCATIONS = Object.keys(CUSTODY_LABELS) as CustodyLocation[];
const STABLE_ASSETS = new Set(["USDT", "USDC", "FDUSD", "BUSD", "TUSD", "DAI"]);
const TREASURY_REFRESH_MS = 60_000;
const INITIAL_TREASURY_RETRY_DELAYS_MS = [1_000, 3_000, 7_000] as const;
const BACKGROUND_TREASURY_RETRY_DELAYS_MS = [750, 2_500] as const;

function waitForRetry(delayMs: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, delayMs));
}

function isRetryablePortfolioLoad(error: unknown): boolean {
  if (!(error instanceof Error)) {
    return true;
  }
  const statusMatch = /^API\s+(\d{3}):/.exec(error.message);
  if (!statusMatch) {
    return true;
  }
  const status = Number(statusMatch[1]);
  return status === 408 || status === 429 || status >= 500;
}

function portfolioLoadErrorMessage(error: unknown): string {
  if (error instanceof Error && /^API\s+\d{3}:/.test(error.message)) {
    return error.message;
  }
  return "I can't reach the Treasury. I'll try again.";
}

function asNumber(value: string): number | null {
  const trimmed = value.trim();
  if (!trimmed) {
    return null;
  }
  const numeric = Number(trimmed);
  return Number.isFinite(numeric) ? numeric : null;
}

function formatNumber(value: number | null | undefined, maximumFractionDigits = 2): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "Awaiting Price";
  }
  return formatDecimal(value, 0, maximumFractionDigits);
}

function formatStackQuantity(value: number, assetSymbol: string): string {
  if (assetSymbol !== "USDT") {
    return formatNumber(value, Math.abs(value) < 1 ? 8 : 2);
  }
  if (!Number.isFinite(value)) {
    return "Awaiting Price";
  }
  return formatDecimal(value, 2, 2);
}

function formatCurrency(value: number | null | undefined, maximumFractionDigits = 2): string {
  return financialText(value, "USD", false, maximumFractionDigits, true);
}

function formatSignedCurrency(value: number | null | undefined, maximumFractionDigits = 2): string {
  return financialText(value, "USD", true, maximumFractionDigits, true);
}

function BargainGainComponents({
  asset, cash, accumulation, open, detailed = false,
}: {
  asset: number | null;
  cash: number | null;
  accumulation: number | null;
  open: number | null;
  detailed?: boolean;
}): JSX.Element {
  const parts = [
    { icon: "🪙", label: "Closed Bargains asset", title: "Closed Asset", compact: "Asset", value: asset },
    { icon: "💰", label: "Accumulation", title: "Accumulation", compact: "Accum.", value: accumulation },
    { icon: "💵", label: "Closed Bargains cash", title: "Closed Cash", compact: "Cash", value: cash },
    { icon: "⏳", label: "Open Bargains", title: "Open", compact: "Open", value: open },
  ];
  if (detailed) {
    return (
      <dl className="treasury-asset-bargain-parts">
        {parts.map(({ icon, label, title, compact, value }) => (
          <div key={label}>
            <dt>
              <span aria-hidden="true">{icon}</span>
              <span className="treasury-asset-bargain-label">{title}</span>
              <abbr className="treasury-asset-bargain-compact-label" title={label}>{compact}</abbr>
            </dt>
            <dd><AssetGainValue value={value} /></dd>
          </div>
        ))}
      </dl>
    );
  }
  return (
    <span className="treasury-summary-bargains-components">
      {parts.map(({ icon, label, value }) => (
        <span key={label}>
          <small className="treasury-summary-bargain-icon" role="img" aria-label={label}>{icon}</small>
          <strong className={signedToneClass(value, "")}>{formatSignedCurrency(value)}</strong>
        </span>
      ))}
    </span>
  );
}

function AssetGainValue({ value }: { value: number | null }): JSX.Element {
  const display = typeof value === "number" && Number.isFinite(value)
    ? Math.abs(value) < 0.005 ? 0 : value
    : null;
  return (
    <strong className={signedToneClass(display, "")} aria-label={display === null ? "Awaiting price" : undefined}>
      {display === null ? "—" : formatSignedCurrency(display)}
    </strong>
  );
}

function AssetGainComposition({ holding }: { holding: PortfolioHolding }): JSX.Element {
  return (
    <details open className="asset-intel treasury-gain-composition">
      <summary><strong>Gain Composition</strong>
        <span className="intel-verdict">Holdings · Manual · Bargains</span>
        <span className="treasury-asset-panel-chevron" aria-hidden="true" />
      </summary>
      <div className="treasury-asset-gain-breakdown">
        <div className="treasury-asset-gain-card">
          <h4>Holdings</h4>
          <AssetGainValue value={holding.target_holdings_gain} />
          {typeof holding.manual_entry_cost === "number" && (
            <small>Manual Entry {formatCurrency(holding.manual_entry_cost, 6)}</small>
          )}
        </div>
        <div className="treasury-asset-gain-card">
          <h4>Manual</h4>
          <AssetGainValue value={holding.manual_realized_gain} />
          <small>Realized sales</small>
        </div>
        <div className="treasury-asset-gain-card treasury-asset-gain-card-bargains">
          <div className="treasury-asset-gain-card-heading">
            <h4>Bargains</h4>
            <AssetGainValue value={holding.bargains_total_gain} />
          </div>
          <BargainGainComponents
            asset={holding.closed_bargain_asset_mark}
            cash={holding.accumulated_cash_gain}
            accumulation={holding.reserve_deployment_pnl}
            open={holding.open_bargain_pnl}
            detailed
          />
        </div>
      </div>
    </details>
  );
}

function formatSignedAssetQuantity(
  value: number | null | undefined,
  assetSymbol: string
): string {
  return financialText(value, {asset: assetSymbol}, true);
}

function formatPercent(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "Pending";
  }
  return `${formatNumber(value, 2)}%`;
}

function formatSignedPercent(value: number | null | undefined): string {
  return financialText(value, "%", true, 2, true);
}

function formatSignedCount(value: number | null | undefined): string {
  return financialText(value, "count", true);
}

function signedToneClass(value: number | null | undefined, baseClass: string): string {
  if (typeof value !== "number" || !Number.isFinite(value) || value === 0) {
    return `${baseClass} value-neutral`;
  }
  return `${baseClass} ${value > 0 ? "value-positive" : "value-negative"}`;
}

function transactionLabel(type: PortfolioTransactionType): string {
  if (type === "custody_transfer") {
    return "Custody Move";
  }
  if (type === "buy") {
    return "Buy";
  }
  if (type === "sell") {
    return "Sell";
  }
  if (type === "deposit") {
    return "Brought In";
  }
  if (type === "withdraw") {
    return "Released";
  }
  return "Adjustment";
}

function transactionToneClass(type: PortfolioTransactionType): string {
  if (type === "buy" || type === "deposit") {
    return "treasury-ledger-type treasury-ledger-type-positive";
  }
  if (type === "sell" || type === "withdraw") {
    return "treasury-ledger-type treasury-ledger-type-negative";
  }
  return "treasury-ledger-type";
}

function swingStatusLabel(status: SpotSwingEconomics["status"]): string {
  return status.replaceAll("_", " ").toUpperCase();
}

function swingReference(swingId: string): string {
  const compact = swingId.replaceAll("-", "");
  return `#${compact.slice(-6).toUpperCase()}`;
}

function swingIdentity(swingId: string): string {
  return `Bargain ${swingReference(swingId)}`;
}

function formatSwingAge(seconds: number): string {
  const normalized = Math.max(0, Math.floor(seconds));
  const days = Math.floor(normalized / 86400);
  if (days > 0) return `${days}d ${Math.floor((normalized % 86400) / 3600)}h`;
  const hours = Math.floor(normalized / 3600);
  if (hours > 0) return `${hours}h ${Math.floor((normalized % 3600) / 60)}m`;
  return `${Math.floor(normalized / 60)}m`;
}

function swingObjectiveLabel(objective: SpotSwing["trading_objective"]): string {
  if (objective === "accumulate_cash") return "Accumulate Cash";
  if (objective === "accumulate_asset") return "Accumulate Asset";
  return "Not Set";
}

function custodyQuantity(holding: PortfolioHolding, location: CustodyLocation): number {
  return holding.custody?.[location]?.quantity ?? 0;
}

function primaryCustody(holding: PortfolioHolding): CustodyLocation {
  return CUSTODY_LOCATIONS.reduce((largest, location) =>
    custodyQuantity(holding, location) > custodyQuantity(holding, largest) ? location : largest
  , "unassigned" as CustodyLocation);
}

function isUsdtReserve(holding: PortfolioHolding): boolean {
  return holding.is_dry_powder && holding.asset_symbol === "USDT";
}

function holdingToneClass(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value) || value === 0) {
    return "treasury-holding-card treasury-holding-card-neutral";
  }
  return `treasury-holding-card ${value > 0 ? "treasury-holding-card-positive" : "treasury-holding-card-negative"}`;
}

function mergePortfolioPayload(payload: Omit<PortfolioPayload, "warnings">, warnings: string[]): PortfolioPayload {
  return {
    ...payload,
    warnings,
  };
}

function isTimelineValue(value: number | null | undefined): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

const dayLabel = new Intl.DateTimeFormat("en-GB", { day:"numeric", month:"short", year:"numeric", timeZone:"UTC" });
const dateLabel = (date:string) => dayLabel.format(new Date(date));

function useChartCursor(positions: number[]) {
  const [selected, select] = useState<number | null>(null);
  const last = positions.length - 1;
  const index = Math.min(selected ?? last, last);
  function inspect(event: React.PointerEvent<HTMLDivElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    select(nearestPosition(positions, (event.clientX - rect.left) / rect.width));
  }
  return {
    index, reset: () => select(null),
    props: {
      role:"slider", tabIndex:0, "aria-valuemin":0, "aria-valuemax":last, "aria-valuenow":index,
      onPointerDown:inspect,
      onPointerMove:(e: React.PointerEvent<HTMLDivElement>) => {
        if (e.pointerType === "mouse" || e.buttons) inspect(e);
      },
      onPointerLeave:(e: React.PointerEvent<HTMLDivElement>) => { if (e.pointerType === "mouse") select(null); },
      onPointerCancel:() => select(null), onBlur:() => select(null),
      onKeyDown:(e: React.KeyboardEvent<HTMLDivElement>) => {
        switch (e.key) {
          case "ArrowLeft": case "ArrowDown": select(Math.max(0,index-1)); break;
          case "ArrowRight": case "ArrowUp": select(Math.min(last,index+1)); break;
          case "Home": select(0); break;
          case "End": case "Escape": select(null); break;
          default: return;
        }
        e.preventDefault();
      }
    }
  };
}

function VaultTrend({ timeline }: {timeline:PortfolioTimelinePoint[]}) {
  const [hodl,setHodl] = useState(false);
  const [days,setDays] = useState(0);
  const id = useId();
  const points = useMemo(() => dailyWindow(timeline,days).map(p => ({
    snapshot_date:p.snapshot_date, value:hodl ? p.strategy_vs_hodl : p.total_value
  })), [timeline,days,hodl]);
  const series = useMemo(() => dailySeries(points,hodl), [points,hodl]);
  const cursor = useChartCursor(series?.positions ?? []);
  const point = points[cursor.index];
  const money = hodl ? formatSignedCurrency : formatCurrency;
  const amount = isTimelineValue(point?.value) ? money(point.value) : "—";
  const label = hodl ? "Vault vs HODL" : "Vault value";
  return <section className="trend" aria-label={label}>
    <header>
      <div role="group" aria-label="Portfolio metric">
        {["Value","vs HODL"].map((name,i)=><button key={name} type="button" aria-pressed={hodl===!!i}
          onClick={()=>{setHodl(!!i);cursor.reset();}}>{name}</button>)}
      </div>
      <div role="group" aria-label="Value period">
        {[7,30,0].map(d=><button type="button" key={d} aria-pressed={days===d}
          onClick={()=>{setDays(d);cursor.reset();}}>{d?`${d}D`:"All"}</button>)}
      </div>
    </header>
    {series && point ? <>
      <div className="trend-reading">
        <strong className={hodl ? signedToneClass(point.value,"") : ""}>{amount}</strong>
        <time>{dateLabel(point.snapshot_date)}</time>
      </div>
      <div className="trend-plot" {...cursor.props} aria-label={label}
        aria-valuetext={`${dateLabel(point.snapshot_date)}: ${amount}`}>
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
              <stop stopColor="currentColor" stopOpacity=".26"/>
              <stop offset="1" stopColor="currentColor" stopOpacity=".02"/>
            </linearGradient>
          </defs>
          {hodl && <line x1="0" x2="100" y1={series.base} y2={series.base} stroke="#aab8ca" strokeDasharray="4 4"/>}
          {series.segments.map(segment=>{
            const first=segment[0], last=segment[segment.length-1];
            const path=segment.map(({x,y})=>`${x},${y}`).join(" ");
            return segment.length===1
              ? <line key={first.x} x1={first.x} x2={first.x} y1={first.y} y2={first.y+.1} stroke="currentColor" strokeWidth="5" strokeLinecap="round"/>
              : <g key={first.x}>
                <polygon points={`${first.x},${series.base} ${path} ${last.x},${series.base}`} fill={`url(#${id})`}/>
                <polyline points={path} fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round"/>
              </g>;
          })}
        </svg>
        <i style={{left:`${series.positions[cursor.index]*100}%`}}>
          {isTimelineValue(point.value) && <b style={{top:`${series.y(point.value)}%`}}/>}
        </i>
      </div>
      <footer><span>Low {money(series.low)}</span><span>High {money(series.high)}</span></footer>
      <div className="trend-dates"><span>{dateLabel(points[0].snapshot_date)}</span>
        {points.length>1 && <span>{dateLabel(points[points.length-1].snapshot_date)}</span>}</div>
    </> : <p>No {hodl?"HODL comparisons":"daily snapshots"} in this period.</p>}
  </section>;
}

function BargainTrend({flow}:{flow?:BargainFlow}) {
  const [history,setHistory] = useState(false);
  const period = history ? flow?.history : flow?.recent;
  const buckets = period?.buckets ?? [];
  const slot = 100 / Math.max(1,buckets.length);
  const positions = buckets.map((_,i)=>(i+.5)/buckets.length);
  const cursor = useChartCursor(positions);
  const bucket = buckets[cursor.index];
  const max = Math.max(1,...buckets.map(b=>Math.max(b.opened_count,b.closed_count)));
  const active = buckets.map(b=>b.active_count);
  const minActive = Math.max(0,Math.min(...active)-1);
  const maxActive = Math.max(0,...active)+1;
  const y = (v:number)=>96-25*(v-minActive)/(maxActive-minActive);
  const date = bucket && (bucket.start_date===bucket.end_date ? dateLabel(bucket.start_date)
    : `${dateLabel(bucket.start_date)} – ${dateLabel(bucket.end_date)}`);
  return <section className="trend" aria-label="Bargain Flow">
    <header><strong>Bargain Flow</strong>
      <div role="group" aria-label="Bargain period">
        {["7D","All"].map((name,i)=><button key={name} type="button" aria-pressed={history===!!i}
          onClick={()=>{setHistory(!!i);cursor.reset();}}>{name}</button>)}
      </div>
    </header>
    {bucket ? <>
      <div className="trend-reading"><time>{date}</time><span>{period?.bucket_days===7?"Weekly":"Daily"}</span></div>
      <div className="trend-plot flow-plot" {...cursor.props} aria-label="Bargain Flow"
        aria-valuetext={`${date}: ${bucket.opened_count} opened, ${bucket.closed_count} closed, ${bucket.active_count} active`}>
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <rect x={slot*cursor.index} width={slot} height="100" fill="#ffffff09"/>
          {buckets.map((b,i)=>{
            const x=positions[i]*100, w=Math.min(4,slot*.32);
            return <g key={b.start_date}>
              {[b.opened_count,b.closed_count].map((v,j)=><rect key={j} x={x+(j===0?-1.06:.06)*w}
                width={w} height={v/max*54} y={60-v/max*54} fill={j?"var(--bargain-closed)":"var(--bargain-opened)"}/>)}
            </g>;
          })}
          <line x1="0" x2="100" y1="64" y2="64" stroke="#344053"/>
          <polyline points={active.map((v,i)=>`${positions[i]*100},${y(v)}`).join(" ")}
            stroke="currentColor" strokeWidth="2" fill="none" strokeLinejoin="round"/>
        </svg>
        <i style={{left:`${positions[cursor.index]*100}%`}}><b style={{top:`${y(bucket.active_count)}%`}}/></i>
      </div>
      <footer><span>Opened {bucket.opened_count}</span><span>Closed {bucket.closed_count}</span><span>Active {bucket.active_count}</span></footer>
      <div className="trend-dates"><span>{dateLabel(buckets[0].start_date)}</span>
        <span>{dateLabel(buckets[buckets.length-1].end_date)}</span></div>
    </> : <p>No recorded Bargain activity.</p>}
  </section>;
}

export function AssetMap({ asset, portfolio }: {asset: string; portfolio: PortfolioPayload | null}) {
  const full=useMapFullscreen();
  const metrics={market_value:"Holding Value",market_price:"Market Price",quantity:"Quantity",strategy_vs_hodl:"Vault vs HODL"};
  const [metric,setMetric]=useState<keyof typeof metrics>("market_value");
  const [days,setDays]=useState(0);
  if (!portfolio) return <p>Waiting for Treasury data…</p>;
  const holding = portfolio.holdings.find(item => item.asset_symbol === asset);
  if (!holding) return <p>Holding unavailable.</p>;
  const timeline=dailyWindow(portfolio.timeline??[],days);
  const vault=metric==="strategy_vs_hodl";
  const dates:string[]=[];
  const y:(number|null)[]=[];
  timeline.forEach((point,i)=>{
    const previous=timeline[i-1];
    if(previous && Date.parse(point.snapshot_date)-Date.parse(previous.snapshot_date)>86400000){
      dates.push(new Date(Date.parse(previous.snapshot_date)+86400000).toISOString().slice(0,10));
      y.push(null);
    }
    dates.push(point.snapshot_date);
    y.push((vault?point.strategy_vs_hodl:point.holdings?.find(item=>item.asset_symbol===asset)?.[metric])??null);
  });
  const quantity=metric==="quantity";
  const latest=y.at(-1);
  const reading=!isTimelineValue(latest)?"—":vault?formatSignedCurrency(latest):quantity
    ?`${formatStackQuantity(latest,asset)} ${asset}`:formatCurrency(latest,metric==="market_price"?8:2);
  return <section className={"market-map-workspace asset-map"+full.className}>
    <div className="desk-tools">
      <h2>{vault?"Treasury":asset} · {metrics[metric]}</h2>
      {full.button}
    </div>
    {dates.length>0 && <div className="asset-reading"><strong>{reading}</strong><time>{dateLabel(dates[dates.length-1])} UTC</time></div>}
    <div className="desk-tools map-tools">
      <div>{Object.entries(metrics).map(([key,label])=><button key={key} type="button" className="market-map-tool"
        aria-pressed={metric===key} onClick={()=>setMetric(key as typeof metric)}>{label}</button>)}</div>
      <div>{[7,30,0].map(d=><button type="button" className="market-map-tool" key={d} aria-pressed={days===d} onClick={()=>setDays(d)}>{d?`${d}D`:"All"}</button>)}</div>
    </div>
    {vault && <p>Whole portfolio · excludes manual results</p>}
    {y.some(isTimelineValue)?<SpotPlot label={metrics[metric]} traces={[{
      type:"scatter",mode:"lines+markers",x:dates,y,connectgaps:false,name:metrics[metric],
      line:{color:"#edca86",width:2},marker:{size:y.map((v,i)=> i===y.length-1 || !isTimelineValue(y[i-1]) || !isTimelineValue(y[i+1]) ? 7 : y.length<=31?4:0)},
      fill:"none",
      hovertemplate:`%{x|%d %b %Y}<br>${quantity?"":"$"}%{y}${quantity?` ${holding.asset_symbol}`:""}<extra></extra>`
    }]} layout={{uirevision:`${asset}-${metric}-${days}`,xaxis:{...plotAxis,fixedrange:false,type:"date",showspikes:true,spikethickness:1,
      tickformat:"%d %b\n%Y",nticks:5},
      yaxis:{...plotAxis,tickprefix:quantity?"":"$",zeroline:vault,zerolinecolor:"#93a1b9",rangemode:vault?"tozero":"normal"}}}/>:<p>No recorded values in this period.</p>}
  </section>;
}

// Keep the reserve action switcher locked while its active form is submitting.
function useReserveBusy(onChange?: (busy: boolean) => void) {
  const [busy, setBusy] = useState(false);
  return [busy, (next: boolean) => {
    setBusy(next);
    onChange?.(next);
  }] as const;
}

function custodyDecision(action: "deposit" | "withdraw", asset: string, quantity: string, location: CustodyLocation,
  price?: string, quote?: string, fee?: string, feeAsset?: string): Decision {
  const deposit = action === "deposit";
  const details: [string, string][] = [["Amount", `${quantity} ${asset}`], ["Custody", CUSTODY_LABELS[location]]];
  if (deposit && price) details.push(["Entry cost", `${price} ${quote}`]);
  if (deposit && Number(fee) > 0) details.push(["Fee", `${fee} ${feeAsset || quote}`]);
  return {
    title: deposit ? "Bring Treasure In" : "Release Treasure",
    action: deposit ? "Record Deposit" : "Record Release", details,
    message: "I'll update your Treasury records only. No funds move on Binance or the blockchain."
  };
}

function CustodyPanel({
  holding,
  onPortfolioUpdated,
  inline = false,
  onBusyChange,
}: {
  holding: PortfolioHolding;
  inline?: boolean;
  onBusyChange?: (busy: boolean) => void;
  onPortfolioUpdated: (response: CreatePortfolioTransactionResponse) => void;
}): JSX.Element {
  const initialSource = primaryCustody(holding);
  const [action, setAction] = useState<CustodyAction | null>(null);
  const [source, setSource] = useState<CustodyLocation>(initialSource);
  const [destination, setDestination] = useState<CustodyLocation>(
    initialSource === "binance" ? "cold_storage" : "binance"
  );
  const [quantity, setQuantity] = useState<string>("");
  const [note, setNote] = useState<string>("");
  const [boundaryCustody, setBoundaryCustody] = useState<CustodyLocation>(initialSource);
  const [boundaryQuantity, setBoundaryQuantity] = useState<string>("");
  const [entryCost, setEntryCost] = useState<string>("");
  const [feeAmount, setFeeAmount] = useState<string>("");
  const [feeAsset, setFeeAsset] = useState<string>(holding.quote_symbol);
  const [boundaryNote, setBoundaryNote] = useState<string>("");
  const [saving, setSaving] = useReserveBusy(onBusyChange);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<boolean>(false);
  const available = custodyQuantity(holding, source);
  const releasable = custodyQuantity(holding, boundaryCustody);
  const fundedLocations = CUSTODY_LOCATIONS.filter((location) => custodyQuantity(holding, location) > 0);
  const { ask, dialog } = useConfirmation(JSON.stringify([holding.asset_symbol, available, releasable]));

  function changeSource(nextSource: CustodyLocation): void {
    setSource(nextSource);
    if (destination === nextSource) {
      setDestination(CUSTODY_LOCATIONS.find((location) => location !== nextSource) ?? "unassigned");
    }
    setQuantity("");
  }

  async function submitTransfer(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (saving || !await ask({
      title: "Move Treasure", action: "Record Move",
      message: "I'll update custody records only. No funds move on Binance or the blockchain.",
      details: [["Amount", `${quantity} ${holding.asset_symbol}`], ["From", CUSTODY_LABELS[source]], ["To", CUSTODY_LABELS[destination]]]
    })) return;
    setSaving(true);
    setError(null);
    try {
      const response = await fetchApi<CreatePortfolioTransactionResponse>("/api/portfolio/custody-transfers", {
        method: "POST",
        body: {
          asset_symbol: holding.asset_symbol,
          quote_symbol: holding.quote_symbol,
          quantity: asNumber(quantity),
          source_custody: source,
          destination_custody: destination,
          note,
        },
      });
      setQuantity("");
      setNote("");
      onPortfolioUpdated(response);
    } catch (transferError) {
      setError(transferError instanceof Error ? transferError.message : "Could not record the custody move.");
    } finally {
      setSaving(false);
    }
  }

  function changeAction(nextAction: CustodyAction): void {
    setAction(action === nextAction ? null : nextAction);
    setError(null);
    if (nextAction === "move" && available <= 0) changeSource(initialSource);
    if (nextAction === "release" && releasable <= 0) setBoundaryCustody(initialSource);
    setBoundaryQuantity("");
    setEntryCost("");
    setFeeAmount("");
    setBoundaryNote("");
  }

  async function submitBoundaryChange(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const isBringIn = action === "bring_in";
    if (saving || !await ask(custodyDecision(isBringIn ? "deposit" : "withdraw",
      holding.asset_symbol, boundaryQuantity, boundaryCustody, entryCost, holding.quote_symbol, feeAmount, feeAsset))) return;
    setSaving(true);
    setError(null);
    try {
      const response = await fetchApi<CreatePortfolioTransactionResponse>("/api/portfolio/transactions", {
        method: "POST",
        body: {
          tx_type: isBringIn ? "deposit" : "withdraw",
          asset_symbol: holding.asset_symbol,
          quantity: asNumber(boundaryQuantity),
          price: isBringIn ? asNumber(entryCost) : null,
          quote_symbol: holding.quote_symbol,
          fee_amount: isBringIn ? asNumber(feeAmount) : null,
          fee_asset: isBringIn ? feeAsset : holding.quote_symbol,
          note: boundaryNote,
          custody_location: boundaryCustody,
        },
      });
      setBoundaryQuantity("");
      setEntryCost("");
      setFeeAmount("");
      setBoundaryNote("");
      onPortfolioUpdated(response);
    } catch (boundaryError) {
      const fallback = isBringIn
        ? "Could not bring treasure into the vault."
        : "Could not release treasure from the vault.";
      setError(boundaryError instanceof Error ? boundaryError.message : fallback);
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="treasury-custody-panel">
      {dialog}
      {!inline ? <header className="treasury-asset-panel-head">
        <button
          type="button"
          className="treasury-asset-panel-toggle"
          aria-expanded={expanded}
          onClick={() => setExpanded((current) => !current)}
        >
          <span>Custody</span>
          <span className="treasury-custody-summary">
            {fundedLocations.map((location) => (
              <span key={location}>
                {CUSTODY_LABELS[location]} {formatStackQuantity(custodyQuantity(holding, location), holding.asset_symbol)}
              </span>
            ))}
          </span>
          <span className="treasury-asset-panel-chevron" aria-hidden="true" />
        </button>
      </header> : null}
      {inline || expanded ? <div className="treasury-custody-content">
        <div className="treasury-custody-breakdown">
          {CUSTODY_LOCATIONS.map((location) => (
            <div key={location} className={location === "binance" ? "treasury-custody-binance" : undefined}>
              <span>{CUSTODY_LABELS[location]}</span>
              <strong>{formatNumber(custodyQuantity(holding, location), 8)} {holding.asset_symbol}</strong>
            </div>
          ))}
        </div>
        <div className="treasury-custody-action-bar" aria-label="Treasury custody action">
          {([
            ["move", "Move"],
            ["bring_in", "Bring In"],
            ["release", "Release"],
          ] as const).map(([value, label]) => (
            <button
              key={value}
              type="button"
              className={`treasury-custody-action-btn${action === value ? " treasury-custody-action-btn-active" : ""}`}
              aria-pressed={action === value}
              disabled={saving}
              onClick={() => changeAction(value)}
            >
              {label}
            </button>
          ))}
        </div>
        {action === "move" ? (
          <form className="treasury-custody-form" onSubmit={(event) => void submitTransfer(event)}>
            <label className="dialog-user-field">
              From
              <select value={source} onChange={(event) => changeSource(event.target.value as CustodyLocation)}>
                {CUSTODY_LOCATIONS.map((location) => (
                  <option key={location} value={location} disabled={custodyQuantity(holding, location) <= 0}>
                    {CUSTODY_LABELS[location]}
                  </option>
                ))}
              </select>
            </label>
            <label className="dialog-user-field">
              To
              <select value={destination} onChange={(event) => setDestination(event.target.value as CustodyLocation)}>
                {CUSTODY_LOCATIONS.filter((location) => location !== source).map((location) => (
                  <option key={location} value={location}>{CUSTODY_LABELS[location]}</option>
                ))}
              </select>
            </label>
            <label className="dialog-user-field">
              Stack
              <input
                type="number"
                value={quantity}
                min="0"
                max={available}
                step="any"
                placeholder={formatNumber(available, 8)}
                onChange={(event) => setQuantity(event.target.value)}
                required
              />
            </label>
            <label className="dialog-user-field treasury-custody-note">
              Note
              <input
                type="text"
                value={note}
                maxLength={500}
                placeholder="Optional custody note"
                onChange={(event) => setNote(event.target.value)}
              />
            </label>
            <button type="submit" className="dialog-user-btn" disabled={saving || available <= 0}>
              {saving ? "Recording..." : "Record Move"}
            </button>
          </form>
        ) : action !== null ? (
          <form className="treasury-custody-boundary-form" onSubmit={(event) => void submitBoundaryChange(event)}>
            <label className="dialog-user-field">
              Custody
              <select
                value={boundaryCustody}
                onChange={(event) => {
                  setBoundaryCustody(event.target.value as CustodyLocation);
                  setBoundaryQuantity("");
                }}
              >
                {CUSTODY_LOCATIONS.map((location) => (
                  <option
                    key={location}
                    value={location}
                    disabled={action === "release" && custodyQuantity(holding, location) <= 0}
                  >
                    {CUSTODY_LABELS[location]}
                  </option>
                ))}
              </select>
            </label>
            <label className="dialog-user-field">
              Stack
              <input
                type="number"
                value={boundaryQuantity}
                min="0"
                max={action === "release" ? releasable : undefined}
                step="any"
                placeholder={action === "release" ? formatNumber(releasable, 8) : "0.25"}
                onChange={(event) => setBoundaryQuantity(event.target.value)}
                required
              />
              {action === "release" ? (
                <small className="treasury-field-hint">
                  Available in {CUSTODY_LABELS[boundaryCustody]}: {formatNumber(releasable, 8)} {holding.asset_symbol}
                </small>
              ) : null}
            </label>
            {action === "bring_in" ? (
              <>
                <label className="dialog-user-field">
                  Entry Cost
                  <input
                    type="number"
                    value={entryCost}
                    min="0"
                    step="any"
                    placeholder={holding.is_dry_powder ? "1" : formatNumber(holding.average_cost, 6)}
                    onChange={(event) => setEntryCost(event.target.value)}
                    required={!holding.is_dry_powder}
                  />
                </label>
                <label className="dialog-user-field">
                  Fee
                  <input
                    type="number"
                    value={feeAmount}
                    min="0"
                    step="any"
                    placeholder="0"
                    onChange={(event) => setFeeAmount(event.target.value)}
                  />
                </label>
                <label className="dialog-user-field">
                  Fee Coin
                  <input
                    type="text"
                    value={feeAsset}
                    autoCapitalize="characters"
                    onChange={(event) => setFeeAsset(event.target.value.toUpperCase())}
                  />
                </label>
              </>
            ) : null}
            <label className="dialog-user-field treasury-custody-boundary-note">
              Note
              <input
                type="text"
                value={boundaryNote}
                maxLength={500}
                placeholder={action === "bring_in" ? "Where this treasure came from" : "Why this treasure leaves the vault"}
                onChange={(event) => setBoundaryNote(event.target.value)}
              />
            </label>
            <button
              type="submit"
              className="dialog-user-btn treasury-custody-boundary-submit"
              disabled={saving || (action === "release" && releasable <= 0)}
            >
              {saving
                ? "Recording..."
                : action === "bring_in"
                  ? "Bring Treasure In"
                  : "Release Treasure"}
            </button>
          </form>
        ) : null}
        <p className="treasury-custody-disclaimer">
          Treasury accounting only. No exchange or blockchain transfer is initiated.
        </p>
        {error ? <p className="form-error">{error}</p> : null}
      </div> : null}
    </section>
  );
}

async function waitForControlCommand(commandId: string): Promise<TreasuryReceipt> {
  const deadline = Date.now() + 90000;
  for (let attempt = 0; attempt < 180; attempt += 1) {
    if (Date.now() >= deadline) break;
    const command = await fetchApi<TreasuryReceipt>(`/api/control/commands/${encodeURIComponent(commandId)}`, {
      signal: AbortSignal.timeout(5000)
    }).catch(() => null);
    if (!command || command.command_id !== commandId || command.confirmation_expired) break;
    if (command.status === "completed" || command.status === "failed") {
      return command;
    }
    await new Promise((resolve) => window.setTimeout(resolve, 500));
  }
  throw new Error("I couldn't confirm the result. Check the Ledger before retrying.");
}

function spotDecision(preview: SpotOrderIntent, options: {
  feeFuel?: boolean;
  intake?: boolean;
  bargain?: string;
  pnl?: number | null;
}): Decision {
  const { feeFuel, intake, bargain, pnl } = options;
  const side = preview.side === "buy" ? "Buy" : "Sell";
  const asset = preview.asset_symbol;
  const details: [string, string][] = [
    [feeFuel ? "Est. before fees" : "Quantity", `${formatNumber(preview.requested_quantity, 8)} ${asset}`],
    [feeFuel ? "Spendable budget" : "Estimated value", `${formatNumber(preview.estimated_quote_value, 8)} ${preview.quote_symbol}`]
  ];
  if (bargain) details.push(["Open PnL", formatSignedCurrency(pnl)]);
  if (intake) details.push(["New Target", `${preview.requested_quantity} ${asset} (100% protected)`]);
  else if (preview.request?.projected_target_quantity != null) {
    details.push(["Projected Target", `${formatNumber(preview.request.projected_target_quantity, 8)} ${asset}`]);
  }
  if (bargain && preview.side==="buy" && preview.request?.estimated_committed != null) {
    details.push(["Committed",formatCurrency(preview.request.estimated_committed)],
      ["Spendable",formatCurrency(preview.request.estimated_spendable ?? 0)]);
  }
  if (bargain && preview.request?.projected_gap != null)
    details.push(["Est. gap before fees",`${formatNumber(preview.request.projected_gap,8)} ${asset}`]);
  if (preview.request?.use_protected_cash) {
    details.push(["Protected Cash", `Allowed (est. ${formatCurrency(preview.request.estimated_protected_cash_required ?? 0)})`]);
  }
  return {
    title: bargain ? `Close ${bargain}` : feeFuel ? "Top Up BNB Fuel" : `${side} ${asset}`,
    action: `${side} ${asset}`, danger: true, details,
    estimateNote: bargain ? "The market price and PnL are estimates until the order fills." : "The final market price and value may vary.",
    message: `I'll place a real ${preview.side} order on Binance Spot. It may fill immediately. I can't reverse a fill.`,
    expiresAt: preview.preview_expires_at_ms ?? preview.request?.preview_expires_at_ms
  };
}

async function executeConfirmedSpotOrder(preview: SpotOrderIntent, feeFuel = false): Promise<number> {
  const queued = await fetchApi<SpotOrderQueueResponse>(
    `/api/portfolio/spot-orders/${encodeURIComponent(preview.intent_id)}/execute`,
    { method: "POST", body: { confirmation: "CONFIRM_SPOT_ORDER" }, signal: AbortSignal.timeout(15000) }
  );
  const command = await waitForControlCommand(queued.command_id);
  if (command.status === "failed") throw new Error(command.message || "Binance Spot order failed.");
  const quantity = confirmedFill(command, preview.intent_id, feeFuel);
  if (quantity === null) {
    throw new Error("I couldn't confirm the fill. Check the Ledger before retrying.");
  }
  return quantity;
}

function treasuryClauses(rules: TreasuryRules): JSX.Element {
  const levelText = rules?.signal.levels_pct.map((value) => `${value}%`).join(" / ") ?? "...";
  const accumulationLevelText =
    (rules?.signal.accumulation_levels_pct ?? rules?.signal.levels_pct)
      ?.map((value) => `${value}%`)
      .join(" / ") ?? "...";
  const sellText = rules?.signal.base_tranches_pct.map((value) => `${value}%`).join(" / ") ?? "...";
  const buyText = rules?.signal.accumulation_tranches_pct.map((value) => `${value}%`).join(" / ") ?? "...";

  return (
    <>
      <p>1. <span className="contract-term">Market bell.</span> Every <span className="contract-value">{rules.signal_refresh_seconds}s</span>, I shall inspect each coin&apos;s 24-hour move and decide whether the market is offering a buying or selling opportunity.</p>
      <p>2. <span className="contract-term">Signal ladders.</span> Bargain moves of <span className="contract-value">{levelText}</span> and accumulation drops of <span className="contract-value">{accumulationLevelText}</span> shall open their respective Levels 1 through {rules.signal.levels_pct.length}.</p>
      <p>3. <span className="contract-term">Campaign stakes.</span> When I am building cash, Bargain Levels shall commit <span className="contract-value">{sellText}</span> of the campaign purse. When I am gathering more of the asset, Accumulation Levels shall commit <span className="contract-value">{buyText}</span> of spendable reserve.</p>
      <p>4. <span className="contract-term">Initial Goal · Pure RV.</span> At each SELL signal I take <span className="contract-value">1.5 × the asset’s RV20</span> from closed daily candles and limit the Goal to <span className="contract-value">3–10%</span>. If RV20 is unavailable, I use <span className="contract-value">{rules.progression.close_profit_pct}%</span>. I keep that Goal for fourteen full days from the sale. A nonnegative Goal allows a direct buyback.</p>
      <p>5. <span className="contract-term">Inventory discipline.</span> A new selling campaign may command <span className="contract-value">{rules.progression.campaign_capacity_pct}%</span> of the policy-sellable inventory kept in my Binance custody. Cold Storage stays beyond my reach. Once no more than <span className="contract-value">{rules.progression.full_deploy_threshold_pct}%</span> of that allowance remains, I may deploy all of it.</p>
      <p>6. <span className="contract-term">Market adjustments.</span> Daily conditions adjust each sale within the campaign and sellable balance. I may include a remainder too small to trade separately.</p>
      <p>7. <span className="contract-term">Bargain capacity.</span> When BTC trend and the asset’s direction are both Up, I pause new sales at five open Bargains. Otherwise sellable inventory sets the limit.</p>
      <p>8. <span className="contract-term">Adaptive Goal.</span> After fourteen full days I deduct one percentage point, then deduct weekly. Every eight deductions the weekly step grows by one point. BTC trend, efficiency and direction each subtract one point when Up or add one when Down. I replace these adjustments daily and never exceed the initial Goal.</p>
      <p>9. <span className="contract-term">Peak buyback.</span> Reaching a negative Goal arms the buyback unless the initial Goal is already met. Once armed, I follow the highest observed minute close and wait for a pullback equal to daily volatility. Earlier Goals no longer apply.</p>
      <p>10. <span className="contract-term">Inventory recovery.</span> Losses never reduce Target. Gains and Accumulation repair missing coins first, including each cash asset’s own shortfall.</p>
      <p>11. <span className="contract-term">Committed cash.</span> Each automatic buyback may spend only its own sale proceeds, including fees.</p>
    </>
  );
}

function SpotOrderPanel({
  holding,
  assetSymbol,
  quoteSymbol = "USDT",
  treasuryIntake = false,
  feeFuel = false,
  onBusyChange,
  exchange,
  summary,
  onExecuted,
}: {
  holding?: PortfolioHolding;
  assetSymbol?: string;
  quoteSymbol?: string;
  treasuryIntake?: boolean;
  feeFuel?: boolean;
  onBusyChange?: (busy: boolean) => void;
  exchange: PortfolioExchange | null;
  summary: PortfolioSummary;
  onExecuted: () => Promise<void>;
}): JSX.Element {
  const resolvedAsset = holding?.asset_symbol ?? assetSymbol?.trim().toUpperCase() ?? "";
  const resolvedQuote = holding?.quote_symbol ?? quoteSymbol;
  const [tradeSide, setTradeSide] = useState<"buy" | "sell" | null>(null);
  const side = tradeSide ?? "buy";
  const buyOnly = treasuryIntake || feeFuel;
  const formId = useId();
  const quantityInput = useRef<HTMLInputElement>(null);
  const [quantity, setQuantity] = useState<string>("");
  const [prepared, setPrepared] = useState<{ order: SpotOrderIntent; context: string } | null>(null);
  const [stage, setStage] = useState<string | null>(null);
  const [busy, setBusy] = useReserveBusy(onBusyChange);
  const [error, setError] = useState<string | null>(null);
  const [useProtectedCash, setUseProtectedCash] = useState<boolean>(false);
  const executionReady = Boolean(exchange?.spot_execution_enabled && exchange?.is_balance_verified && exchange?.can_trade
    && (!feeFuel || summary.spot_fee_fuel?.started_at_ms != null));
  const canChooseSell = Boolean(holding && holding.binance_quantity > 1e-8
    && (!executionReady || holding.exchange_binance_free_quantity > 1e-8));
  const previewContext = JSON.stringify([
    resolvedAsset, resolvedQuote, side, quantity, useProtectedCash, executionReady,
    holding?.quantity, holding?.target_quantity, holding?.protected_floor_quantity,
    holding?.immediately_sellable_quantity,
    side === "sell" ? holding?.exchange_binance_free_quantity : exchange?.usdt_free,
    side === "buy" ? summary.vault_reserve_spendable : null,
    side === "buy" ? summary.vault_reserve_retained : null,
    side === "buy" ? summary.vault_reserve_committed : null,
  ]);
  const preview = prepared?.context === previewContext ? prepared.order : null;
  const { ask, dialog } = useConfirmation(preview?.intent_id);

  useEffect(() => {
    if (tradeSide !== null) quantityInput.current?.focus({ preventScroll: true });
  }, [tradeSide]);

  useEffect(() => {
    if (prepared && prepared.context !== previewContext) {
      setPrepared(null);
      setStage("I need a new preview. Your balance or policy changed.");
    }
  }, [prepared, previewContext]);

  function toggleSide(nextSide: "buy" | "sell"): void {
    setTradeSide(tradeSide === nextSide ? null : nextSide);
    setQuantity("");
    setPrepared(null);
    setStage(null);
    setError(null);
    setUseProtectedCash(false);
  }

  async function requestPreview(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if ((!buyOnly && tradeSide === null) || busy || !executionReady || (side === "sell" && !canChooseSell)) return;
    setBusy(true);
    setError(null);
    setStage("I'm checking your rules and Binance balance.");
    try {
      const result = await fetchApi<SpotOrderIntent>(
        feeFuel ? "/api/portfolio/fee-fuel/preview" : "/api/portfolio/spot-orders/preview",
        {
          method: "POST",
          body: feeFuel ? { budget_quote: asNumber(quantity) } : {
            asset_symbol: resolvedAsset,
            quote_symbol: resolvedQuote,
            side,
            quantity: asNumber(quantity),
            treasury_intake: treasuryIntake,
            use_protected_cash: side === "buy" && useProtectedCash,
          },
        },
      );
      setPrepared({ order: result, context: previewContext });
      setStage(null);
    } catch (previewError) {
      setPrepared(null);
      setStage(null);
      setError(previewError instanceof Error ? previewError.message : "Could not prepare the Spot order preview.");
    } finally {
      setBusy(false);
    }
  }

  async function executeOrder(): Promise<void> {
    if (!preview || !executionReady || busy) {
      return;
    }
    const decision = spotDecision(preview, { feeFuel, intake: treasuryIntake });
    if (!await ask(decision)) {
      if (decision.expiresAt != null && Date.now() >= decision.expiresAt) {
        setPrepared(null);
        setStage("Preview expired. No order was sent. Preview again.");
      }
      return;
    }
    setPrepared(null);
    setBusy(true);
    setError(null);
    setStage("I'm placing your order on Binance Spot.");
    try {
      const executedQuantity = await executeConfirmedSpotOrder(preview, feeFuel);
      setStage(`I've recorded the fill: ${formatNumber(executedQuantity, 8)} ${preview.asset_symbol}.`);
      setQuantity("");
      await onExecuted();
    } catch (executeError) {
      setError(executeError instanceof Error ? executeError.message : "Could not execute the Binance Spot order.");
      setStage("Check the Treasury Ledger before retrying.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section
      className={`treasury-spot-order-panel${buyOnly ? " treasury-spot-order-panel-intake" : ""}`}
      aria-label={`Trade ${resolvedAsset || "a new treasure"} on Binance`}
    >
      {dialog}
      {!buyOnly ? (
        <header className="treasury-asset-trade-bar">
          <div className="treasury-asset-trade-label">
            <h3>Manual Trade</h3>
            <span>Binance Spot</span>
          </div>
          <div className="treasury-asset-trade-actions">
            {(["buy", "sell"] as const).map((action) => (
              <button
                key={action}
                type="button"
                className={`treasury-asset-trade-btn treasury-asset-trade-btn-${action}`}
                aria-expanded={tradeSide === action}
                aria-controls={formId}
                disabled={busy || (action === "sell" && !canChooseSell && tradeSide !== "sell")}
                onClick={() => toggleSide(action)}
              >
                {action === "buy" ? "Buy" : "Sell"}
              </button>
            ))}
          </div>
        </header>
      ) : null}
      <div id={formId} className="treasury-spot-order-content" hidden={!buyOnly && tradeSide === null}>
        {!executionReady ? (
          <p className="treasury-spot-order-lock">
            {feeFuel && summary.spot_fee_fuel?.started_at_ms == null
              ? "Fee fuel tracking is not active on the live bot."
              : !exchange?.is_balance_verified ? "A fresh Binance Spot snapshot is required." : "Binance Spot trading is unavailable."}
          </p>
        ) : null}
        <form className="treasury-spot-order-form" onSubmit={(event) => void requestPreview(event)}>
          <label className="dialog-user-field">
            {feeFuel ? "Budget (USDT)" : `Quantity (${resolvedAsset || "Coin"})`}
            <input
              ref={quantityInput}
              type="number"
              min={feeFuel ? "0.01" : "0.00000001"}
              max={feeFuel ? summary.vault_reserve_spendable : undefined}
              step={feeFuel ? "0.01" : "any"}
              value={quantity}
              onChange={(event) => {
                setQuantity(event.target.value);
                setPrepared(null);
                setStage(null);
                setError(null);
              }}
              required
              disabled={busy}
            />
          </label>
          <button
            type="submit"
            className="dialog-user-btn"
            disabled={busy || !executionReady || !resolvedAsset || (side === "sell" && !canChooseSell)
              || (feeFuel && summary.vault_reserve_spendable < 0.01)}
          >
            {busy ? "Please wait..." : feeFuel ? "Preview Top-Up" : side === "sell" ? "Preview Sell" : "Preview Buy"}
          </button>
          {!feeFuel && side === "buy" && summary.vault_reserve_retained > 0 ? (
            <label className="treasury-protected-cash-option treasury-spot-protected-option">
              <input
                type="checkbox"
                checked={useProtectedCash}
                onChange={(event) => {
                  setUseProtectedCash(event.target.checked);
                  setPrepared(null);
                  setStage(null);
                  setError(null);
                }}
                disabled={busy}
              />
              <span>Allow Protected Cash ({formatCurrency(summary.vault_reserve_retained)})</span>
            </label>
          ) : null}
        </form>
        <div className="treasury-spot-order-capacity">
          {side === "buy" ? (
            <>
              <span>Spendable Reserve <strong>{formatCurrency(summary.vault_reserve_spendable)}</strong></span>
              {!feeFuel ? <span>Binance Free <strong>{formatCurrency(exchange?.is_balance_verified ? exchange.usdt_free : null)}</strong></span> : null}
            </>
          ) : holding ? (
            <span>Binance Free <strong>{exchange?.is_balance_verified
              ? `${formatNumber(holding.exchange_binance_free_quantity, 8)} ${holding.asset_symbol}` : "Pending"}</strong></span>
          ) : null}
          {treasuryIntake ? (
            <span>New policy <strong>Target quantity · 100% protected</strong></span>
          ) : null}
        </div>
        {preview ? (
          <section className={`treasury-spot-order-preview treasury-spot-order-preview-${preview.side}`}>
            <header>
              <span>PREVIEW · NOT SENT</span>
              <strong>{feeFuel ? "BNB Fee Fuel" : `${preview.side.toUpperCase()} ${formatNumber(preview.requested_quantity, 8)} ${preview.asset_symbol}`}</strong>
            </header>
            <div>
              <span>Estimated Price <strong>{formatCurrency(preview.estimated_price, 6)}</strong></span>
              <span>{feeFuel ? "USDT Budget" : "Estimated Value"} <strong>{formatCurrency(preview.estimated_quote_value)}</strong></span>
              {(preview.request?.estimated_protected_cash_required ?? 0) > 0 ? (
                <span>Protected Cash <strong>{formatCurrency(preview.request?.estimated_protected_cash_required)}</strong></span>
              ) : null}
              {feeFuel ? (
                <span>Estimated BNB · Before Fees <strong>{formatNumber(preview.requested_quantity, 8)} BNB</strong></span>
              ) : (
                <span>Projected Holding <strong>{formatNumber(preview.projected_holding_quantity, 8)} {preview.asset_symbol}</strong></span>
              )}
              {feeFuel ? null : treasuryIntake ? (
                <span>Initial Policy <strong>100% protected · Accumulate Cash</strong></span>
              ) : preview.request?.projected_target_quantity !== null
                && preview.request?.projected_target_quantity !== undefined ? (
                <span>Projected Target <strong>{formatNumber(preview.request.projected_target_quantity, 8)} {preview.asset_symbol}</strong></span>
              ) : (
                <span>Protected Floor <strong>{formatNumber(preview.protected_floor_quantity, 8)} {preview.asset_symbol}</strong></span>
              )}
            </div>
            <button type="button" className="dialog-user-btn treasury-spot-execute-btn" disabled={busy || !executionReady} onClick={() => void executeOrder()}>
              {busy ? "Executing..." : feeFuel ? "Review BNB Buy" : `Review ${preview.side === "buy" ? "Buy" : "Sell"}`}
            </button>
          </section>
        ) : null}
        {stage ? <p className="treasury-spot-order-stage" role="status">{stage}</p> : null}
        {error ? <p className="form-error">{error}</p> : null}
      </div>
    </section>
  );
}

function AssetPolicyPanel({
  holding,
  onUpdated,
}: {
  holding: PortfolioHolding;
  onUpdated: (response: UpdatePortfolioPolicyResponse) => void;
}): JSX.Element {
  const currentTarget = holding.target_quantity ?? holding.quantity;
  const targetField = String(Number(currentTarget.toPrecision(15)));
  const [targetQuantity, setTargetQuantity] = useState<string>(targetField);
  const [minimumHoldingPct, setMinimumHoldingPct] = useState<string>(String(holding.minimum_holding_pct ?? 100));
  const [tradingObjective, setTradingObjective] = useState<string>(holding.trading_objective ?? "accumulate_cash");
  const [saving, setSaving] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<boolean>(false);
  const repairSurplus = holding.binance_repair_surplus_quantity ?? 0;
  const unexplainedCustodyVariance = holding.binance_unexplained_custody_variance ?? holding.binance_custody_variance;

  useEffect(() => {
    setTargetQuantity(targetField);
    setMinimumHoldingPct(String(holding.minimum_holding_pct ?? 100));
    setTradingObjective(holding.trading_objective ?? "accumulate_cash");
  }, [targetField, holding.minimum_holding_pct, holding.trading_objective]);

  async function submitPolicy(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    setSaving(true);
    setError(null);
    try {
      const response = await fetchApi<UpdatePortfolioPolicyResponse>(
        `/api/portfolio/assets/${encodeURIComponent(holding.asset_symbol)}/policy`,
        {
          method: "POST",
          body: {
            quote_symbol: holding.quote_symbol,
            target_quantity: targetQuantity === targetField ? currentTarget : asNumber(targetQuantity),
            minimum_holding_pct: asNumber(minimumHoldingPct),
            trading_objective: tradingObjective,
          },
        }
      );
      onUpdated(response);
    } catch (policyError) {
      setError(policyError instanceof Error ? policyError.message : "Could not update the asset policy.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="treasury-policy-panel">
      <header className="treasury-asset-panel-head">
        <button
          type="button"
          className="treasury-asset-panel-toggle"
          aria-expanded={expanded}
          onClick={() => setExpanded((current) => !current)}
        >
          <span>Policy</span>
          <span className="treasury-policy-summary">
            <span>{swingObjectiveLabel(holding.trading_objective ?? "accumulate_cash")}</span>
            <span>Min {formatPercent(holding.minimum_holding_pct)}</span>
          </span>
          <span className="treasury-asset-panel-chevron" aria-hidden="true" />
        </button>
      </header>
      {expanded ? <div className="treasury-policy-content">
        <form className="treasury-policy-form treasury-asset-policy-form" onSubmit={(event) => void submitPolicy(event)}>
          <label className="dialog-user-field">
            Target Holding
            <input
              type="number"
              value={targetQuantity}
              min="0.00000001"
              step="any"
              onChange={(event) => setTargetQuantity(event.target.value)}
              required
            />
          </label>
          <label className="dialog-user-field">
            Minimum Holding %
            <input
              type="number"
              value={minimumHoldingPct}
              min="0"
              max="100"
              step="any"
              onChange={(event) => setMinimumHoldingPct(event.target.value)}
              required
            />
          </label>
          <label className="dialog-user-field">
            Trading Objective
            <select value={tradingObjective} onChange={(event) => setTradingObjective(event.target.value)}>
              <option value="accumulate_cash">Accumulate Cash</option>
              <option value="accumulate_asset">Accumulate Asset</option>
            </select>
          </label>
          <button type="submit" className="dialog-user-btn" disabled={saving}>
            {saving ? "Saving..." : "Update Policy"}
          </button>
        </form>
        {error ? <p className="form-error">{error}</p> : null}
        <dl className="treasury-policy-key-metrics">
          <div>
            <dt>Protected Floor</dt>
            <dd>{formatNumber(holding.protected_floor_quantity, 8)} {holding.asset_symbol}</dd>
          </div>
          {holding.amount_below_protected_floor > 0 ? (
            <div>
              <dt>Below Floor</dt>
              <dd className="value-negative">
                {formatNumber(holding.amount_below_protected_floor, 8)} {holding.asset_symbol}
              </dd>
            </div>
          ) : null}
        </dl>
        <details className="treasury-policy-diagnostics">
          <summary>Inventory details</summary>
          <dl className="treasury-policy-key-metrics">
            {([
              ["Current Stack", holding.quantity],
              ["Recorded Binance", holding.binance_quantity],
              ["Binance Free", holding.sellable_inventory_is_exchange_verified ? holding.exchange_binance_free_quantity : null],
              ["Binance Locked", holding.sellable_inventory_is_exchange_verified ? holding.exchange_binance_locked_quantity : null],
            ] as const).map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value === null ? "Pending" : `${formatNumber(value, 8)} ${holding.asset_symbol}`}</dd>
              </div>
            ))}
            {holding.sellable_inventory_is_exchange_verified && repairSurplus > 1e-8 ? (
              <div>
                <dt>Repair Surplus</dt>
                <dd>{formatNumber(repairSurplus, 8)} {holding.asset_symbol}</dd>
              </div>
            ) : null}
            {holding.sellable_inventory_is_exchange_verified && Math.abs(unexplainedCustodyVariance) > 1e-8 ? (
              <div>
                <dt>Custody Difference</dt>
                <dd className="treasury-policy-variance">{formatNumber(unexplainedCustodyVariance, 8)} {holding.asset_symbol}</dd>
              </div>
            ) : null}
          </dl>
        </details>
      </div> : null}
    </section>
  );
}

function TreasuryCashActions({
  holding,
  summary,
  exchange,
  onPortfolioUpdated,
  onReload,
}: HoldingCardProps): JSX.Element {
  const [menu, setMenu] = useState<ReserveAction | null>(null);
  const panelId = useId();
  const [cashDirection, setCashDirection] = useState<RetainedCashDirection>("to_retained");
  const [officeDirection, setOfficeDirection] = useState<"to_office" | "from_office">("to_office");
  const [quantity, setQuantity] = useState("");
  const [allowProtected, setAllowProtected] = useState(false);
  const [pending, setPending] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const spendable = summary.vault_reserve_spendable;
  const protectedCash = summary.vault_reserve_retained;
  const toOffice = officeDirection === "to_office";
  const spotFree = exchange?.is_balance_verified && exchange.usdt_free !== null ? exchange.usdt_free : Infinity;
  const officeLimit = toOffice
    ? Math.min(spotFree, allowProtected ? summary.vault_reserve_available : spendable)
    : undefined;
  const moveLimit = cashDirection === "to_retained" ? spendable : protectedCash;
  const officeEnabled = exchange?.treasury_transfer_enabled === true;
  const { ask, dialog } = useConfirmation(JSON.stringify([menu, spendable, protectedCash, officeLimit, officeEnabled]));

  function resetForm(): void {
    setQuantity("");
    setAllowProtected(false);
    setStatus(null);
    setError(null);
  }

  function toggleMenu(next: ReserveAction): void {
    resetForm();
    setMenu(menu === next ? null : next);
  }

  async function submitCashMove(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const amount = asNumber(quantity);
    if (pending || amount === null || amount <= 0 || amount > moveLimit) return;
    const direction = cashDirection === "to_retained" ? "Spendable to Protected" : "Protected to Spendable";
    if (!await ask({
      title: "Move Cash", action: "Move Cash",
      message: "I'll reallocate Free Cash. No Binance transfer or change to Invested Capital.",
      details: [["Amount", `${amount} USDT`], ["Direction", direction]]
    })) return;

    setPending(true);
    setError(null);
    setStatus(null);
    try {
      const response = await fetchApi<UpdateCashPolicyResponse>("/api/portfolio/cash-policy/transfer", {
        method: "POST",
        body: { direction: cashDirection, quantity: amount },
      });
      setQuantity("");
      onPortfolioUpdated(response);
      setStatus("I've updated the cash allocation.");
    } catch (moveError) {
      setError(moveError instanceof Error ? moveError.message : "Could not move cash.");
    } finally {
      setPending(false);
    }
  }

  async function submitOfficeTransfer(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const amount = asNumber(quantity);
    if (pending || !officeEnabled || amount === null || amount <= 0 || (officeLimit !== undefined && amount > officeLimit)) return;
    const protectedAmount = toOffice ? Math.max(0, amount - spendable) : 0;
    const usesProtected = allowProtected && protectedAmount > 0;
    const direction = toOffice ? "Treasury to Futures Office" : "Futures Office to Treasury";
    const details: [string, string][] = [
      ["Amount", `${amount} USDT`], ["Direction", direction],
      ["Invested Capital", `${toOffice ? "-" : "+"}${amount} USDT`]
    ];
    if (usesProtected) details.push(["Protected Cash", formatCurrency(protectedAmount, 8)]);
    if (!await ask({
      title: "Office Transfer", action: "Transfer USDT", danger: true, details,
      message: "I'll transfer real USDT between your Binance Spot and Futures wallets."
    })) return;

    setPending(true);
    setError(null);
    setStatus("I'm transferring the USDT on Binance.");
    try {
      const queued = await fetchApi<TreasuryTransferQueueResponse>("/api/portfolio/office-transfers", {
        method: "POST",
        signal: AbortSignal.timeout(15000),
        body: {
          direction: officeDirection,
          quantity: amount,
          confirmation: "CONFIRM_TREASURY_TRANSFER",
          use_protected_cash: usesProtected,
        },
      });
      const command = await waitForControlCommand(queued.command_id);
      if (command.status !== "completed") {
        throw new Error(command.message || "Office transfer failed.");
      }
      if (!transferMatches(command, officeDirection, amount)) {
        throw new Error("I couldn't verify this transfer with Binance.");
      }
      setQuantity("");
      setAllowProtected(false);
      setStatus(`I've verified the transfer of ${amount} USDT from ${direction} with Binance.`);
      await onReload();
    } catch (transferError) {
      setError(transferError instanceof Error ? transferError.message : "Could not complete the Office transfer.");
      setStatus("Check Cash Activity before retrying.");
    } finally {
      setPending(false);
    }
  }

  const isOffice = menu === "office";
  const limit = isOffice ? officeLimit : moveLimit;
  return (
    <div className="treasury-cash-actions" role="group" aria-label="Cash management">
      {dialog}
      <div className="treasury-cash-action-bar">
        {([
          ["spendable", "Move Cash"],
          ["office", "Office Transfer"],
          ["policy", <><span className="treasury-policy-prefix">Cash </span>Policy {formatPercent(summary.free_cash_retention_pct)}</>],
          ["custody", "Custody"],
          ["fuel", "Top Up BNB"],
        ] as const).map(([key, label]) => (
          <button key={key} type="button" data-action={key} className="treasury-custody-action-btn"
            aria-expanded={menu === key} aria-controls={panelId} disabled={pending}
            onClick={() => toggleMenu(key)}>
            {label}
          </button>
        ))}
      </div>
      <div id={panelId} hidden={!menu}>
        {menu === "fuel" ? (
          <SpotOrderPanel assetSymbol="BNB" feeFuel exchange={exchange} summary={summary}
            onExecuted={onReload} onBusyChange={setPending} />
        ) : menu === "policy" ? (
          <CashPolicyPanel summary={summary} onUpdated={onPortfolioUpdated} onBusyChange={setPending} />
        ) : menu === "custody" ? (
          <CustodyPanel inline holding={holding} onPortfolioUpdated={onPortfolioUpdated} onBusyChange={setPending} />
        ) : menu ? (
          <section className={`treasury-retained-transfer-panel${isOffice ? " treasury-retained-office-panel" : ""}`}>
            <header>
              <span>{isOffice ? "Futures Office" : "Spendable / Protected"}</span>
              <strong>{isOffice ? "Binance transfer" : "Treasury only"}</strong>
            </header>
            <form className="treasury-retained-transfer-form" onSubmit={isOffice ? submitOfficeTransfer : submitCashMove}>
              <label className="dialog-user-field">
                Direction
                {isOffice ? (
                  <select value={officeDirection} disabled={pending} onChange={(event) => {
                    setOfficeDirection(event.target.value as "to_office" | "from_office");
                    resetForm();
                  }}>
                    <option value="to_office">Treasury → Office</option>
                    <option value="from_office">Office → Treasury</option>
                  </select>
                ) : (
                  <select value={cashDirection} disabled={pending} onChange={(event) => {
                    setCashDirection(event.target.value as RetainedCashDirection);
                    resetForm();
                  }}>
                    <option value="to_retained">Spendable → Protected</option>
                    <option value="to_spendable">Protected → Spendable</option>
                  </select>
                )}
              </label>
              <label className="dialog-user-field">
                Amount (USDT)
                <input type="number" inputMode="decimal" min="0.01" max={limit} step="0.01"
                  value={quantity} placeholder="0.00" onChange={(event) => setQuantity(event.target.value)}
                  disabled={pending} required />
              </label>
              <button type="submit" className="dialog-user-btn"
                disabled={pending || (isOffice && !officeEnabled) || (limit !== undefined && limit < 0.01)}>
                {pending ? "Processing..." : isOffice ? "Transfer USDT" : "Move Cash"}
              </button>
              {isOffice && toOffice && protectedCash > 0 ? (
                <label className="treasury-protected-cash-option treasury-cash-protected-option">
                  <input type="checkbox" checked={allowProtected} disabled={pending}
                    onChange={(event) => setAllowProtected(event.target.checked)} />
                  <span>Allow Protected Cash ({formatCurrency(protectedCash)})</span>
                </label>
              ) : null}
            </form>
            {isOffice && !officeEnabled ? (
              <p className="treasury-policy-note">Office transfers are disabled.</p>
            ) : limit !== undefined ? (
              <p className="treasury-policy-note">{isOffice ? "Transferable" : "Available to move"}: {formatCurrency(limit)}</p>
            ) : null}
            {status ? <p className="treasury-spot-order-stage" role="status">{status}</p> : null}
            {error ? <p className="form-error" role="alert">{error}</p> : null}
          </section>
        ) : null}
      </div>
    </div>
  );
}

function CashPolicyPanel({
  summary,
  onUpdated,
  onBusyChange,
}: {
  summary: PortfolioSummary;
  onBusyChange?: (busy: boolean) => void;
  onUpdated: (response: UpdateCashPolicyResponse) => void;
}): JSX.Element {
  const [retentionPct, setRetentionPct] = useState(String(summary.free_cash_retention_pct));
  const [saving, setSaving] = useReserveBusy(onBusyChange);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setRetentionPct(String(summary.free_cash_retention_pct));
  }, [summary.free_cash_retention_pct]);

  async function submitPolicy(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const pct = asNumber(retentionPct);
    if (saving || pct === null || pct < 0 || pct > 100) return;
    setSaving(true);
    setError(null);
    try {
      const response = await fetchApi<UpdateCashPolicyResponse>("/api/portfolio/cash-policy", {
        method: "POST",
        body: { free_cash_retention_pct: pct },
      });
      onUpdated(response);
    } catch (policyError) {
      setError(policyError instanceof Error ? policyError.message : "Could not update the cash policy.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="treasury-policy-content">
      <form className="treasury-policy-form treasury-cash-policy-form" onSubmit={submitPolicy}>
        <label className="dialog-user-field">
          Cash Profit to Protect (%)
          <input type="number" min="0" max="100" step="any" value={retentionPct}
            onChange={(event) => setRetentionPct(event.target.value)} disabled={saving} required />
        </label>
        <button type="submit" className="dialog-user-btn" disabled={saving}>
          {saving ? "Saving..." : "Update Policy"}
        </button>
      </form>
      {error ? <p className="form-error" role="alert">{error}</p> : null}
    </div>
  );
}

function PhaseReading({swing}: {swing: SpotSwing}) {
  const b=swing.buyback;
  if (swing.economics.status==="closed") return <small>{formatSwingAge(swing.age_seconds)} · {swing.close_reason || "Settled"}</small>;
  const mark=swing.current_market_price;
  const target=swing.take_profit_price;
  const distance=mark && target!=null ? `${financialText(Math.abs(100*(target/mark-1)), "%")} away` : "Pending";
  if (!b) return <small className="phase-reading">{target == null ? "Target pending" : `Target · ${distance}`}</small>;
  if (b.phase==="Armed") return <small className="phase-reading">
    Peak {formatCurrency(b.peak,6)} · Pullback {formatPercent(b.pullback)} / {formatPercent(b.rv)}
    {b.rv!=null && b.rv>0 && <progress aria-label="Pullback toward buyback" max={b.rv} value={Math.max(0,b.pullback)}/>}
  </small>;
  return <small className="phase-reading">
    Goal {formatSignedPercent(b.goal)} · {distance}<span className="phase-next">{b.phase==="Static" ? `Adaptive ${utc(b.adaptive_at)}` : `Next −${b.next_step} pp · ${utc(b.next_at)}`}</span>
  </small>;
}

function SwingLedgerRow({
  swing,
  activity = null,
  occurredAt,
  summary,
  onBargainClosed,
}: {
  swing: SpotSwing;
  activity?: string | null;
  occurredAt: string;
  summary: PortfolioSummary;
  onBargainClosed: () => Promise<void>;
}): JSX.Element {
  const views = useViews();
  const timeline = useRef<HTMLAnchorElement>(null);
  const [expanded, setExpanded] = useState(() => {
    const origin = views.current.mapOrigin;
    return origin?.activity === activity && origin.id === swing.swing_id;
  });
  useEffect(() => {
    const origin = views.current.mapOrigin;
    if (origin?.activity !== activity || origin.id !== swing.swing_id || !timeline.current?.offsetWidth) return;
    delete views.current.mapOrigin;
    timeline.current.scrollIntoView({block:"center",behavior:"instant"});
    timeline.current.focus({preventScroll:true});
  }, [views, activity, swing.swing_id]);
  const [closing, setClosing] = useState<boolean>(false);
  const desk=useDesk();
  const selected=desk?.map && desk.bargain===swing.swing_id;
  const [closeStatus, setCloseStatus] = useState<string | null>(null);
  const [closeError, setCloseError] = useState<string | null>(null);
  const [useProtectedCash, setUseProtectedCash] = useState<boolean>(false);
  const economics = swing.economics;
  const { ask, dialog } = useConfirmation(JSON.stringify([
    swing.swing_id, economics.status, economics.remaining_quantity, useProtectedCash, summary.vault_reserve_retained
  ]));
  const showsRealizedAssetPnl = economics.status === "closed"
    && swing.trading_objective === "accumulate_asset";
  const pnl = showsRealizedAssetPnl
    ? economics.realized_net_asset_change
    : economics.status === "closed"
      ? economics.realized_pnl_quote
      : economics.unrealized_pnl_quote;
  const pnlPct = showsRealizedAssetPnl
    ? economics.realized_net_asset_change_pct
    : economics.status === "closed"
      ? economics.realized_pnl_pct
      : economics.unrealized_pnl_pct;
  const formattedPnl = showsRealizedAssetPnl
    ? formatSignedAssetQuantity(pnl, swing.asset_symbol)
    : formatSignedCurrency(pnl);
  const formattedHeadlinePnl = typeof pnlPct === "number"
    ? `${formattedPnl} · ${formatSignedPercent(pnlPct)}`
    : formattedPnl;
  const quantity = economics.opening_quantity || swing.planned_quantity;
  const fees = Object.entries(economics.fees_by_asset);
  const canClose = economics.status !== "closed" && economics.opening_quantity > 0 && economics.remaining_quantity > 0;
  const canAuthorizeProtectedClose = canClose
    && swing.origin_side === "sell"
    && (economics.unrealized_pnl_quote ?? 0) < 0
    && summary.vault_reserve_retained > 0;

  async function closeBargain(): Promise<void> {
    if (closing || !canClose) return;
    setClosing(true);
    setCloseError(null);
    setCloseStatus("I'm checking the closing price.");
    try {
      const preview = await fetchApi<SpotOrderIntent>(
        `/api/portfolio/bargains/${encodeURIComponent(swing.swing_id)}/close-preview`,
        { method: "POST", body: { use_protected_cash: useProtectedCash } }
      );
      const confirmed = await ask(spotDecision(preview, {
        bargain: swingIdentity(swing.swing_id), pnl: economics.unrealized_pnl_quote
      }));
      if (!confirmed) {
        setCloseStatus(null);
        return;
      }
      setCloseStatus("I'm placing the closing order on Binance Spot.");
      const filled = await executeConfirmedSpotOrder(preview);
      setCloseStatus(`I've recorded the fill: ${formatNumber(filled, 8)} ${preview.asset_symbol}.`);
      await onBargainClosed();
    } catch (error) {
      setCloseStatus(null);
      setCloseError(error instanceof Error ? error.message : "Could not close this Bargain.");
    } finally {
      setClosing(false);
    }
  }

  return (
    <article className={`treasury-swing-row treasury-swing-row-${economics.status}`} data-selected={selected}>
      {dialog}
      <button
        type="button"
        className="treasury-swing-toggle"
        aria-expanded={expanded}
        onClick={() => setExpanded((current) => !current)}
      >
        <span className="treasury-ledger-type treasury-swing-type">{selected?"On Map":desk?swing.asset_symbol:"Bargain"}</span>
        <span className="treasury-swing-summary">
          <strong><span className="wide-word">Bargain </span>{swingReference(swing.swing_id)} {swing.buyback && <span data-phase={swing.buyback.phase}>· {swing.buyback.phase} · {formatSwingAge(swing.age_seconds)}</span>}</strong>
          <span>
            {swing.origin_side.toUpperCase()} {formatNumber(quantity, 8)} {swing.asset_symbol}
            {economics.weighted_opening_price !== null
              ? ` at ${formatCurrency(economics.weighted_opening_price, 6)}`
              : " · Awaiting first execution"}
          </span>
          {desk && <PhaseReading swing={swing}/>}
        </span>
        <span className={`treasury-swing-status treasury-swing-status-${economics.status}`}>
          {swingStatusLabel(economics.status)}
        </span>
        <strong className={signedToneClass(pnl, "treasury-swing-pnl")}>{formattedHeadlinePnl}</strong>
        <span className="treasury-holding-chevron" aria-hidden="true" />
      </button>
      {expanded ? (
        <div className="treasury-swing-details">
          <div className="treasury-swing-metrics">
            <span><small>Objective</small><strong>{swingObjectiveLabel(swing.trading_objective)}</strong></span>
            {economics.status!=="closed" && <span><small>Remaining</small><strong>{formatNumber(economics.remaining_quantity, 8)} {swing.asset_symbol}</strong></span>}
            <span><small>Opened</small><strong>{formatDateTimeEu(occurredAt)}</strong></span>
            {!swing.buyback && <span><small>Age</small><strong>{formatSwingAge(swing.age_seconds)}</strong></span>}
            {canClose && swing.committed != null && <span><small>Committed</small><strong>{formatCurrency(swing.committed)}</strong></span>}
            <span>
              <small>{showsRealizedAssetPnl ? "Realized Asset PnL" : "Realized PnL"}</small>
              <strong className={signedToneClass(pnl, "")}>
                {showsRealizedAssetPnl
                  ? formatSignedAssetQuantity(pnl, swing.asset_symbol)
                  : formatSignedCurrency(economics.realized_pnl_quote)}
                {typeof pnlPct === "number" && economics.status === "closed"
                  ? ` · ${formatSignedPercent(pnlPct)}`
                  : ""}
              </strong>
            </span>
            {economics.status!=="closed" && <span>
              <small>Open PnL</small>
              <strong className={signedToneClass(economics.unrealized_pnl_quote, "")}>
                {formatSignedCurrency(economics.unrealized_pnl_quote)}
                {typeof economics.unrealized_pnl_pct === "number"
                  ? ` · ${formatSignedPercent(economics.unrealized_pnl_pct)}`
                  : ""}
              </strong>
            </span>}
            {canClose ? (
              <span>
                <small>Market Price</small>
                <strong>{formatCurrency(swing.current_market_price, 6)}</strong>
              </span>
            ) : null}
            {canClose ? (
              <span>
                  <small>{(swing.buyback?.goal ?? 0)<0 ? "Arm at" : "Buyback at"}</small>
                <strong>
                  {swing.take_profit_price == null ? "Pending" : (swing.origin_side === "sell" ? "≤ " : "≥ ")+formatCurrency(swing.take_profit_price, 6)}
                </strong>
              </span>
            ) : null}
          </div>
          {swing.buyback && <BuybackDetails b={swing.buyback} closed={economics.status==="closed"} />}
          {swing.executions.length>0 && <Link ref={timeline} prefetch={false} className="treasury-swing-reason"
            href={`/chart?bargain=${encodeURIComponent(swing.swing_id)}`}
            onClick={event => {
              if (!event.defaultPrevented && !event.button && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey)
                views.current.mapOrigin = {activity, id:swing.swing_id};
            }}>View Bargain Timeline on Market Map →</Link>}
          {swing.opening_message ? <p className="treasury-swing-reason">{swing.opening_message}</p> : null}
          <details className="asset-intel fill-record">
            <summary><strong>Executions · {swing.executions.length}</strong>
              <span className="intel-verdict">Fees · {fees.length
                ? fees.map(([asset, amount]) => `${formatNumber(amount, 8)} ${asset}`).join(" · ")
                : "None"}</span>
              <span className="treasury-asset-panel-chevron" aria-hidden="true" />
            </summary>
          {swing.executions.length ? (
            <div className="treasury-swing-executions">
              {swing.executions.map((execution) => (
                <div key={execution.execution_id}>
                  <span className={`treasury-swing-side treasury-swing-side-${execution.side}`}>
                    {execution.side.toUpperCase()}
                  </span>
                  <strong>{formatNumber(execution.quantity, 8)} {swing.asset_symbol} at {formatCurrency(execution.price, 6)}</strong>
                  <span>
                    Fee {execution.fee_amount
                      ? `${formatNumber(execution.fee_amount, 8)} ${execution.fee_asset ?? "Unknown"}`
                      : "none"}
                  </span>
                  <time>{formatDateTimeEu(execution.executed_at)}</time>
                </div>
              ))}
            </div>
          ) : (
            <p className="status-performance-note">No executions have reached this Bargain yet.</p>
          )}
          <footer className="treasury-swing-footer">
            <span>Full ID <strong>{swing.swing_id}</strong></span>
          </footer>
          </details>
          {canClose ? (
            <div className="treasury-swing-close">
              <div aria-live="polite">
                {canAuthorizeProtectedClose ? (
                  <label className="treasury-protected-cash-option treasury-close-protected-option">
                    <input
                      type="checkbox"
                      checked={useProtectedCash}
                      onChange={(event) => setUseProtectedCash(event.target.checked)}
                      disabled={closing}
                    />
                    <span>
                      Use Protected Cash if committed + spendable cash is insufficient
                      ({formatCurrency(summary.vault_reserve_retained)} available)
                    </span>
                  </label>
                ) : null}
                {closeStatus ? <p>{closeStatus}</p> : null}
                {closeError ? <p className="form-error">{closeError}</p> : null}
              </div>
              <button
                type="button"
                className={desk?"dialog-user-btn button-danger treasury-swing-close-button":signedToneClass(pnl, "dialog-user-btn treasury-swing-close-button")}
                aria-disabled={closing}
                onClick={() => void closeBargain()}
              >
                {closing ? "Closing..." : "Close Bargain"}
              </button>
            </div>
          ) : null}
        </div>
      ) : null}
    </article>
  );
}

function LedgerSortControls({
  sortBy,
  sortDirection,
  onSortChange,
  onDirectionToggle,
  ariaLabel,
}: {
  sortBy: BargainLedgerSort;
  sortDirection: BargainLedgerDirection;
  onSortChange: (sort: BargainLedgerSort) => void;
  onDirectionToggle: () => void;
  ariaLabel: string;
}): JSX.Element {
  return (
    <div className="treasury-bargain-sort">
      <span>Sort by</span>
      {ariaLabel==="Bargains Ledger" ? <select aria-label="Sort Bargains" value={sortBy} onChange={e=>onSortChange(e.target.value as BargainLedgerSort)}>
          {Object.entries({date:"Date",pnl:"PnL",goal:"Goal",age:"Age",distance:"Distance to trigger",armed:"Armed duration",committed:"Committed"}).map(([key,label])=><option key={key} value={key}>{label}</option>)}
        </select> : <div className="treasury-bargain-sort-options" aria-label={`${ariaLabel} sort field`}>
        {(["date", "pnl"] as const).map((value) => (
          <button
            key={value}
            type="button"
            className={sortBy === value ? "treasury-bargain-sort-active" : undefined}
            aria-pressed={sortBy === value}
            onClick={() => onSortChange(value)}
          >
            {value === "pnl" ? "PnL" : "Date"}
          </button>
        ))}
      </div>}
      <button
        type="button"
        className="treasury-bargain-sort-direction"
        aria-label={`Sort ${sortDirection === "desc" ? "ascending" : "descending"}`}
        onClick={onDirectionToggle}
      >
        {sortDirection === "desc" ? "Desc" : "Asc"}
        <span
          className={`treasury-bargain-sort-arrow treasury-bargain-sort-arrow-${sortDirection}`}
          aria-hidden="true"
        />
      </button>
    </div>
  );
}

export type BargainView = {
  search: string; phase: string; filter: AssetLedgerFilter; sortBy: BargainLedgerSort;
  sortDirection: BargainLedgerDirection; offset: number;
};

function PortfolioBargainLedger({
  refreshKey,
  summary,
  onBargainClosed,
}: {
  refreshKey: string;
  summary: PortfolioSummary;
  onBargainClosed: () => Promise<void>;
}): JSX.Element {
  const views = useViews();
  const [saved] = useState(() => views.current.bargains);
  const [ledger, setLedger] = useState<BargainLedgerPayload | null>(null);
  const [phase,setPhase] = useState(saved?.phase ?? "All");
  const [showSort,setShowSort] = useState(false);
  const desk=useDesk();
  const [query,setQuery]=useState(saved?.search ?? "");
  const [search,setSearch]=useState(query);
  useEffect(()=>{
    const timer=window.setTimeout(()=>setSearch(query.trim()),300);
    return ()=>window.clearTimeout(timer);
  },[query]);
  const active = usePanelActive();
  const requestRef = useRef<AbortController | null>(null);
  const offsetRef = useRef(saved?.offset ?? 0);
  const [filter, setFilter] = useState<AssetLedgerFilter>(saved?.filter ?? "open");
  const [sortBy, setSortBy] = useState<BargainLedgerSort>(saved?.sortBy ?? "pnl");
  const [sortDirection, setSortDirection] = useState<BargainLedgerDirection>(saved?.sortDirection ?? "desc");
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const loadEntries = useCallback(async (offset: number): Promise<void> => {
    requestRef.current?.abort();
    const request = new AbortController();
    requestRef.current = request;
    const params = new URLSearchParams({phase,filter,sort:sortBy,direction:sortDirection,entry_offset:String(offset),search});
    setLoading(true);
    setError(null);
    try {
      const payload = await fetchApi<BargainLedgerPayload>(
        `/api/portfolio/bargains?${params}`,
        {signal: request.signal}
      );
      if (request.signal.aborted) return;
      if (offset > 0 && offset >= payload.entry_count) {
        await loadEntries(Math.max(0, Math.floor((payload.entry_count - 1) / payload.entry_limit) * payload.entry_limit));
        return;
      }
      offsetRef.current = payload.entry_offset;
      const origin = views.current.mapOrigin;
      if (origin?.activity === null && !payload.entries.some(entry => entry.swing.swing_id === origin.id))
        delete views.current.mapOrigin;
      views.current.bargains = {phase,filter,search,sortBy,sortDirection,offset:payload.entry_offset};
      setLedger(payload);
    } catch (loadError) {
      if (request.signal.aborted) return;
      setError(loadError instanceof Error ? loadError.message : "Could not load the Bargains Ledger.");
    } finally {
      if (!request.signal.aborted) setLoading(false);
    }
  }, [filter, phase, sortBy, sortDirection, search, views]);

  const criteria = JSON.stringify([filter,phase,sortBy,sortDirection,search]);
  const previous = useRef(criteria);
  useEffect(() => {
    if (previous.current !== criteria) {
      offsetRef.current = 0;
      previous.current = criteria;
    }
    setLedger(null);
  }, [criteria]);

  useEffect(() => {
    if (!active) return;
    void loadEntries(offsetRef.current);
    return () => requestRef.current?.abort();
  }, [active, loadEntries, refreshKey]);

  function changeFilter(nextFilter: AssetLedgerFilter): void {
    if (nextFilter === filter) return;
    setPhase("All");
    setLoading(true);
    setFilter(nextFilter);
    setLedger(null);
  }

  function changeSort(nextSort: BargainLedgerSort): void {
    if (nextSort === sortBy) return;
    setLoading(true);
    setSortBy(nextSort);
    setLedger(null);
  }

  function toggleSortDirection(): void {
    setLoading(true);
    setSortDirection((current) => current === "desc" ? "asc" : "desc");
    setLedger(null);
  }

  const entries = ledger?.entries ?? [];
  const count = ledger?.entry_count ?? 0;
  const limit = ledger?.entry_limit ?? 5;
  const offset = ledger?.entry_offset ?? 0;
  const rangeStart = count > 0 ? offset + 1 : 0;
  const rangeEnd = Math.min(offset + entries.length, count);
  const hasLater = offset > 0;
  const hasEarlier = offset + entries.length < count;

  return (
    <section id="treasury-bargain-ledger" className="treasury-bargain-ledger" aria-label="Bargains Ledger" data-sort-open={showSort}>
      <header className="treasury-bargain-ledger-head">
        <div>
          <h2>Bargains</h2>
          {desk ? <input className="desk-search" type="search" aria-label="Search Bargains" placeholder="Asset or Bargain ID" maxLength={100}
            value={query} onChange={event=>setQuery(event.target.value)} /> : <p>Every active and settled Bargain across the vault.</p>}
        </div>
        {ledger ? <span>{count} {count === 1 ? "entry" : "entries"}</span> : null}
        <button type="button" className="bargain-sort-toggle" aria-expanded={showSort}
          onClick={()=>setShowSort(!showSort)}>Sort · {({date:"Date",pnl:"PnL",goal:"Goal",age:"Age",distance:"Distance",armed:"Armed",committed:"Committed"})[sortBy]} {sortDirection==="desc"?"↓":"↑"}</button>
      </header>
      <div className="treasury-bargain-ledger-controls">
        <div className="treasury-ledger-filter" aria-label="Bargains Ledger filter">
          {(["all", "open", "closed"] as const).map((value) => (
            <button
              key={value}
              type="button"
              className={filter === value ? "treasury-ledger-filter-active" : undefined}
              aria-pressed={filter === value}
              onClick={() => changeFilter(value)}
            >
              {value[0].toUpperCase() + value.slice(1)}
            </button>
          ))}
        </div>
        <LedgerSortControls
          sortBy={sortBy}
          sortDirection={sortDirection}
          onSortChange={changeSort}
          onDirectionToggle={toggleSortDirection}
          ariaLabel="Bargains Ledger"
        />
      </div>
      {filter === "open" && (
        <div className="treasury-ledger-filter phase-filter" role="group" aria-label="Bargain phase">
          {["All", "Static", "Adaptive", "Armed"].map(p => (
            <button type="button" key={p} aria-pressed={phase === p}
              className={phase === p ? "treasury-ledger-filter-active" : undefined}
              onClick={() => { if (phase !== p) { setPhase(p); setLedger(null); } }}>
              {p === "All" ? "All phases" : p}{summary.phases?.[p] && <span className="phase-count">{summary.phases[p].count}</span>}
            </button>
          ))}
        </div>
      )}
      {filter === "open" && phase !== "All" && summary.phases?.[phase] && (
        <p className="status-performance-note">Committed · {phase} · {formatCurrency(summary.phases[phase].committed)}</p>
      )}
      {loading && !ledger ? <p className="status-performance-note">Opening the Bargains Ledger...</p> : null}
      {error ? <p className="form-error">{error}</p> : null}
      {!loading && !error && entries.length === 0 ? (
        <p className="trade-history-empty-sheet">
          {filter === "all" ? "No Bargains have been recorded yet." : `No ${filter} Bargains.`}
        </p>
      ) : null}
      {entries.length ? (
        <>
          <div className="treasury-ledger-stack">
            {entries.map((entry) => (
              <SwingLedgerRow
                key={entry.entry_id}
                swing={entry.swing}
                occurredAt={entry.occurred_at}
                summary={summary}
                onBargainClosed={async () => {
                  await onBargainClosed();
                  await loadEntries(offset);
                }}
              />
            ))}
          </div>
          <Pagination label="Bargain pages" sorted
            start={rangeStart} end={rangeEnd} total={count} loading={loading}
            previous={hasLater ? () => void loadEntries(Math.max(0, offset - limit)) : undefined}
            first={() => void loadEntries(0)}
            next={hasEarlier ? () => void loadEntries(offset + limit) : undefined}
          />
        </>
      ) : null}
    </section>
  );
}

function AssetLedger({
  holding,
  summary,
  refreshKey,
  standalone = false,
  onPortfolioUpdated,
  onReload,
}: {
  holding: PortfolioHolding;
  summary: PortfolioSummary;
  refreshKey: string;
  standalone?: boolean;
  onPortfolioUpdated: (response: CreatePortfolioTransactionResponse) => void;
  onReload: () => Promise<void>;
}): JSX.Element {
  const [ledger, setLedger] = useState<AssetLedgerPayload | null>(null);
  const active = usePanelActive();
  const views = useViews();
  const saved = standalone && views.current.activity?.symbol === holding.asset_symbol ? views.current.activity : undefined;
  const [filter, setFilter] = useState<AssetLedgerFilter>(saved?.filter ?? (holding.is_dry_powder ? "all" : "open"));
  const [sortBy, setSortBy] = useState<BargainLedgerSort>(saved?.sortBy ?? "date");
  const [sortDirection, setSortDirection] = useState<BargainLedgerDirection>(saved?.sortDirection ?? "desc");
  const [loading, setLoading] = useState<boolean>(true);
  const [updatingTransactionId, setUpdatingTransactionId] = useState<string | null>(null);
  const { ask, dialog } = useConfirmation(refreshKey);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState(standalone);
  const requestRef = useRef<AbortController | null>(null);
  const offsetRef = useRef(saved?.offset ?? 0);

  const loadEntries = useCallback(async (offset: number): Promise<void> => {
    requestRef.current?.abort();
    const request = new AbortController();
    requestRef.current = request;
    setLoading(true);
    setError(null);
    try {
      const payload = await fetchApi<AssetLedgerPayload>(
        `/api/portfolio/assets/${encodeURIComponent(holding.asset_symbol)}/ledger` +
        `?quote_symbol=${encodeURIComponent(holding.quote_symbol)}` +
        `&filter=${encodeURIComponent(filter)}` +
        `&sort=${encodeURIComponent(sortBy)}` +
        `&direction=${encodeURIComponent(sortDirection)}` +
        `&entry_offset=${offset}`,
        { signal: request.signal },
      );
      if (request.signal.aborted) return;
      if (offset > 0 && offset >= payload.entry_count) {
        await loadEntries(Math.max(0, Math.floor((payload.entry_count - 1) / payload.entry_limit) * payload.entry_limit));
        return;
      }
      offsetRef.current = payload.entry_offset;
      if (standalone) {
        const origin = views.current.mapOrigin;
        if (origin?.activity === holding.asset_symbol &&
            !payload.entries.some(entry => entry.entry_type === "swing" && entry.swing.swing_id === origin.id))
          delete views.current.mapOrigin;
        views.current.activity = {symbol:holding.asset_symbol, filter, sortBy, sortDirection, offset:payload.entry_offset};
      }
      setLedger(payload);
    } catch (loadError) {
      if (!request.signal.aborted) {
        setError(loadError instanceof Error ? loadError.message : "Could not load the asset ledger.");
      }
    } finally {
      if (!request.signal.aborted) setLoading(false);
    }
  }, [filter, holding.asset_symbol, holding.quote_symbol, sortBy, sortDirection, standalone, views]);

  useEffect(() => {
    if (!active || !expanded) return;
    void loadEntries(offsetRef.current);
    return () => requestRef.current?.abort();
  }, [active, expanded, loadEntries, refreshKey]);

  function resetLedgerPage(): void {
    requestRef.current?.abort();
    offsetRef.current = 0;
    setLoading(true);
    setLedger(null);
  }

  function changeFilter(nextFilter: AssetLedgerFilter): void {
    if (nextFilter === filter) return;
    resetLedgerPage();
    setFilter(nextFilter);
  }

  function changeSort(nextSort: BargainLedgerSort): void {
    if (nextSort === sortBy) return;
    resetLedgerPage();
    setSortBy(nextSort);
  }

  function toggleSortDirection(): void {
    resetLedgerPage();
    setSortDirection((current) => current === "desc" ? "asc" : "desc");
  }

  async function setTransactionStatus(transaction: PortfolioTransaction): Promise<void> {
    const nextStatus = transaction.status === "voided" ? "settled" : "voided";
    const verb = nextStatus === "voided" ? "Void" : "Restore";
    if (updatingTransactionId || !await ask({
      title: `${verb} ${transactionLabel(transaction.tx_type)}`, action: `${verb} Entry`, danger: nextStatus === "voided",
      message: "I'll change your Treasury records only. This won't reverse or place an exchange order.",
      details: [["Amount", `${transaction.quantity} ${transaction.asset_symbol}`], ["Recorded", formatDateTimeEu(transaction.executed_at)]]
    })) return;
    setUpdatingTransactionId(transaction.transaction_id);
    setError(null);
    const currentRequest = requestRef.current;
    try {
      const response = await fetchApi<CreatePortfolioTransactionResponse>(
        `/api/portfolio/transactions/${encodeURIComponent(transaction.transaction_id)}/status`,
        { method: "POST", body: { status: nextStatus } }
      );
      if (currentRequest === requestRef.current && !currentRequest?.signal.aborted) {
        await loadEntries(offsetRef.current);
      }
      onPortfolioUpdated(response);
    } catch (updateError) {
      setError(updateError instanceof Error ? updateError.message : "Could not update the Treasury entry.");
    } finally {
      setUpdatingTransactionId(null);
    }
  }

  const entries = ledger?.entries ?? [];
  const count = ledger?.entry_count ?? 0;
  const limit = ledger?.entry_limit ?? 5;
  const offset = ledger?.entry_offset ?? 0;
  const rangeStart = count > 0 ? offset + 1 : 0;
  const rangeEnd = Math.min(offset + entries.length, count);
  const hasLater = offset > 0;
  const hasEarlier = offset + entries.length < count;
  const cashReserve = isUsdtReserve(holding);

  return (
    <section className="treasury-asset-ledger">
      {dialog}
      {!standalone && <header className="treasury-asset-panel-head">
        <button
          type="button"
          className="treasury-asset-panel-toggle"
          aria-expanded={expanded}
          onClick={() => setExpanded((current) => !current)}
        >
          <span>{cashReserve ? "Cash Activity" : "Activity"}</span>
          <span>
            {filter === "open"
              ? `${ledger?.entry_count ?? holding.open_bargain_count ?? "—"} open`
              : ledger
              ? `${count} ${count === 1 ? "entry" : "entries"}`
              : holding.is_dry_powder ? "History" : "Activity"}
          </span>
          <span className="treasury-asset-panel-chevron" aria-hidden="true" />
        </button>
      </header>}
      {expanded && !holding.is_dry_powder ? (
        <div className="treasury-bargain-ledger-controls treasury-asset-ledger-controls">
          <div className="treasury-ledger-filter" aria-label="Activity filter">
            {(["open", "closed", "all"] as const).map((value) => (
              <button
                key={value}
                type="button"
                className={filter === value ? "treasury-ledger-filter-active" : undefined}
                aria-pressed={filter === value}
                onClick={() => changeFilter(value)}
              >
                {value[0].toUpperCase() + value.slice(1)}
              </button>
            ))}
          </div>
          <LedgerSortControls
            sortBy={sortBy}
            sortDirection={sortDirection}
            onSortChange={changeSort}
            onDirectionToggle={toggleSortDirection}
            ariaLabel="Activity"
          />
        </div>
      ) : null}
      {expanded && loading && !ledger ? <p className="status-performance-note">Opening the ledger...</p> : null}
      {expanded && error ? <p className="form-error">{error}</p> : null}
      {expanded && !loading && !error && entries.length === 0 ? (
        <p className="trade-history-empty-sheet">
          {filter === "all"
            ? `No entries for ${holding.asset_symbol} yet.`
            : `No ${filter} Bargains for ${holding.asset_symbol}.`}
        </p>
      ) : null}
      {expanded && entries.length ? (
        <>
          <div className="treasury-ledger-stack">
            {entries.map((entry) => {
              if (entry.entry_type === "cash") {
                return (
                  <article key={entry.entry_id} className="treasury-ledger-row treasury-cash-ledger-row">
                    <span className={signedToneClass(entry.cash_event.amount_quote, "treasury-ledger-cash-delta")}>
                      {formatSignedCurrency(entry.cash_event.amount_quote)}
                    </span>
                    <span className="treasury-ledger-main">
                      <span className="treasury-ledger-entry">
                        {entry.cash_event.label} · {entry.cash_event.asset_symbol}
                      </span>
                      <small>Bargain #{entry.cash_event.swing_id.slice(-6).toUpperCase()}</small>
                    </span>
                    <span className="treasury-ledger-meta">{formatDateTimeEu(entry.occurred_at)}</span>
                  </article>
                );
              }
              if (entry.entry_type === "swing") {
                return (
                  <SwingLedgerRow
                    key={entry.entry_id}
                    activity={holding.asset_symbol}
                    swing={entry.swing}
                    occurredAt={entry.occurred_at}
                    summary={summary}
                    onBargainClosed={async () => {
                      await onReload();
                      await loadEntries(offset);
                    }}
                  />
                );
              }
              const transaction = entry.transaction;
              const isCashEntry = typeof entry.free_cash_delta === "number";
              const cashLabel = transaction.source === "binance_fee_fuel" ? "BNB fee fuel top-up"
                : transaction.office_transfer_direction === "to_office"
                ? "Transferred to Futures Office"
                : transaction.office_transfer_direction === "from_office"
                  ? "Received from Futures Office"
                  : transaction.spot_quote_leg && transaction.swing_id
                    ? "Bargain cash flow"
                  : transaction.spot_quote_leg
                      ? transaction.source === "binance_manual"
                        ? transaction.tx_type === "buy"
                          ? "Manual sale proceeds"
                          : "Manual asset purchase"
                        : "Asset accumulation"
                      : transactionLabel(transaction.tx_type);
              const canVoid = transaction.source === "manual";
              const reclassified = transaction.inventory_repair_reclassification === true;
              return (
                <article
                  key={entry.entry_id}
                  className={`treasury-ledger-row${transaction.status === "voided" ? " treasury-ledger-row-voided" : ""}`}
                >
                  <span className={isCashEntry
                    ? signedToneClass(entry.free_cash_delta, "treasury-ledger-cash-delta")
                    : reclassified ? "treasury-ledger-type" : transactionToneClass(transaction.tx_type)}>
                    {isCashEntry ? formatSignedCurrency(entry.free_cash_delta) : reclassified ? "Unmanaged" : transactionLabel(transaction.tx_type)}
                  </span>
                  <span className="treasury-ledger-main">
                    <span className="treasury-ledger-entry">
                      {isCashEntry ? cashLabel : `${formatNumber(transaction.quantity, 8)} ${transaction.asset_symbol}`}
                      {isCashEntry
                        ? transaction.note ? ` · ${transaction.note}` : ""
                        : ""}
                      {!isCashEntry && transaction.tx_type === "custody_transfer" && transaction.source_custody && transaction.destination_custody
                        ? ` from ${CUSTODY_LABELS[transaction.source_custody]} to ${CUSTODY_LABELS[transaction.destination_custody]}`
                        : !isCashEntry && transaction.price
                          ? ` at ${formatCurrency(transaction.price, 6)}`
                          : !isCashEntry ? ` in ${CUSTODY_LABELS[transaction.custody_location]}` : ""}
                    </span>
                    {transaction.status === "voided" ? <small>Voided</small> : null}
                  </span>
                  <span className="treasury-ledger-meta">{formatDateTimeEu(transaction.executed_at)}</span>
                  {canVoid ? <button
                    type="button"
                    className="treasury-ledger-action"
                    disabled={updatingTransactionId === transaction.transaction_id}
                    onClick={() => void setTransactionStatus(transaction)}
                  >
                    {updatingTransactionId === transaction.transaction_id
                      ? "Saving..."
                      : transaction.status === "voided"
                        ? "Restore"
                        : "Void"}
                  </button> : <span />}
                </article>
              );
            })}
          </div>
          <Pagination label="Asset history pages"
            start={rangeStart} end={rangeEnd} total={count} loading={loading}
            previous={hasLater ? () => void loadEntries(Math.max(0, offset - limit)) : undefined}
            first={() => void loadEntries(0)}
            next={hasEarlier ? () => void loadEntries(offset + limit) : undefined}
          />
        </>
      ) : null}
    </section>
  );
}

function TreasuryCashBreakdown({ summary, exchange }: {
  summary: PortfolioSummary;
  exchange: PortfolioExchange | null;
}): JSX.Element {
  const [showAssets, setShowAssets] = useState(false);
  const breakdownId = useId();
  const commitments = summary.vault_reserve_commitments_by_asset;
  const { cashShortfall, fuelShortfall } = vaultReserve(summary, exchange);
  const fuel = summary.spot_fee_fuel;
  const fees = -trackedFeeCost(fuel);
  return (
    <div className="treasury-cash-breakdown" role="group" aria-label="Vault Reserve breakdown">
      <div className="treasury-cash-bucket treasury-cash-bucket-free">
        <div className="treasury-cash-bucket-heading">
          <span>Free Cash</span>
          <strong>{formatCurrency(summary.vault_reserve_available)}</strong>
        </div>
        <div className="treasury-cash-metrics">
          <span>Spendable <strong className={signedToneClass(summary.vault_reserve_spendable, "")}>
            {formatCurrency(summary.vault_reserve_spendable)}
          </strong></span>
          <span>Protected <strong className="treasury-cash-protected-value">
            {formatCurrency(summary.vault_reserve_retained)}
          </strong></span>
        </div>
      </div>
      <button className="treasury-cash-bucket treasury-cash-commitments" type="button"
        aria-expanded={showAssets} aria-controls={breakdownId} onClick={() => setShowAssets(!showAssets)}>
        <span className="treasury-cash-bucket-heading">
          <span>Committed</span>
          <strong>{formatCurrency(summary.vault_reserve_committed)}</strong>
        </span>
        <span className="treasury-cash-metrics">
          <span>Open Bargains <strong>{formatNumber(summary.open_swing_count, 0)}</strong></span>
          <span className="treasury-cash-by-asset">By asset <span className="treasury-asset-panel-chevron" aria-hidden="true" /></span>
        </span>
      </button>
      <div className="treasury-cash-bucket treasury-cash-fuel">
        <div className="treasury-cash-bucket-heading">
          <span>BNB Fee Fuel</span>
          <strong>{formatNumber(fuel?.quantity_bnb ?? 0, 8)}</strong>
        </div>
        <div className="treasury-cash-metrics">
          <span>At cost <strong>{formatCurrency(fuel?.book_value_quote ?? 0)}</strong></span>
          <span>Fees <strong className={signedToneClass(fees, "")}>{formatSignedCurrency(fees, 4)}</strong></span>
        </div>
      </div>
      {cashShortfall > 0 ? (
        <p className="treasury-spot-order-lock">Reserve Shortfall: {formatCurrency(cashShortfall)}</p>
      ) : null}
      {fuel && fuel.untracked_fees_bnb > 0 ? (
        <p className="treasury-policy-note">Untracked fees: {formatNumber(fuel.untracked_fees_bnb, 8)} BNB</p>
      ) : null}
      {fuelShortfall ? (
        <p className="treasury-spot-order-lock">Binance Spot holds less BNB than the tracked fuel balance.</p>
      ) : null}
      <div id={breakdownId} className="treasury-cash-commitments-content" hidden={!showAssets}>
        {commitments === undefined ? (
          <span className="treasury-cash-bucket-caption">Breakdown unavailable.</span>
        ) : commitments.length === 0 ? (
          <span className="treasury-cash-bucket-caption">No cash reserved for Bargains.</span>
        ) : (
          <dl className="treasury-cash-commitments-list" aria-label="Cash reserved by asset">
            {commitments.map(({ asset_symbol, reserved_quote }) => (
              <div key={asset_symbol}>
                <dt>{asset_symbol}</dt>
                <dd>{formatCurrency(reserved_quote)}</dd>
              </div>
            ))}
          </dl>
        )}
      </div>
    </div>
  );
}

type HoldingCardProps = {
  holding: PortfolioHolding;
  exchange: PortfolioExchange | null;
  summary: PortfolioSummary;
  focusRequest?: number;
  onReserveCollapse?: () => void;
  onPortfolioUpdated: (response: CreatePortfolioTransactionResponse | UpdatePortfolioPolicyResponse | UpdateCashPolicyResponse) => void;
  onReload: () => Promise<void>;
};

function UsdtReserveCard({
  holding,
  exchange,
  summary,
  focusRequest = 0,
  onReserveCollapse,
  onPortfolioUpdated,
  onReload,
}: HoldingCardProps): JSX.Element {
  const [expanded, setExpanded] = useState(false);
  const cardRef = useRef<HTMLElement>(null);
  const refreshKey = [
    holding.quantity,
    holding.invested_capital,
    summary.open_swing_count,
    summary.realized_bargain_cash_gain,
  ].join(":");

  useEffect(() => {
    if (focusRequest <= 0) return;
    setExpanded(true);
    const frame = window.requestAnimationFrame(() => {
      const card = cardRef.current;
      if (!card) return;
      card.querySelector<HTMLButtonElement>("button")?.focus({preventScroll:true});
      const behavior = window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth";
      if (card.closest(".workspace-view")) {
        card.scrollIntoView({ block: "start", behavior });
        return;
      }
      const navigationBottom = document.querySelector<HTMLElement>(".top-nav")
        ?.getBoundingClientRect().bottom ?? 0;
      const targetTop = window.scrollY + card.getBoundingClientRect().top - navigationBottom - 12;
      window.scrollTo({ top: Math.max(0, targetTop), behavior });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [focusRequest]);

  return (
    <article
      ref={cardRef}
      id="treasury-holding-usdt"
      className={`treasury-holding-card treasury-holding-card-neutral treasury-cash-card${expanded ? " treasury-holding-card-expanded" : ""}`}
    >
      <div className="treasury-holding-row">
        <button type="button" className="treasury-holding-toggle treasury-cash-toggle"
          aria-expanded={expanded} aria-controls="treasury-cash-details" onClick={() => {
            if (expanded) onReserveCollapse?.();
            setExpanded(!expanded);
          }}>
          <span className="treasury-cash-title">
            <span className="treasury-coin">Vault Reserve</span>
          </span>
          <span className="treasury-cash-quick-balances">
            <span><small>USDT Total</small><strong>{formatCurrency(holding.market_value)}</strong></span>
            <span><small>BNB Fuel</small><strong>{formatNumber(summary.spot_fee_fuel?.quantity_bnb ?? 0, 8)}</strong></span>
            <span>
              <small>Spendable</small>
              <strong className={signedToneClass(summary.vault_reserve_spendable, "")}>
                {formatCurrency(summary.vault_reserve_spendable)}
              </strong>
            </span>
            <span>
              <small>Bargain Cash PnL</small>
              <strong className={signedToneClass(summary.realized_bargain_cash_gain, "")}>
                {formatSignedCurrency(summary.realized_bargain_cash_gain)}
              </strong>
            </span>
          </span>
          <span className="treasury-holding-chevron" aria-hidden="true" />
        </button>
      </div>
      <div id="treasury-cash-details" className="treasury-asset-controls" hidden={!expanded}>
        <TreasuryCashBreakdown summary={summary} exchange={exchange} />
        <TreasuryCashActions holding={holding} summary={summary} exchange={exchange}
          onPortfolioUpdated={onPortfolioUpdated} onReload={onReload} />
        {expanded ? (
          <AssetLedger holding={holding} summary={summary} refreshKey={refreshKey}
            onPortfolioUpdated={onPortfolioUpdated} onReload={onReload} />
        ) : null}
      </div>
    </article>
  );
}

function HoldingCard({
  holding,
  exchange,
  summary, onActivity,
  onPortfolioUpdated,
  onReload,
}: HoldingCardProps & { onActivity: (symbol:string, button:HTMLButtonElement) => void }): JSX.Element {
  const desk=useDesk();
  const selected=desk?.map && desk.asset===holding.asset_symbol;
  const views = useViews();
  const [expanded, setExpanded] = useState(() => !!views.current.assets?.expanded.has(holding.asset_symbol));
  const executionEnabled = exchange?.spot_execution_enabled === true;
  const tradingState = holding.spot_trading_state;
  const tradingBadge = tradingState === "unlocked" && holding.trading_objective === "accumulate_asset"
    ? {
        icon: "\u{1FA99}",
        tone: "asset",
        title: `I am using Bargains to accumulate more ${holding.asset_symbol}.`,
      }
    : tradingState === "unlocked" && holding.trading_objective === "accumulate_cash"
      ? {
          icon: "\u{1F4B5}",
          tone: "cash",
          title: "I am using Bargains to accumulate more USDT.",
        }
      : {
          icon: "\u{1F512}",
          tone: "locked",
          title: !executionEnabled
            ? "My automatic Bargains are disabled."
            : holding.is_dry_powder
              ? "Vault Reserve is not managed by an asset trading policy."
              : holding.trading_objective === null
                ? "Choose a Trading Objective before I can bargain with this asset."
                : "I keep the full holding protected by policy.",
        };

  return (
    <article
      id={`treasury-holding-${holding.asset_symbol.toLowerCase()}`}
      data-selected={selected}
      className={`${holdingToneClass(holding.total_gain)}${expanded ? " treasury-holding-card-expanded" : ""}`}
    >
      <div className="treasury-holding-row">
        <button
          type="button"
          className="treasury-holding-toggle"
          aria-expanded={expanded}
          onClick={() => {
            const assets = views.current.assets;
            if (expanded) assets?.expanded.delete(holding.asset_symbol);
            else assets?.expanded.add(holding.asset_symbol);
            setExpanded(!expanded);
          }}
        >
          <span className="treasury-holding-head">
            <span className="treasury-coin-line">
              <span className="treasury-coin">{holding.asset_symbol}</span>
              {selected && <small className="on-map">On Map</small>}
              <span
                className={`treasury-trading-state treasury-trading-state-${tradingBadge.tone}`}
                title={tradingBadge.title}
                role="img"
                aria-label={tradingBadge.title}
              >
                {tradingBadge.icon}
              </span>
            </span>
            <span className="treasury-share">{formatPercent(holding.allocation_pct)}</span>
            {holding.rolling_24h_change_pct === null ? null : (
              <span
                className={signedToneClass(
                  holding.rolling_24h_change_pct,
                  "treasury-rolling-change",
                )}
                title="Rolling 24-hour price change used by Spot signals"
              >
                {formatSignedPercent(holding.rolling_24h_change_pct)}
              </span>
            )}
          </span>
          <span className="treasury-holding-lines">
            <span>
              <span>Stack</span>
              <strong
                className="treasury-holding-stack"
                title={`${formatNumber(holding.quantity, 8)} / ${holding.target_quantity === null
                  ? "—"
                  : formatNumber(holding.target_quantity, 8)}`}
              >
                {formatStackQuantity(holding.quantity, holding.asset_symbol)}/<wbr />{holding.target_quantity === null
                  ? "—"
                  : formatStackQuantity(holding.target_quantity, holding.asset_symbol)}
              </strong>
            </span>
            <span>
              <span>{holding.is_dry_powder ? "Entry Cost" : "Effective Cost"}</span>
              <strong>
                {holding.is_dry_powder
                  ? formatCurrency(holding.average_cost, 6)
                  : typeof holding.effective_entry_cost === "number" ? formatCurrency(holding.effective_entry_cost, 6) : "—"}
              </strong>
            </span>
            <span>
              <span>Market Price</span>
              <strong>{formatCurrency(holding.market_price, 6)}</strong>
            </span>
            <span>
              <span>Treasure Value</span>
              <strong>{formatCurrency(holding.market_value)}</strong>
            </span>
            <span>
              <span>Open Bargains</span>
              {holding.is_dry_powder ? (
                <strong>—</strong>
              ) : (
                <strong className="treasury-open-bargains-summary">
                  <span className="treasury-open-bargain-count">
                    {formatNumber(holding.open_bargain_count, 0)}
                  </span>
                  <span className="treasury-open-bargain-separator" aria-hidden="true">·</span>
                  <span className={signedToneClass(holding.open_bargain_pnl, "treasury-open-bargain-pnl")}>
                    {formatSignedCurrency(holding.open_bargain_pnl)}
                  </span>
                </strong>
              )}
            </span>
            <span>
              <span>{holding.is_dry_powder ? "Accumulated Cash" : "Total Gain"}</span>
              {holding.is_dry_powder ? (
                <strong className={signedToneClass(summary.realized_bargain_cash_gain, "treasury-inline-value")}>
                  {formatSignedCurrency(summary.realized_bargain_cash_gain)}
                </strong>
              ) : (
                <strong className={signedToneClass(holding.total_gain, "treasury-inline-value")}>
                  {formatSignedCurrency(holding.total_gain)} · {formatSignedPercent(holding.total_gain_pct)}
                </strong>
              )}
            </span>
          </span>
          <span className="treasury-holding-chevron" aria-hidden="true" />
        </button>
      </div>
      {expanded ? (
        <div className="treasury-asset-controls">
          {!holding.is_dry_powder ? <AssetGainComposition holding={holding} /> : null}
          <Link prefetch={false} href={`/chart?asset=${encodeURIComponent(holding.asset_symbol)}`}
            onClick={event => {
              if (views.current.assets && !event.defaultPrevented && !event.ctrlKey && !event.metaKey && !event.shiftKey)
                views.current.assets.returnTo = holding.asset_symbol;
            }}>View {holding.asset_symbol} on Market Map →</Link>
          {holding.recovery && <details className="asset-intel">
            <summary>
              <strong>Inventory Recovery</strong>
              <span className="intel-verdict">Gap · {formatNumber(holding.recovery.gap,8)} {holding.asset_symbol} · {holding.target_quantity ? formatPercent(100*holding.recovery.gap/holding.target_quantity):"—"}</span>
              <span className="treasury-asset-panel-chevron" aria-hidden="true" />
            </summary>
            <div className="intel-grid"><section>
              <p>Target <b>{formatNumber(holding.target_quantity,8)}</b></p>
              <p>Repaired by Bargains <b>{formatNumber(holding.recovery.trades,8)}</b></p>
              <p>Repaired by Accumulation <b>{formatNumber(holding.recovery.accumulation,8)}</b></p>
            </section></div>
          </details>}
          {!holding.is_dry_powder ? (
            <AssetIntelligence
              asset={holding.asset_symbol}
              reading={holding.intelligence}
              sellable={holding.strategy_sellable_quantity}
              enabled={executionEnabled}
            />
          ) : null}
          <button type="button" className="asset-activity-open treasury-asset-panel-toggle"
            onClick={e => onActivity(holding.asset_symbol, e.currentTarget)}>
            <span>{holding.asset_symbol} Bargains</span>
            <span>{holding.open_bargain_count} open</span>
            <span aria-hidden="true">›</span>
          </button>
          {holding.is_dry_powder ? (
            <CashPolicyPanel
              summary={summary}
              onUpdated={onPortfolioUpdated}
            />
          ) : executionEnabled ? (
            <AssetPolicyPanel holding={holding} onUpdated={onPortfolioUpdated} />
          ) : null}
          <CustodyPanel
            holding={holding}
            onPortfolioUpdated={onPortfolioUpdated}
          />
          {!holding.is_dry_powder && executionEnabled ? (
            <SpotOrderPanel holding={holding} exchange={exchange} summary={summary} onExecuted={onReload} />
          ) : null}
        </div>
      ) : null}
    </article>
  );
}

const AssetCard = memo(HoldingCard);
const ReserveCard = memo(UsdtReserveCard);
const VaultTimeline = memo(VaultTrend);
const BargainTimeline = memo(BargainTrend);

export default function TreasuryPanel({ showingAsset = false, onPortfolio }: {
  showingAsset?: boolean; onPortfolio?: (portfolio: PortfolioPayload) => void;
}): JSX.Element {
  const visible = usePanelActive();
  const active = visible || showingAsset;
  const desk=useDesk();
  const views = useViews();
  const [holdingSearch,setHoldingSearch]=useState(views.current.assets?.search ?? "");
  const [order,setOrder]=useState<AssetOrder>(views.current.assets?.order ?? "market_value");
  useEffect(() => {
    const previous = views.current.assets;
    views.current.assets = {search:holdingSearch,order,expanded:previous?.expanded ?? new Set(),returnTo:previous?.returnTo};
  }, [views,holdingSearch,order]);
  const { ask, dialog } = useConfirmation();
  const [portfolio, setPortfolio] = useState<PortfolioPayload | null>(null);
  const refreshRequest = useRef<AbortController | null>(null);
  const updatePortfolio = useCallback<HoldingCardProps["onPortfolioUpdated"]>((response) => {
    refreshRequest.current?.abort();
    refreshRequest.current = null;
    setLoading(false);
    setPortfolio(mergePortfolioPayload(response.portfolio, response.warnings));
  }, []);
  useEffect(() => { if (portfolio) onPortfolio?.(portfolio); }, [portfolio, onPortfolio]);
  const [loading, setLoading] = useState<boolean>(true);
  const [saving, setSaving] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [form, setForm] = useState<TreasureIntakeFormState>(EMPTY_INTAKE_FORM);
  const [formExpanded, setFormExpanded] = useState<boolean>(false);
  const [intakeMode, setIntakeMode] = useState<TreasureIntakeMode>("bring_in");
  const [buyAssetSymbol, setBuyAssetSymbol] = useState<string>("");
  const [bargainsExpanded, setBargainsExpanded] = useState(views.current.overviewOpen ?? false);
  const [activity, setActivity] = useState<string | null>(null);
  useEffect(() => {
    const sync = () => {
      const match = /^#activity\/([^/]+)$/.exec(location.hash);
      try { setActivity(match ? decodeURIComponent(match[1]) : null); }
      catch { setActivity(null); }
    };
    sync();
    window.addEventListener("popstate", sync);
    return () => window.removeEventListener("popstate", sync);
  }, []);
  const openActivity = useCallback((symbol:string, button:HTMLButtonElement) => {
    views.current.activityOrigin = {symbol,top:button.getBoundingClientRect().top};
    history.pushState({fromAsset:true}, "", `#activity/${encodeURIComponent(symbol)}`);
    setActivity(symbol);
  }, [views]);
  function backToAsset() {
    if (location.hash.startsWith("#activity/") && history.state?.fromAsset) history.back();
    else {
      if (location.hash.startsWith("#activity/")) history.replaceState(null,"",location.pathname + location.search);
      setActivity(null);
    }
  }
  const hasPortfolio = !!portfolio;
  useEffect(() => {
    if (!hasPortfolio || !active || activity || !views.current.assets?.returnTo) return;
    const assets = views.current.assets;
    const card = document.getElementById(`treasury-holding-${assets.returnTo!.toLowerCase()}`);
    if (!card?.offsetWidth) return;
    assets.returnTo = undefined;
    card.scrollIntoView({block:"start",behavior:"instant"});
    card.querySelector<HTMLElement>(".treasury-asset-controls a")?.focus({preventScroll:true});
  }, [active,hasPortfolio,activity,views]);
  const priceIssue = usePriceIssue(portfolio?.summary.prices_updated_at, active && hasPortfolio && !!portfolio?.holdings.length);
  useEffect(() => {
    if (!active || !hasPortfolio) return;
    if (activity) {
      const detail = document.getElementById("asset-activity");
      if (detail) (detail.closest(".workspace-view") ?? window).scrollTo({top:0,behavior:"instant"});
    } else if (views.current.activityOrigin && !location.hash.startsWith("#activity/")) {
      const {symbol,top} = views.current.activityOrigin;
      const button = document.getElementById(`treasury-holding-${symbol.toLowerCase()}`)?.querySelector<HTMLButtonElement>(".asset-activity-open");
      if (button) {
        const pane = button.closest(".workspace-view");
        const bounds = pane?.getBoundingClientRect();
        const target = Math.max(bounds?.top ?? 72, Math.min(top,(bounds?.bottom ?? window.innerHeight - 72) - button.offsetHeight));
        (pane ?? window).scrollBy({top:button.getBoundingClientRect().top-target,behavior:"instant"});
        button.focus({preventScroll:true});
      }
      delete views.current.activityOrigin;
    }
  }, [active,hasPortfolio,activity,views]);
  const [reserveFocusRequest, setReserveFocusRequest] = useState<number>(0);
  const [showReserve, setShowReserve] = useState(false);
  function reviewReserve() {
    if (activity) {
      if (location.hash.startsWith("#activity/")) history.replaceState(null, "", location.pathname + location.search);
      setActivity(null);
    }
    setShowReserve(true);
    setReserveFocusRequest(current => current + 1);
  }
  const initialLoadSettled = useRef<boolean>(false);
  const hasConfirmedData = useRef(false);
  const backgroundFailureCount = useRef<number>(0);

  const loadPortfolio = useCallback(async (background = false): Promise<void> => {
    if (background && refreshRequest.current) return;
    refreshRequest.current?.abort();
    const request = new AbortController();
    refreshRequest.current = request;
    if (!background) {
      setLoading(true);
    }
    const retryDelays = background
      ? BACKGROUND_TREASURY_RETRY_DELAYS_MS
      : !initialLoadSettled.current
        ? INITIAL_TREASURY_RETRY_DELAYS_MS
        : [];
    try {
      for (let attempt = 0; ; attempt += 1) {
        try {
          const payload = await fetchApi<PortfolioPayload>("/api/portfolio", {signal: request.signal});
          if (request.signal.aborted) return;
          hasConfirmedData.current = true;
          setPortfolio(payload);
          backgroundFailureCount.current = 0;
          setError(null);
          break;
        } catch (loadError) {
          if (request.signal.aborted) return;
          const retryDelay = retryDelays[attempt];
          if (retryDelay === undefined || !isRetryablePortfolioLoad(loadError)) {
            throw loadError;
          }
          await waitForRetry(retryDelay);
          if (request.signal.aborted) return;
        }
      }
    } catch (loadError) {
      if (background && initialLoadSettled.current && hasConfirmedData.current) {
        backgroundFailureCount.current += 1;
        if (backgroundFailureCount.current >= 2) {
          setError(
            "I cannot refresh my count right now. The last confirmed Treasury figures remain on display."
          );
        }
      } else {
        setError(portfolioLoadErrorMessage(loadError));
      }
    } finally {
      if (!request.signal.aborted) {
        initialLoadSettled.current = true;
        refreshRequest.current = null;
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadPortfolio(initialLoadSettled.current);
    const refreshTimer = window.setInterval(() => {
      void loadPortfolio(true);
    }, TREASURY_REFRESH_MS);
    return () => {
      window.clearInterval(refreshTimer);
      refreshRequest.current?.abort();
      refreshRequest.current = null;
    };
  }, [loadPortfolio]);

  async function submitTransaction(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (saving || !await ask(custodyDecision("deposit", form.asset_symbol, form.quantity,
      form.custody_location, form.price, form.quote_symbol, form.fee_amount, form.fee_asset))) return;
    setSaving(true);
    setError(null);
    try {
      const response = await fetchApi<CreatePortfolioTransactionResponse>("/api/portfolio/transactions", {
        method: "POST",
        body: {
          tx_type: "deposit",
          asset_symbol: form.asset_symbol,
          quantity: asNumber(form.quantity),
          price: asNumber(form.price),
          quote_symbol: form.quote_symbol,
          fee_amount: asNumber(form.fee_amount),
          fee_asset: form.fee_asset,
          executed_at: form.executed_at,
          note: form.note,
          custody_location: form.custody_location,
        },
      });
      updatePortfolio(response);
      setForm(EMPTY_INTAKE_FORM);
      setFormExpanded(false);
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : "Could not add treasure.");
    } finally {
      setSaving(false);
    }
  }

  const entries = portfolio?.spot_entries;
  const paused = entries?.paused === true;
  const [changingEntries, setChangingEntries] = useState(false);
  const [confirmedRevision, setConfirmedRevision] = useState<number | null>(null);
  useEffect(() => {
    if (confirmedRevision === null) return;
    const timer = window.setTimeout(() => setConfirmedRevision(null), 6000);
    return () => window.clearTimeout(timer);
  }, [confirmedRevision]);
  const [entryError, setEntryError] = useState<string | null>(null);
  const canChangeEntries = !error && portfolio?.exchange?.spot_execution_enabled === true
    && typeof entries?.paused === "boolean" && Number.isSafeInteger(entries.revision) && entries.revision >= 0;
  const {ask: confirmEntries, dialog: entriesDialog} = useConfirmation(`${canChangeEntries}:${entries?.revision}:${paused}`);
  const entryLabel = paused ? "Open the Treasury" : "Close the Treasury";
  async function changeEntries() {
    if (!canChangeEntries || !entries || changingEntries) return;
    const accepted = await confirmEntries({
      title: entryLabel, action: entryLabel, danger: !paused, expiresAt: Date.now() + 60000,
      message: paused
        ? "I'll look for new Bargains and accumulate assets again, Sir. I may place real Spot orders as soon as the market meets our terms."
        : "I'll stop making new Bargains and accumulating assets, Sir. I'll keep watching outstanding Bargains and buy them back when the time is right. You can still trade manually."
    });
    if (!accepted) return;
    setChangingEntries(true);
    setConfirmedRevision(null);
    setEntryError(null);
    try {
      const queued = await fetchApi<TreasuryReceipt>("/api/control/spot-entries", {
        method:"POST", signal:AbortSignal.timeout(15000),
        body:{paused:!paused, revision:entries.revision, confirmation:"CONFIRM_SPOT_ENTRIES"}
      });
      if (!queued.command_id || queued.action !== "spot_entries") throw new Error();
      const receipt = await waitForControlCommand(queued.command_id);
      if (receipt.status === "failed") setEntryError(receipt.message || "I couldn't apply your Treasury instruction.");
      else if (!spotEntriesMatch(receipt, !paused, entries.revision)) throw new Error();
      else setConfirmedRevision(entries.revision + 1);
    } catch {
      setEntryError("I couldn't confirm your Treasury instruction. Check the Ledger before trying again.");
    } finally {
      await loadPortfolio();
      setChangingEntries(false);
    }
  }

  const contract = <>
    <Parchment<TreasuryRules> scope="treasury">{treasuryClauses}</Parchment>
    <PanelTools area="treasury">
      <IconButton label={entryLabel} disabled={!canChangeEntries || changingEntries} aria-haspopup="dialog"
        className={paused ? "reopen-action" : "floor-action"} onClick={() => void changeEntries()}>
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round">
          <rect x="3" y="3" width="18" height="18" rx="3" />
          {paused ? <path d="M12 7v10M7 12h10" /> : <>
            <circle cx="12" cy="12" r="5" />
            <path d="M12 12V7m0 5 4.33 2.5M12 12l-4.33 2.5M3 8h1.5M3 16h1.5" />
          </>}
        </svg>
      </IconButton>
    </PanelTools>
  </>;
  if (!portfolio) {
    return (
      <>
        {contract}
        <section className="panel page-shell treasury-page-shell" aria-busy={loading}>
          <PanelMessage className={error ? "dialog-scrooge dialog-scrooge-error" : "dialog-scrooge"} role="status">
            {error ? "I couldn't count the vault. I'll keep trying." : "I'm checking the vault against my books."}
          </PanelMessage>
          <div className="treasury-summary-grid">
            {["Total Treasure", "Total Gain", "Vault Reserve", "Bargains"].map(label => (
              <div key={label} className="treasury-summary-card">
                <span className="treasury-summary-label">{label}</span>
                <strong>&mdash;</strong>
              </div>
            ))}
          </div>
          {error ? (
            <button type="button" className="dialog-user-btn" disabled={loading} onClick={() => void loadPortfolio()}>
              Try Again
            </button>
          ) : null}
        </section>
      </>
    );
  }

  const summary = portfolio.summary;
  const exchange = portfolio?.exchange ?? null;
  const spotExecutionEnabled = exchange?.spot_execution_enabled === true;
  const activeIntakeMode: TreasureIntakeMode = spotExecutionEnabled ? intakeMode : "bring_in";
  const holdings = [...(portfolio?.holdings ?? [])].sort((left, right) => {
    const allocationDifference = (right.allocation_pct ?? -1) - (left.allocation_pct ?? -1);
    return allocationDifference || left.asset_symbol.localeCompare(right.asset_symbol);
  });
  const reserveHolding = holdings.find(isUsdtReserve);
  const activityHolding = holdings.find(h => h.asset_symbol === activity && h !== reserveHolding);
  const displayedHoldings = reserveHolding
    ? [reserveHolding, ...holdings.filter((holding) => holding !== reserveHolding)]
    : holdings;
  if (desk) displayedHoldings.sort((a,b)=>{
    if (a===reserveHolding) return -1;
    if (b===reserveHolding) return 1;
    const score=(h:PortfolioHolding)=>order==="target_delta_pct"?-(h[order]??Infinity):h[order]??-Infinity;
    return score(b)-score(a);
  });
  const matches=(symbol:string)=>(showReserve && symbol === reserveHolding?.asset_symbol) ||
    symbol.toUpperCase().includes(holdingSearch.trim().toUpperCase());
  const timeline = portfolio?.timeline ?? [];
  const managedCoinCount = holdings.filter(
    (holding) => !holding.is_dry_powder && holding.quantity > 0
  ).length;
  const totalValue = summary.total_value;
  const fuel = summary?.spot_fee_fuel;
  const { total: reserveWithFuel, allocationPct: reserveAllocationPct, fuelValue, cashShortfall, fuelShortfall } =
    vaultReserve(summary, exchange);
  const reserveIssues = [
    cashShortfall > 0 && `I'm short ${formatCurrency(cashShortfall)} for open Bargains.`,
    fuelShortfall && "Binance holds less BNB than my fuel records show."
  ].filter(Boolean).join(" ");
  const assetAllocationPct = totalValue > 0 ? (summary.assets_at_market / totalValue) * 100 : 0;
  const allocation = spotAllocation(holdings, reserveAllocationPct);
  const holdingsWithFees = summary?.holdings_pnl == null ? null : summary.holdings_pnl - trackedFeeCost(fuel);
  return (
    <>
      {contract}
      <section className="panel page-shell treasury-page-shell" data-activity={!!activity}>
        {dialog}
        {entriesDialog}
        <PanelFeedback>
        {!changingEntries && paused && !visible && confirmedRevision === entries?.revision &&
          <PanelMessage role="status" className="dialog-scrooge">I’ve paused new Bargains and automatic accumulation. I’ll keep watching for buybacks.</PanelMessage>}
        {!changingEntries && !paused && confirmedRevision !== null && confirmedRevision === entries?.revision &&
          <PanelMessage role="status" className="dialog-scrooge">I’ve reopened the Treasury. New Bargains and automatic accumulation are enabled again.</PanelMessage>}
        {changingEntries && <PanelMessage role="status" className="dialog-scrooge">I’m checking your Treasury instruction.</PanelMessage>}
        {entryError && <PanelMessage role="alert" className="dialog-scrooge dialog-scrooge-error">
          {entryError} <Link href="/logs">Ledger</Link>{" "}
          <button type="button" className="treasury-reserve-link" onClick={() => setEntryError(null)}>Dismiss</button>
        </PanelMessage>}
        </PanelFeedback>
        {paused && <PanelMessage role="status" className="dialog-scrooge treasury-mode-banner">
          I’ve paused new Bargains and automatic accumulation.{" "}
          {canChangeEntries && <button type="button" className="treasury-reserve-link" disabled={changingEntries}
            onClick={() => void changeEntries()}>Open the Treasury</button>}
        </PanelMessage>}
        {reserveIssues ? (
          <PanelMessage className="dialog-scrooge dialog-scrooge-warning treasury-mode-banner" role="alert">
            {reserveIssues} {reserveHolding ? (
              <button type="button" className="treasury-reserve-link" onClick={reviewReserve}>
                Review Vault Reserve
              </button>
            ) : null}
          </PanelMessage>
        ) : !error && portfolio.warnings.length ? (
          <PanelMessage className="dialog-scrooge dialog-scrooge-warning treasury-mode-banner">
            I found something that needs your attention. <a href="#treasury-red-flags">Review Red Flags</a>
          </PanelMessage>
        ) : !error && !(paused && spotExecutionEnabled && exchange?.is_balance_verified && !exchange.is_stale && exchange.can_trade) ? (
          <PanelMessage className="dialog-scrooge treasury-mode-banner">
            {!spotExecutionEnabled ? "I've paused Spot trading."
              : !exchange?.is_balance_verified || exchange.is_stale ? "I haven't confirmed the latest Binance balances yet."
              : !exchange.can_trade ? "I can't trade on Binance Spot right now."
              : desk ? `I'm looking after ${managedCoinCount} ${managedCoinCount===1?"asset":"assets"}. I have ${summary.open_swing_count} open ${summary.open_swing_count===1?"Bargain":"Bargains"}.`
              : "The vault is open for business. Here's my latest count."}
          </PanelMessage>
        ) : null}

        {error && <PanelMessage className="dialog-scrooge dialog-scrooge-error">{error}</PanelMessage>}
        {priceIssue && <span role="status" className="quote-warning">{priceIssue === "stale" ? "Valued at last known prices" : "Prices unverified"}</span>}
        {activity && <div className="bargain-detail" id="asset-activity">
          <DetailHeader title={`${activity} Bargains`} parent="Assets" onBack={backToAsset} />
          {activityHolding ? <AssetLedger key={activity} standalone holding={activityHolding} summary={summary}
            refreshKey={[activityHolding.quantity, activityHolding.invested_capital, activityHolding.binance_quantity,
              activityHolding.cold_storage_quantity, activityHolding.unassigned_quantity, activityHolding.trading_objective,
              activityHolding.open_bargain_count, activityHolding.open_bargain_pnl].join(":")}
            onPortfolioUpdated={updatePortfolio} onReload={loadPortfolio} />
            : <p role="status">I couldn&apos;t find that asset in the Treasury.</p>}
        </div>}
        <section className="treasury-overview" aria-busy={loading}>

          <div className="treasury-summary-grid">
            <SummaryFlipCard
              hero
              frontLabel="Show Total Treasure"
              backLabel="Show Total Treasure breakdown"
              front={<>
                <span className="treasury-summary-label">Total Treasure<FlipCue /></span>
                <strong className="vault-value treasury-total-value">
                  <span
                    className="treasury-total-dollar"
                    aria-hidden="true"
                  >
                    $
                  </span>
                  <span>{formatNumber(summary.total_value)}</span>
                </strong>
                {typeof summary?.total_value_day_change === "number" ? (
                  <span className="treasury-total-change">
                    <span
                      className={signedToneClass(
                        summary.total_value_day_change,
                        "treasury-total-change-value"
                      )}
                    >
                      {formatSignedCurrency(summary.total_value_day_change)}
                    </span>
                    <span className="treasury-total-change-separator" aria-hidden="true">·</span>
                    <span
                      className={signedToneClass(
                        summary.total_value_day_change_pct,
                        "treasury-total-change-pct"
                      )}
                    >
                      {formatSignedPercent(summary.total_value_day_change_pct)}
                    </span>
                  </span>
                ) : null}
                <span className="treasury-summary-card-footer treasury-total-invested">
                  <small>Invested Capital</small>
                  <strong>
                    <span className="vault-dollar" aria-hidden="true">$</span>{" "}
                    {formatNumber(summary.invested_capital)}
                  </strong>
                </span>
              </>}
              back={<>
                <span className="treasury-summary-label">Treasure Composition<FlipCue /></span>
                <span className="treasury-summary-breakdown treasury-composition-values">
                  <span><small>Assets if sold now</small><strong>{formatCurrency(summary.assets_at_market)}</strong></span>
                  <span><small>Vault Reserve</small><strong>{formatCurrency(reserveWithFuel)}</strong></span>
                </span>
                <span className="treasury-summary-card-footer treasury-composition-share">
                  <span>
                    <strong>{formatPercent(assetAllocationPct)}</strong>
                    <small>in {managedCoinCount} {managedCoinCount === 1 ? "coin" : "coins"}</small>
                  </span>
                  <span>
                    <strong>{formatPercent(reserveAllocationPct)}</strong>
                    <small>in Vault Reserve</small>
                  </span>
                </span>
              </>}
            />
            <SummaryFlipCard
              frontLabel="Show Total Gain"
              backLabel="Show Total Gain breakdown"
              front={<>
                <span className="treasury-summary-label">Total Gain<FlipCue /></span>
                <strong className={signedToneClass(summary?.total_gain, "treasury-gain-total")}>
                  {formatSignedCurrency(summary.total_gain)}
                </strong>
                <span className="treasury-summary-card-footer treasury-gain-rate">
                  <strong className={signedToneClass(summary?.total_gain_pct, "")}>
                    {formatSignedPercent(summary.total_gain_pct)}
                  </strong>
                  <small>of invested capital</small>
                </span>
              </>}
              back={<>
                <span className="treasury-summary-label">Gain Composition<FlipCue /></span>
                <span className="treasury-summary-breakdown treasury-summary-gain-breakdown">
                  <span>
                    <small>Holdings+Fees</small>
                    <strong className={signedToneClass(holdingsWithFees, "")}>
                      {formatSignedCurrency(holdingsWithFees)}
                    </strong>
                  </span>
                  <span>
                    <small>Manual</small>
                    <strong className={signedToneClass(summary?.realized_manual_gain, "")}>
                      {formatSignedCurrency(summary.realized_manual_gain)}
                    </strong>
                  </span>
                  <span className="treasury-summary-bargains-group">
                    <span className="treasury-summary-bargains-total-row">
                      <small>Bargains</small>
                      <strong className={signedToneClass(summary?.bargains_total_gain, "")}>
                        {formatSignedCurrency(summary.bargains_total_gain)}
                      </strong>
                    </span>
                    <BargainGainComponents
                      asset={summary.closed_bargain_asset_mark}
                      cash={summary.realized_bargain_cash_gain}
                      accumulation={summary.reserve_deployment_pnl}
                      open={summary.open_bargain_pnl}
                    />
                  </span>
                </span>
              </>}
            />
            <button
              type="button"
              className="treasury-summary-card treasury-summary-card-reserve"
              aria-controls={reserveHolding ? "treasury-holding-usdt" : undefined}
              disabled={!reserveHolding}
              onClick={reviewReserve}
            >
              <span className="treasury-summary-label">Vault Reserve</span>
              <strong className="treasury-reserve-total">{formatCurrency(reserveWithFuel)}</strong>
              <span className="treasury-summary-card-footer treasury-summary-double-footer treasury-reserve-breakdown">
                <span className="treasury-reserve-cash-row">
                  <small><abbr title="Available">Avail.</abbr></small>
                  <strong>{formatCurrency(summary.vault_reserve_available)}</strong>
                </span>
                <span className="treasury-reserve-cash-row">
                  <small><abbr title="Committed">Comm.</abbr></small>
                  <strong>{formatCurrency(summary.vault_reserve_committed)}</strong>
                </span>
                <span className="treasury-reserve-fuel-column">
                  <small>Fee Fuel</small>
                  <strong>{formatCurrency(fuelValue)}</strong>
                </span>
              </span>
            </button>
            <button
              type="button"
              className={`treasury-summary-card treasury-summary-card-swings${bargainsExpanded ? " treasury-summary-card-swings-expanded" : ""}`}
              aria-expanded={bargainsExpanded}
              aria-controls="treasury-bargain-ledger"
              onClick={() => {
                views.current.overviewOpen = !bargainsExpanded;
                setBargainsExpanded(!bargainsExpanded);
              }}
            >
              <span className="treasury-summary-label">Bargains</span>
              <span className="treasury-bargain-counts">
                <span className="treasury-bargain-count-row">
                  <strong className="treasury-bargain-count-open">{formatNumber(summary.open_swing_count, 0)}</strong>
                  <small>open</small>
                  <small
                    className={signedToneClass(
                      summary?.open_swing_count_day_change,
                      "treasury-bargain-count-change"
                    )}
                    title="Open Bargains change since midnight"
                  >
                    {formatSignedCount(summary?.open_swing_count_day_change)}
                  </small>
                </span>
                <span className="treasury-summary-card-footer treasury-summary-double-footer treasury-bargain-count-footer">
                  <span className="treasury-bargain-count-row">
                    <strong>{formatNumber(summary.closed_swing_count, 0)}</strong>
                    <small>closed</small>
                    <small
                      className={signedToneClass(
                        summary?.closed_swing_count_day_change,
                        "treasury-bargain-count-change"
                      )}
                      title="Closed Bargains change since midnight"
                    >
                      {formatSignedCount(summary?.closed_swing_count_day_change)}
                    </small>
                  </span>
                  <span className="treasury-bargain-count-row">
                    <strong>{formatNumber(summary.total_swing_count, 0)}</strong>
                    <small>total</small>
                    <small
                      className={signedToneClass(
                        summary?.total_swing_count_day_change,
                        "treasury-bargain-count-change"
                      )}
                      title="Total Bargains change since midnight"
                    >
                      {formatSignedCount(summary?.total_swing_count_day_change)}
                    </small>
                  </span>
                </span>
              </span>
              <span className="treasury-summary-card-chevron" aria-hidden="true" />
            </button>
          </div>

          {bargainsExpanded && <PortfolioBargainLedger
              refreshKey={[
                summary?.open_swing_count ?? 0,
                summary?.closed_swing_count ?? 0,
                summary?.prices_updated_at ?? "",
                ...holdings.map((holding) => (
                  `${holding.asset_symbol}:${holding.quote_symbol}:${holding.trading_objective ?? ""}`
                )),
              ].join(":")}
              summary={summary!}
              onBargainClosed={() => loadPortfolio()}
            />}

          <div className="treasury-visibility-grid">
            <article className="treasury-insight-card treasury-allocation-card">
              <header className="treasury-insight-head">
                <h2>Treasury Map</h2>
                <small title="Inventory shortfall as a share of priced Target value">Recovery gap {financialText(summary.recovery_pct,"%",false,4,true)}</small>
              </header>
              {allocation.segments.length ? <div className="treasury-allocation-content">
                <div className="treasury-allocation-donut">
                  <svg viewBox="0 0 100 100" aria-hidden="true" fill="none" strokeWidth="12">
                    {allocation.segments.map(s => (
                      <circle key={s.label} cx="50" cy="50" r="43" pathLength="100" transform="rotate(-90 50 50)"
                        stroke={s.color} strokeDasharray={`${s.length} 100`} strokeDashoffset={-s.start}/>
                    ))}
                  </svg>
                  <div>
                    {allocation.count ? <><strong>{allocation.count}</strong>
                      <span>{allocation.count === 1 ? "asset" : "assets"}</span></> : <span>Reserve only</span>}
                  </div>
                </div>
                <ol className="treasury-allocation-legend">
                  {allocation.segments.map(s => (
                    <li key={s.label}>
                      <i style={{ backgroundColor: s.color }} aria-hidden="true"/>
                      <strong>{s.label}</strong>
                      <span>{s.pct < 0.1 ? "<0.1%" : s.pct > 99.9 && allocation.segments.length > 1
                        ? ">99.9%" : `${Number(s.pct.toFixed(1))}%`}</span>
                    </li>
                  ))}
                </ol>
              </div> : <p className="treasury-allocation-empty">No allocation to display.</p>}
            </article>

            <article className="treasury-insight-card treasury-timeline-card">
              <header className="treasury-insight-head">
                <h2>Treasury Timeline</h2>
                <small>UTC</small>
              </header>
              <div className="treasury-timeline-grid">
                <VaultTimeline timeline={timeline} />
                <BargainTimeline flow={portfolio?.bargain_flow} />
              </div>
            </article>
          </div>

        </section>

        {desk ? <div className="desk-tools treasury-role-divider daily-second">
          <h2>Assets</h2>
          <input className="desk-search" aria-label="Search holdings" type="search" placeholder="Find an asset" value={holdingSearch} onChange={e=>{setShowReserve(false);setHoldingSearch(e.target.value);}}/>
          <select aria-label="Sort holdings" value={order} onChange={e=>setOrder(e.target.value as typeof order)}>
            <option value="market_value">Market value ↓</option><option value="total_gain">Total gain ↓</option>
            <option value="open_bargain_count">Open Bargains ↓</option><option value="target_delta_pct">Target gap first</option>
          </select>
          <a href="/logs">Ledger →</a>
        </div> : <h2 className="treasury-role-divider daily-second">Assets</h2>}
        {!activity && <AssetMovement holdings={holdings} />}
        {!activity && desk && !displayedHoldings.some(h=>matches(h.asset_symbol)) && holdings.length>0 && <p>No matching holdings.</p>}

        <section className="section-block treasury-holdings-section">
          {formExpanded ? (
            <div className="treasury-intake-panel">
              {spotExecutionEnabled ? (
                <div className="treasury-intake-modes" aria-label="Add Treasure method">
                  <button
                    type="button"
                    className={activeIntakeMode === "bring_in" ? "treasury-intake-mode-active" : undefined}
                    aria-pressed={activeIntakeMode === "bring_in"}
                    onClick={() => {
                      setIntakeMode("bring_in");
                      setError(null);
                    }}
                  >
                    Bring Into Vault
                  </button>
                  <button
                    type="button"
                    className={activeIntakeMode === "buy_binance" ? "treasury-intake-mode-active" : undefined}
                    aria-pressed={activeIntakeMode === "buy_binance"}
                    onClick={() => {
                      setIntakeMode("buy_binance");
                      setError(null);
                    }}
                  >
                    Buy on Binance
                  </button>
                </div>
              ) : null}

              {activeIntakeMode === "bring_in" ? (
                <form className="treasury-form" onSubmit={(event) => void submitTransaction(event)}>
                  <p className="treasury-intake-copy">
                    Bring a new treasure under my care and place it in its first custody location.
                  </p>
                  <label className="dialog-user-field">
                    Coin
                    <input
                      type="text"
                      value={form.asset_symbol}
                      placeholder="BTC"
                      autoCapitalize="characters"
                      onChange={(event) => setForm((current) => ({ ...current, asset_symbol: event.target.value.toUpperCase() }))}
                      required
                    />
                  </label>
                  <label className="dialog-user-field">
                    Custody
                    <select
                      value={form.custody_location}
                      onChange={(event) => setForm((current) => ({
                        ...current,
                        custody_location: event.target.value as CustodyLocation,
                      }))}
                    >
                      {CUSTODY_LOCATIONS.map((location) => (
                        <option key={location} value={location}>{CUSTODY_LABELS[location]}</option>
                      ))}
                    </select>
                  </label>
                  <label className="dialog-user-field">
                    Stack
                    <input
                      type="number"
                      value={form.quantity}
                      placeholder="0.25"
                      min="0"
                      step="any"
                      onChange={(event) => setForm((current) => ({ ...current, quantity: event.target.value }))}
                      required
                    />
                  </label>
                  <label className="dialog-user-field">
                    Entry Cost
                    <input
                      type="number"
                      value={form.price}
                      placeholder="65000"
                      min="0"
                      step="any"
                      onChange={(event) => setForm((current) => ({ ...current, price: event.target.value }))}
                      required={!STABLE_ASSETS.has(form.asset_symbol)}
                    />
                  </label>
                  <label className="dialog-user-field">
                    Quote
                    <input
                      type="text"
                      value={form.quote_symbol}
                      autoCapitalize="characters"
                      onChange={(event) => {
                        const quote = event.target.value.toUpperCase();
                        setForm((current) => ({ ...current, quote_symbol: quote, fee_asset: current.fee_asset || quote }));
                      }}
                      required
                    />
                  </label>
                  <label className="dialog-user-field">
                    Fee
                    <input
                      type="number"
                      value={form.fee_amount}
                      placeholder="0"
                      min="0"
                      step="any"
                      onChange={(event) => setForm((current) => ({ ...current, fee_amount: event.target.value }))}
                    />
                  </label>
                  <label className="dialog-user-field">
                    Fee Coin
                    <input
                      type="text"
                      value={form.fee_asset}
                      autoCapitalize="characters"
                      onChange={(event) => setForm((current) => ({ ...current, fee_asset: event.target.value.toUpperCase() }))}
                    />
                  </label>
                  <label className="dialog-user-field treasury-form-wide">
                    Treasury Notes
                    <input
                      type="text"
                      value={form.note}
                      placeholder="Thesis, source, or exit thought"
                      onChange={(event) => setForm((current) => ({ ...current, note: event.target.value }))}
                    />
                  </label>
                  <button type="submit" className="dialog-user-btn treasury-submit-btn" disabled={saving}>
                    {saving ? "Adding Treasure..." : "Add Treasure"}
                  </button>
                </form>
              ) : (
                <section className="treasury-binance-intake">
                  <p className="treasury-intake-copy">
                    Buy a new treasure on Binance. It enters the vault only after Binance confirms the fill.
                  </p>
                  <label className="dialog-user-field treasury-binance-intake-coin">
                    Coin
                    <input
                      type="text"
                      value={buyAssetSymbol}
                      placeholder="BTC"
                      autoCapitalize="characters"
                      onChange={(event) => setBuyAssetSymbol(event.target.value.toUpperCase())}
                      required
                    />
                  </label>
                  <SpotOrderPanel
                    key={buyAssetSymbol}
                    assetSymbol={buyAssetSymbol}
                    quoteSymbol="USDT"
                    treasuryIntake
                    exchange={exchange}
                    summary={summary!}
                    onExecuted={async () => {
                      setBuyAssetSymbol("");
                      setFormExpanded(false);
                      setIntakeMode("bring_in");
                      await loadPortfolio();
                    }}
                  />
                </section>
              )}
            </div>
          ) : null}

          {holdings.length === 0 ? (
            <p className="trade-history-empty-sheet treasury-holdings-list">The treasury is empty. Add your first treasure.</p>
          ) : (
            <div className="treasury-holdings-grid treasury-holdings-list">
              {displayedHoldings.map((holding) => {
                const Card = holding === reserveHolding ? ReserveCard : AssetCard;
                return (
                  <div key={`${holding.asset_symbol}-${holding.quote_symbol}`} hidden={!matches(holding.asset_symbol)} style={{display:matches(holding.asset_symbol)?"contents":"none"}}>
                  <Card
                    holding={holding}
                    exchange={exchange}
                    summary={summary!}
                    focusRequest={reserveFocusRequest}
                    onActivity={openActivity}
                    onReserveCollapse={holding === reserveHolding && showReserve ? () => {
                      setShowReserve(false);
                      if (!holding.asset_symbol.includes(holdingSearch.trim().toUpperCase())) {
                        document.querySelector<HTMLInputElement>('.treasury-role-divider input')?.focus();
                      }
                    } : undefined}
                    onPortfolioUpdated={updatePortfolio}
                    onReload={loadPortfolio}
                  />
                  </div>
                );
              })}
            </div>
          )}
          <div className="treasury-add-treasure-row">
            <button
              type="button"
              className="dialog-user-btn config-action-btn config-action-btn-centered treasury-form-toggle treasury-primary-action"
              aria-expanded={formExpanded}
              onClick={() => setFormExpanded((current) => !current)}
            >
              {formExpanded ? "Close Intake" : "Add Treasure"}
            </button>
          </div>
        </section>

        {portfolio?.warnings.length ? (
          <section className="section-block" id="treasury-red-flags">
            <h2>Red Flags</h2>
            <ul className="warning-list">
              {portfolio.warnings.map((warning) => (
                <li key={warning}>{warning}</li>
              ))}
            </ul>
          </section>
        ) : null}

      </section>
    </>
  );
}
