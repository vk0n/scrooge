"use client";

import { FormEvent, useCallback, useEffect, useId, useRef, useState } from "react";

import { Parchment } from "../../components/Parchment";
import AuthGate from "../../components/AuthGate";
import { useConfirmation, type Decision } from "../../components/Confirmation";
import { fetchApi } from "../../lib/api";
import { vaultReserve } from "../../lib/vault-reserve";
import { confirmedFill, transferMatches, type TreasuryReceipt } from "../../lib/spot-receipts";
import { formatDateTimeEu } from "../../lib/datetime";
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

type PortfolioPayload = {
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

const ALLOCATION_COLORS = [
  "#d9ae45",
  "#39c997",
  "#5b9bd5",
  "#e17c58",
  "#a786d8",
  "#65b8c6",
  "#d36984",
  "#8eaa62",
  "#cc8e45",
  "#7888bd",
];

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
  return "I lost the line to the Control Plane. I will keep trying.";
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
  return new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 0,
    maximumFractionDigits,
  }).format(value);
}

function formatStackQuantity(value: number, assetSymbol: string): string {
  if (assetSymbol !== "USDT") {
    return formatNumber(value, Math.abs(value) < 1 ? 8 : 2);
  }
  if (!Number.isFinite(value)) {
    return "Awaiting Price";
  }
  return new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(value);
}

function formatCurrency(value: number | null | undefined, maximumFractionDigits = 2): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "Awaiting Price";
  }
  return `$${formatNumber(value, maximumFractionDigits)}`;
}

function formatSignedCurrency(value: number | null | undefined, maximumFractionDigits = 2): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "Awaiting Price";
  }
  const sign = value > 0 ? "+" : value < 0 ? "-" : "";
  return `${sign}$${formatNumber(Math.abs(value), maximumFractionDigits)}`;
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
    <section className="treasury-gain-composition" aria-label="Total Gain composition">
      <h3>Gain Composition</h3>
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
    </section>
  );
}

function formatSignedAssetQuantity(
  value: number | null | undefined,
  assetSymbol: string
): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "Awaiting Settlement";
  }
  const sign = value > 0 ? "+" : value < 0 ? "-" : "";
  return `${sign}${formatNumber(Math.abs(value), 8)} ${assetSymbol}`;
}

function formatPercent(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "Pending";
  }
  return `${formatNumber(value, 2)}%`;
}

function formatSignedPercent(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "Pending";
  }
  return `${value > 0 ? "+" : ""}${formatNumber(value, 2)}%`;
}

function formatSignedCount(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value) || value === 0) {
    return "0";
  }
  return `${value > 0 ? "+" : ""}${formatNumber(value, 0)}`;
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

function swingIdentity(swingId: string): string {
  const compact = swingId.replaceAll("-", "");
  return `Bargain #${compact.slice(-6).toUpperCase()}`;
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

function formatTimelineDate(value: string): string {
  const [year, month, day] = value.split("-");
  return year && month && day ? `${day}.${month}.${year}` : value;
}

const TIMELINE_MONTH_LABELS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"];

function buildTimelineCoordinates(
  timeline: PortfolioTimelinePoint[],
  valueKey: "total_value" | "strategy_vs_hodl"
) {
  const width = 600;
  const height = 150;
  const paddingX = 14;
  const paddingY = 16;
  const x = (index: number): number =>
    timeline.length === 1 ? width / 2 : paddingX + (index / (timeline.length - 1)) * (width - paddingX * 2);
  const values = timeline.map((point) => point[valueKey]).filter(isTimelineValue);
  const scaleValues = valueKey === "strategy_vs_hodl" ? [...values, 0] : values;
  const minimum = Math.min(...scaleValues);
  const maximum = Math.max(...scaleValues);
  const spread = maximum - minimum;
  const y = (value: number): number => scaleValues.length > 0 && minimum !== maximum
    ? paddingY + ((maximum - value) / spread) * (height - paddingY * 2)
    : height / 2;
  const segments: Array<Array<{ x: number; y: number; date: string; value: number }>> = [];
  const months: Array<{ date: string; label: string; start: number; end: number }> = [];
  timeline.forEach((point, index) => {
    const month = point.snapshot_date.slice(0, 7);
    const previousMonth = months.at(-1);
    if (previousMonth?.date !== month) {
      const [year, monthNumber] = month.split("-");
      const label = monthNumber === "12" ? year.slice(-2) : TIMELINE_MONTH_LABELS[Number(monthNumber) - 1];
      const start = previousMonth ? x(index) : 0;
      if (previousMonth) previousMonth.end = start;
      months.push({ date: month, label, start, end: width });
    }
    const value = point[valueKey];
    if (!isTimelineValue(value)) return;
    if (index === 0 || !isTimelineValue(timeline[index - 1][valueKey])) segments.push([]);
    segments.at(-1)?.push({
      x: x(index),
      y: y(value),
      date: point.snapshot_date,
      value,
    });
  });
  return { segments, values, months, width, guideY: valueKey === "strategy_vs_hodl" ? y(0) : height / 2 };
}

function isTimelineValue(value: number | null | undefined): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function TimelineSeries({
  title,
  timeline,
  valueKey,
  tone,
}: {
  title: string;
  timeline: PortfolioTimelinePoint[];
  valueKey: "total_value" | "strategy_vs_hodl";
  tone: "gold" | "positive" | "negative" | "neutral";
}): JSX.Element {
  const isHodl = valueKey === "strategy_vs_hodl";
  const { segments, values, months, width, guideY } = buildTimelineCoordinates(timeline, valueKey);
  const latest = timeline.at(-1)?.[valueKey];
  const formatValue = (value: number | null | undefined): string =>
    isHodl ? formatSignedCurrency(value) : formatCurrency(value);

  return (
    <div className={`treasury-timeline-series treasury-timeline-series-${tone}`}>
      <header>
        <span>{title}<FlipCue /></span>
        <strong>{formatValue(latest)}</strong>
      </header>
      <div className={`treasury-timeline-chart${isHodl ? " treasury-timeline-chart-hodl" : ""}`}>
        {values.length ? (
          <svg viewBox="0 0 600 150" role="img" aria-label={`${title} daily timeline`} preserveAspectRatio="none">
            {months.slice(1).map(({ date, start }) => (
              <line key={date} x1={start} y1="0" x2={start} y2="150" className="treasury-timeline-month-guide" />
            ))}
            <line x1="0" y1={guideY} x2="600" y2={guideY} className={isHodl ? "treasury-timeline-hodl-baseline" : "treasury-timeline-gridline"}>
              {isHodl ? <title>HODL baseline ($0)</title> : null}
            </line>
            {segments.map((segment) => {
              const [first] = segment;
              const last = segment[segment.length - 1];
              const areaPath = `M ${first.x} 150 L ${segment.map(({ x, y }) => `${x} ${y}`).join(" L ")} L ${last.x} 150 Z`;
              return (
                <g key={first.date}>
                  {!isHodl && segment.length > 1 ? <path d={areaPath} className="treasury-timeline-area" /> : null}
                  {segment.length > 1 ? (
                    <polyline points={segment.map(({ x, y }) => `${x},${y}`).join(" ")} className="treasury-timeline-line" />
                  ) : null}
                  {segment.map(({ x, y, date, value }) => (
                    <circle key={date} cx={x} cy={y} r={segment.length === 1 ? 5 : 3}>
                      <title>{formatTimelineDate(date)}: {formatValue(value)}</title>
                    </circle>
                  ))}
                </g>
              );
            })}
          </svg>
        ) : (
          <span>{isHodl ? "Awaiting the first HODL comparison." : "Awaiting the first daily mark."}</span>
        )}
      </div>
      {months.length ? (
        <div className="treasury-timeline-months" role="group" aria-label="Months">
          {months.map(({ date, label, start, end }) => (
            <div key={date} title={date} style={{ width: `${(end - start) / width * 100}%` }}>
              <span data-wide={label.length > 2}>{label}</span>
            </div>
          ))}
        </div>
      ) : null}
      {values.length ? (
        <footer>
          <span>Low {formatValue(Math.min(...values))}</span>
          <span>High {formatValue(Math.max(...values))}</span>
        </footer>
      ) : null}
    </div>
  );
}

function FlippableTimelineSeries({
  timeline,
}: {
  timeline: PortfolioTimelinePoint[];
}): JSX.Element {
  const [showHodl, setShowHodl] = useState<boolean>(false);
  const toggle = (): void => setShowHodl((current) => !current);
  const latestEdge = timeline.at(-1)?.strategy_vs_hodl;
  const hodlTone = !isTimelineValue(latestEdge) || latestEdge === 0 ? "neutral" : latestEdge > 0 ? "positive" : "negative";

  return (
    <div
      className={`treasury-timeline-flip${showHodl ? " treasury-timeline-flip-hodl" : ""}`}
      role="button"
      tabIndex={0}
      aria-label={showHodl ? "Show Treasure Value timeline" : "Show Scrooge vs HODL timeline"}
      aria-pressed={showHodl}
      onClick={toggle}
      onKeyDown={(event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        toggle();
      }}
    >
      <div className="treasury-timeline-flip-inner">
        <div className="treasury-timeline-flip-face treasury-timeline-flip-front" aria-hidden={showHodl}>
          <TimelineSeries title="Treasure Value" timeline={timeline} valueKey="total_value" tone="gold" />
        </div>
        <div className="treasury-timeline-flip-face treasury-timeline-flip-back" aria-hidden={!showHodl}>
          <TimelineSeries title="Scrooge vs HODL" timeline={timeline} valueKey="strategy_vs_hodl" tone={hodlTone} />
        </div>
      </div>
    </div>
  );
}

function BargainFlowSeries({
  period,
  rangeLabel,
}: {
  period: BargainFlowPeriod | undefined;
  rangeLabel: "7 days" | "All time";
}): JSX.Element {
  const buckets = period?.buckets ?? [];
  const first = buckets[0];
  const last = buckets.at(-1);
  const left = 30;
  const right = 316;
  const flowTop = 12;
  const flowBase = 79;
  const activeTop = 96;
  const activeBase = 132;
  const slot = (right - left) / Math.max(1, buckets.length);
  const barWidth = Math.min(14, slot * 0.34);
  const barGap = Math.min(1, slot * 0.14);
  const flowMax = Math.max(1, ...buckets.map((bucket) => Math.max(bucket.opened_count, bucket.closed_count)));
  const activeCounts = buckets.map((bucket) => bucket.active_count);
  const activeMin = buckets.length ? Math.max(0, Math.min(...activeCounts) - 1) : 0;
  const activeMax = Math.max(0, ...activeCounts) + 1;
  const center = (index: number): number => left + (index + 0.5) * slot;
  const activeY = (count: number): number =>
    activeBase - ((count - activeMin) / (activeMax - activeMin)) * (activeBase - activeTop);
  const activeLine = buckets.map((bucket, index) => `${center(index)},${activeY(bucket.active_count)}`).join(" ");
  const isWeekly = rangeLabel === "All time" && period?.bucket_days === 7;
  const unit = isWeekly ? " / weekly" : rangeLabel === "All time" && period ? ` / ${period.bucket_days}d` : "";
  const intervalLabel = isWeekly ? "calendar week (Mon-Sun, UTC)" : `${period?.bucket_days ?? 1}-day bucket`;

  return (
    <div className="treasury-timeline-series treasury-bargain-flow-series">
      <header>
        <span>Bargain Flow<FlipCue /></span>
        <strong>{rangeLabel}{unit}</strong>
      </header>
      <div className="treasury-timeline-chart treasury-bargain-flow-chart">
        {first && last ? (
          <svg
            viewBox="0 0 320 150"
            role="img"
            aria-label={`${rangeLabel}: opened and closed Bargains per ${intervalLabel}, and active positions at the end of each period`}
            preserveAspectRatio="none"
          >
            {[flowTop, flowBase, activeTop, activeBase].map((level) => (
              <line key={level} x1={left} y1={level} x2={right} y2={level} className="treasury-timeline-gridline" />
            ))}
            <g className="treasury-bargain-axis" aria-hidden="true">
              <text x={left - 4} y={flowTop + 4} textAnchor="end">{flowMax}</text>
              <text x={left - 4} y={flowBase} textAnchor="end">0</text>
              <text x={left - 4} y={activeTop + 4} textAnchor="end">{activeMax}</text>
              <text x={left - 4} y={activeBase} textAnchor="end">{activeMin}</text>
              <text x={left} y="147">{formatTimelineDate(first.start_date)}</text>
              {first.start_date !== last.end_date ? (
                <text x={right} y="147" textAnchor="end">{formatTimelineDate(last.end_date)}</text>
              ) : null}
            </g>
            {buckets.map((bucket, index) => {
              const x = center(index);
              const openHeight = (bucket.opened_count / flowMax) * (flowBase - flowTop);
              const closedHeight = (bucket.closed_count / flowMax) * (flowBase - flowTop);
              const start = formatTimelineDate(bucket.start_date);
              const end = formatTimelineDate(bucket.end_date);
              const dateLabel = start === end ? start : `${start} to ${end}`;
              return (
                <g key={bucket.start_date} className="treasury-bargain-bucket">
                  <title>{`${dateLabel} UTC: ${bucket.opened_count} opened, ${bucket.closed_count} closed, ${bucket.active_count} active (${formatSignedCount(bucket.opened_count - bucket.closed_count)})${index === buckets.length - 1 ? (isWeekly ? "; week to date" : "; today") : ""}`}</title>
                  <rect x={x - slot / 2} y="0" width={slot} height={activeBase} className="treasury-bargain-bucket-hit" />
                  <rect x={x - barWidth - barGap / 2} y={flowBase - openHeight} width={barWidth} height={openHeight} className="treasury-bargain-opened-bar" />
                  <rect x={x + barGap / 2} y={flowBase - closedHeight} width={barWidth} height={closedHeight} className="treasury-bargain-closed-bar" />
                </g>
              );
            })}
            <polyline points={activeLine} className="treasury-bargain-active-line" />
            <circle cx={center(buckets.length - 1)} cy={activeY(last.active_count)} r="2.8" className="treasury-bargain-active-point" />
          </svg>
        ) : (
          <span>Awaiting the first Bargain.</span>
        )}
      </div>
      <footer className="treasury-bargain-flow-legend" aria-label="Bargain Flow legend">
        <span><i className="treasury-bargain-legend-opened" aria-hidden="true" />Opened</span>
        <span><i className="treasury-bargain-legend-closed" aria-hidden="true" />Closed</span>
        <span className="treasury-bargain-legend-active-item">
          <i className="treasury-bargain-legend-active" aria-hidden="true" />Active{last ? ` ${last.active_count}` : ""}
        </span>
      </footer>
    </div>
  );
}

function FlippableBargainFlowSeries({
  flow,
}: {
  flow: BargainFlow | undefined;
}): JSX.Element {
  const [showAllTime, setShowAllTime] = useState<boolean>(false);
  const toggle = (): void => setShowAllTime((current) => !current);

  return (
    <div
      className={`treasury-timeline-flip treasury-bargain-flow-flip${showAllTime ? " treasury-timeline-flip-all" : ""}`}
      role="button"
      tabIndex={0}
      aria-label={showAllTime ? "Show last 7 days of Bargain Flow" : "Show all-time Bargain Flow"}
      aria-pressed={showAllTime}
      onClick={toggle}
      onKeyDown={(event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        toggle();
      }}
    >
      <div className="treasury-timeline-flip-inner">
        <div className="treasury-timeline-flip-face treasury-timeline-flip-front" aria-hidden={showAllTime}>
          <BargainFlowSeries period={flow?.recent} rangeLabel="7 days" />
        </div>
        <div className="treasury-timeline-flip-face treasury-timeline-flip-back" aria-hidden={!showAllTime}>
          <BargainFlowSeries period={flow?.history} rangeLabel="All time" />
        </div>
      </div>
    </div>
  );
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
    message: `I'll send a real Binance Spot ${preview.side} order. It may fill immediately and cannot be undone.`,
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
      <p>4. <span className="contract-term">Initial Goal.</span> I shall keep the original Goal of <span className="contract-value">{rules.progression.close_profit_pct}%</span> for fourteen full days from the sale. A nonnegative Goal allows a direct buyback.</p>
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
      setStage("Balances or policy changed. Preview the order again.");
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
    setStage("Checking policy and Binance inventory...");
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
      setStage("Preview ready. No order has been sent.");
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
    setStage("I'm sending your instruction...");
    try {
      const executedQuantity = await executeConfirmedSpotOrder(preview, feeFuel);
      setStage(`Filled ${formatNumber(executedQuantity, 8)} ${preview.asset_symbol}. Treasury Ledger updated.`);
      setQuantity("");
      await onExecuted();
    } catch (executeError) {
      setError(executeError instanceof Error ? executeError.message : "Could not execute the Binance Spot order.");
      setStage("Execution did not complete cleanly. Review the message and Treasury Ledger before taking any further action.");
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
              <span>REAL ORDER PREVIEW</span>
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
              {busy ? "Executing..." : feeFuel ? "Confirm BNB Buy" : `Confirm Real ${preview.side === "buy" ? "Buy" : "Sell"}`}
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
      setStatus("Cash moved.");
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
    setStatus("I'm sending your transfer request...");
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
      setStatus(command.message || "Transfer confirmed.");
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

function SwingLedgerRow({
  swing,
  occurredAt,
  summary,
  onBargainClosed,
}: {
  swing: SpotSwing;
  occurredAt: string;
  summary: PortfolioSummary;
  onBargainClosed: () => Promise<void>;
}): JSX.Element {
  const [expanded, setExpanded] = useState<boolean>(false);
  const [closing, setClosing] = useState<boolean>(false);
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
    setCloseStatus("I am pricing the closing order...");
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
      setCloseStatus("I'm sending your closing order...");
      const filled = await executeConfirmedSpotOrder(preview);
      setCloseStatus(`Filled ${formatNumber(filled, 8)} ${preview.asset_symbol}. Treasury Ledger updated.`);
      await onBargainClosed();
    } catch (error) {
      setCloseStatus(null);
      setCloseError(error instanceof Error ? error.message : "Could not close this Bargain.");
    } finally {
      setClosing(false);
    }
  }

  return (
    <article className={`treasury-swing-row treasury-swing-row-${economics.status}`}>
      {dialog}
      <button
        type="button"
        className="treasury-swing-toggle"
        aria-expanded={expanded}
        onClick={() => setExpanded((current) => !current)}
      >
        <span className="treasury-ledger-type treasury-swing-type">Bargain</span>
        <span className="treasury-swing-summary">
          <strong>{swingIdentity(swing.swing_id)} {swing.buyback && <span data-phase={swing.buyback.phase}>· {swing.buyback.phase} · {formatSwingAge(swing.age_seconds)}</span>}</strong>
          <span>
            {swing.origin_side.toUpperCase()} {formatNumber(quantity, 8)} {swing.asset_symbol}
            {economics.weighted_opening_price !== null
              ? ` at ${formatCurrency(economics.weighted_opening_price, 6)}`
              : " · Awaiting first execution"}
          </span>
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
            <span><small>Remaining</small><strong>{formatNumber(economics.remaining_quantity, 8)} {swing.asset_symbol}</strong></span>
            <span><small>Opened</small><strong>{formatDateTimeEu(occurredAt)}</strong></span>
            <span><small>Age</small><strong>{formatSwingAge(swing.age_seconds)}</strong></span>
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
            <span>
              <small>Open PnL</small>
              <strong className={signedToneClass(economics.unrealized_pnl_quote, "")}>
                {formatSignedCurrency(economics.unrealized_pnl_quote)}
                {typeof economics.unrealized_pnl_pct === "number"
                  ? ` · ${formatSignedPercent(economics.unrealized_pnl_pct)}`
                  : ""}
              </strong>
            </span>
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
          {swing.executions.length>0 && <a className="treasury-swing-reason" href={`/chart?bargain=${encodeURIComponent(swing.swing_id)}`}>View Bargain Timeline on Market Map →</a>}
          {canClose && swing.committed != null && <p className="treasury-swing-reason">Committed · {formatCurrency(swing.committed)}</p>}
          {swing.opening_message ? <p className="treasury-swing-reason">{swing.opening_message}</p> : null}
          <div className="treasury-swing-execution-head">
            <span>Executions</span>
            <small>{swing.executions.length} {swing.executions.length === 1 ? "fill" : "fills"}</small>
          </div>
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
            <span>
              Fees <strong>{fees.length
                ? fees.map(([asset, amount]) => `${formatNumber(amount, 8)} ${asset}`).join(" · ")
                : "None"}</strong>
            </span>
          </footer>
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
                className={signedToneClass(pnl, "dialog-user-btn treasury-swing-close-button")}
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

function PortfolioBargainLedger({
  refreshKey,
  summary,
  onBargainClosed,
}: {
  refreshKey: string;
  summary: PortfolioSummary;
  onBargainClosed: () => Promise<void>;
}): JSX.Element {
  const [ledger, setLedger] = useState<BargainLedgerPayload | null>(null);
  const [phase,setPhase] = useState("All");
  const [filter, setFilter] = useState<AssetLedgerFilter>("open");
  const [sortBy, setSortBy] = useState<BargainLedgerSort>("pnl");
  const [sortDirection, setSortDirection] = useState<BargainLedgerDirection>("desc");
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const loadEntries = useCallback(async (offset: number): Promise<void> => {
    setLoading(true);
    setError(null);
    try {
      const payload = await fetchApi<BargainLedgerPayload>(
        `/api/portfolio/bargains?phase=${phase}&filter=${encodeURIComponent(filter)}&sort=${encodeURIComponent(sortBy)}&direction=${encodeURIComponent(sortDirection)}&entry_offset=${offset}`
      );
      setLedger(payload);
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : "Could not load the Bargains Ledger.");
    } finally {
      setLoading(false);
    }
  }, [filter, phase, sortBy, sortDirection]);

  useEffect(() => {
    void loadEntries(0);
  }, [loadEntries, refreshKey]);

  function changeFilter(nextFilter: AssetLedgerFilter): void {
    if (nextFilter === filter) return;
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
    <section id="treasury-bargain-ledger" className="treasury-bargain-ledger" aria-label="Bargains Ledger">
      <header className="treasury-bargain-ledger-head">
        <div>
          <h2>Bargains Ledger</h2>
          <p>Every active and settled Bargain across the vault.</p>
        </div>
        {ledger ? <span>{count} {count === 1 ? "entry" : "entries"}</span> : null}
      </header>
      <div className="treasury-ledger-filter phase-filter" aria-label="Bargain phase">
        {["All","Static","Adaptive","Armed"].map(p => <button type="button" key={p}
          className={phase===p?"treasury-ledger-filter-active":undefined} aria-pressed={phase===p}
          onClick={()=>{if(phase!==p){setPhase(p);setLedger(null);}}}>
          {p==="All"?"All phases":p}{summary.phases?.[p] && filter==="open" ? ` · ${summary.phases[p].count}`:""}
        </button>)}
      </div>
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
      {loading && !ledger ? <p className="status-performance-note">Opening the Bargains Ledger...</p> : null}
      {error ? <p className="form-error">{error}</p> : null}
      {!loading && entries.length === 0 ? (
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
          <div className="toolbar trade-history-toolbar treasury-ledger-toolbar">
            <button
              type="button"
              className="dialog-user-btn trade-history-nav-button trade-history-nav-later"
              disabled={loading || !hasLater}
              onClick={() => void loadEntries(Math.max(0, offset - limit))}
            >
              Previous
            </button>
            {hasLater ? (
              <button
                type="button"
                className="dialog-user-btn trade-history-latest-button"
                disabled={loading}
                onClick={() => void loadEntries(0)}
              >
                First page
              </button>
            ) : null}
            <span className="trade-history-page-indicator">
              Showing {rangeStart}-{rangeEnd} of {count}
            </span>
            <button
              type="button"
              className="dialog-user-btn trade-history-nav-button trade-history-nav-earlier"
              disabled={loading || !hasEarlier}
              onClick={() => void loadEntries(offset + limit)}
            >
              Next
            </button>
          </div>
        </>
      ) : null}
    </section>
  );
}

function AssetLedger({
  holding,
  summary,
  refreshKey,
  onPortfolioUpdated,
  onReload,
}: {
  holding: PortfolioHolding;
  summary: PortfolioSummary;
  refreshKey: string;
  onPortfolioUpdated: (response: CreatePortfolioTransactionResponse) => void;
  onReload: () => Promise<void>;
}): JSX.Element {
  const [ledger, setLedger] = useState<AssetLedgerPayload | null>(null);
  const [filter, setFilter] = useState<AssetLedgerFilter>(holding.is_dry_powder ? "all" : "open");
  const [sortBy, setSortBy] = useState<BargainLedgerSort>("date");
  const [sortDirection, setSortDirection] = useState<BargainLedgerDirection>("desc");
  const [loading, setLoading] = useState<boolean>(true);
  const [updatingTransactionId, setUpdatingTransactionId] = useState<string | null>(null);
  const { ask, dialog } = useConfirmation(refreshKey);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<boolean>(false);
  const requestRef = useRef<AbortController | null>(null);
  const offsetRef = useRef<number>(0);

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
      setLedger(payload);
    } catch (loadError) {
      if (!request.signal.aborted) {
        setError(loadError instanceof Error ? loadError.message : "Could not load the asset ledger.");
      }
    } finally {
      if (!request.signal.aborted) setLoading(false);
    }
  }, [filter, holding.asset_symbol, holding.quote_symbol, sortBy, sortDirection]);

  useEffect(() => {
    if (!expanded) return;
    void loadEntries(offsetRef.current);
    return () => requestRef.current?.abort();
  }, [expanded, loadEntries, refreshKey]);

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
      <header className="treasury-asset-panel-head">
        <button
          type="button"
          className="treasury-asset-panel-toggle"
          aria-expanded={expanded}
          onClick={() => setExpanded((current) => !current)}
        >
          <span>{cashReserve ? "Cash Activity" : "Activity"}</span>
          <span>
            {filter === "open"
              ? `${ledger?.entry_count ?? holding.open_bargain_count} open`
              : ledger
              ? `${count} ${count === 1 ? "entry" : "entries"}`
              : holding.is_dry_powder ? "History" : "Activity"}
          </span>
          <span className="treasury-asset-panel-chevron" aria-hidden="true" />
        </button>
      </header>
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
      {expanded && !loading && entries.length === 0 ? (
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
          <div className="toolbar trade-history-toolbar treasury-ledger-toolbar">
            <button
              type="button"
              className="dialog-user-btn trade-history-nav-button trade-history-nav-later"
              disabled={loading || !hasLater}
              onClick={() => void loadEntries(Math.max(0, offset - limit))}
            >
              Later
            </button>
            {hasLater ? (
              <button
                type="button"
                className="dialog-user-btn trade-history-latest-button"
                disabled={loading}
                onClick={() => void loadEntries(0)}
              >
                Latest
              </button>
            ) : null}
            <span className="trade-history-page-indicator">
              Showing {rangeStart}-{rangeEnd} of {count}
            </span>
            <button
              type="button"
              className="dialog-user-btn trade-history-nav-button trade-history-nav-earlier"
              disabled={loading || !hasEarlier}
              onClick={() => void loadEntries(offset + limit)}
            >
              Earlier
            </button>
          </div>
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
  onPortfolioUpdated: (response: CreatePortfolioTransactionResponse | UpdatePortfolioPolicyResponse | UpdateCashPolicyResponse) => void;
  onReload: () => Promise<void>;
};

function UsdtReserveCard({
  holding,
  exchange,
  summary,
  focusRequest = 0,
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
      const navigationBottom = document.querySelector<HTMLElement>(".top-nav")
        ?.getBoundingClientRect().bottom ?? 0;
      const targetTop = window.scrollY + card.getBoundingClientRect().top - navigationBottom - 12;
      window.scrollTo({ top: Math.max(0, targetTop), behavior: "smooth" });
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
          aria-expanded={expanded} aria-controls="treasury-cash-details" onClick={() => setExpanded((current) => !current)}>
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
  summary,
  onPortfolioUpdated,
  onReload,
}: HoldingCardProps): JSX.Element {
  const [expanded, setExpanded] = useState<boolean>(false);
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
  const refreshKey = [
    holding.quantity,
    holding.invested_capital,
    holding.binance_quantity,
    holding.cold_storage_quantity,
    holding.unassigned_quantity,
    holding.trading_objective ?? "",
    holding.open_bargain_count,
    holding.open_bargain_pnl,
  ].join(":");

  return (
    <article
      id={`treasury-holding-${holding.asset_symbol.toLowerCase()}`}
      className={`${holdingToneClass(holding.total_gain)}${expanded ? " treasury-holding-card-expanded" : ""}`}
    >
      <div className="treasury-holding-row">
        <button
          type="button"
          className="treasury-holding-toggle"
          aria-expanded={expanded}
          onClick={() => setExpanded((current) => !current)}
        >
          <span className="treasury-holding-head">
            <span className="treasury-coin-line">
              <span className="treasury-coin">{holding.asset_symbol}</span>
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
          <AssetLedger
            holding={holding}
            summary={summary}
            refreshKey={refreshKey}
            onPortfolioUpdated={onPortfolioUpdated}
            onReload={onReload}
          />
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

export default function TreasuryPage(): JSX.Element {
  const { ask, dialog } = useConfirmation();
  const [portfolio, setPortfolio] = useState<PortfolioPayload | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [saving, setSaving] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [form, setForm] = useState<TreasureIntakeFormState>(EMPTY_INTAKE_FORM);
  const [formExpanded, setFormExpanded] = useState<boolean>(false);
  const [intakeMode, setIntakeMode] = useState<TreasureIntakeMode>("bring_in");
  const [buyAssetSymbol, setBuyAssetSymbol] = useState<string>("");
  const [bargainsExpanded, setBargainsExpanded] = useState<boolean>(false);
  const [reserveFocusRequest, setReserveFocusRequest] = useState<number>(0);
  const refreshInFlight = useRef<boolean>(false);
  const initialLoadSettled = useRef<boolean>(false);
  const hasConfirmedData = useRef(false);
  const backgroundFailureCount = useRef<number>(0);

  const loadPortfolio = useCallback(async (background = false): Promise<void> => {
    if (refreshInFlight.current) {
      return;
    }
    refreshInFlight.current = true;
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
          const payload = await fetchApi<PortfolioPayload>("/api/portfolio");
          hasConfirmedData.current = true;
          setPortfolio(payload);
          backgroundFailureCount.current = 0;
          setError(null);
          break;
        } catch (loadError) {
          const retryDelay = retryDelays[attempt];
          if (retryDelay === undefined || !isRetryablePortfolioLoad(loadError)) {
            throw loadError;
          }
          await waitForRetry(retryDelay);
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
      if (!background) {
        initialLoadSettled.current = true;
      }
      refreshInFlight.current = false;
      if (!background) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadPortfolio();
    const refreshTimer = window.setInterval(() => {
      void loadPortfolio(true);
    }, TREASURY_REFRESH_MS);
    return () => window.clearInterval(refreshTimer);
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
      setPortfolio(mergePortfolioPayload(response.portfolio, response.warnings));
      setForm(EMPTY_INTAKE_FORM);
      setFormExpanded(false);
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : "Could not add treasure.");
    } finally {
      setSaving(false);
    }
  }

  if (!portfolio) {
    return (
      <AuthGate>
        <section className="panel page-shell treasury-page-shell" aria-busy={loading}>
          <p className={error ? "dialog-scrooge dialog-scrooge-error" : "dialog-scrooge"} role="status">
            {error ? "I couldn't count the vault. I'll keep trying." : "I am counting the vault before any coin gets a crown."}
          </p>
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
      </AuthGate>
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
  const displayedHoldings = reserveHolding
    ? [reserveHolding, ...holdings.filter((holding) => holding !== reserveHolding)]
    : holdings;
  const timeline = portfolio?.timeline ?? [];
  const allocationHoldings = holdings.filter(
    (holding) => typeof holding.allocation_pct === "number" && holding.allocation_pct > 0
  );
  const managedCoinCount = holdings.filter(
    (holding) => !holding.is_dry_powder && holding.quantity > 0
  ).length;
  const totalValue = summary?.total_value ?? 0;
  const fuel = summary?.spot_fee_fuel;
  const { total: reserveWithFuel, allocationPct: reserveAllocationPct, fuelValue, cashShortfall, fuelShortfall } =
    vaultReserve(summary, exchange);
  const reserveIssues = [
    cashShortfall > 0 && `I'm short ${formatCurrency(cashShortfall)} for open Bargains.`,
    fuelShortfall && "Binance holds less BNB than my fuel records show."
  ].filter(Boolean).join(" ");
  const assetAllocationPct = totalValue > 0 ? (summary.assets_at_market / totalValue) * 100 : 0;
  const fuelAllocationPct = totalValue > 0 ? (fuelValue / totalValue) * 100 : 0;
  const holdingsWithFees = summary?.holdings_pnl == null ? null : summary.holdings_pnl - trackedFeeCost(fuel);
  let allocationCursor = 0;
  const allocationStops = allocationHoldings.map((holding, index) => {
    const start = allocationCursor;
    allocationCursor = index === allocationHoldings.length - 1 && fuelValue === 0
      ? 100
      : allocationCursor + (holding.allocation_pct ?? 0);
    return `${ALLOCATION_COLORS[index % ALLOCATION_COLORS.length]} ${start}% ${allocationCursor}%`;
  });
  if (fuelValue > 0) allocationStops.push(`var(--treasury-fee-fuel-color) ${allocationCursor}% 100%`);
  const allocationGradient = allocationStops.length
    ? `conic-gradient(${allocationStops.join(", ")})`
    : "conic-gradient(#273140 0% 100%)";
  const topThreeAllocation = allocationHoldings
    .slice(0, 3)
    .reduce((total, holding) => total + (holding.allocation_pct ?? 0), 0);
  return (
    <AuthGate>
      <section className="panel page-shell treasury-page-shell">
        {dialog}
        {reserveIssues ? (
          <p className="dialog-scrooge dialog-scrooge-warning treasury-mode-banner" role="alert">
            {reserveIssues} {reserveHolding ? (
              <button type="button" className="treasury-reserve-link" onClick={() => setReserveFocusRequest(current => current + 1)}>
                Review Vault Reserve
              </button>
            ) : null}
          </p>
        ) : !error && portfolio.warnings.length ? (
          <p className="dialog-scrooge dialog-scrooge-warning treasury-mode-banner">
            I found something that needs your attention. <a href="#treasury-red-flags">Review Red Flags</a>
          </p>
        ) : !error ? (
          <p className="dialog-scrooge treasury-mode-banner">
            {!spotExecutionEnabled ? "My vault is under lock. Spot trading is paused."
              : !exchange?.is_balance_verified ? "I haven't confirmed the latest Binance balances yet."
              : !exchange.can_trade ? "I can't trade on Binance Spot right now."
              : "The vault is open for business. Here's my latest count."}
          </p>
        ) : null}

        <section className="treasury-overview" aria-busy={loading}>
          {error ? <p className="dialog-scrooge dialog-scrooge-error">{error}</p> : null}

          <div className="treasury-summary-grid">
            <SummaryFlipCard
              hero
              frontLabel="Show Total Treasure"
              backLabel="Show Total Treasure breakdown"
              front={<>
                <span className="treasury-summary-label">Total Treasure<FlipCue /></span>
                <strong className="vault-value treasury-total-value">
                  <span
                    className={signedToneClass(summary?.total_gain, "treasury-total-dollar")}
                    aria-hidden="true"
                  >
                    $
                  </span>
                  <span>{formatNumber(summary?.total_value ?? 0)}</span>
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
                    {formatNumber(summary?.invested_capital ?? 0)}
                  </strong>
                </span>
              </>}
              back={<>
                <span className="treasury-summary-label">Treasure Composition<FlipCue /></span>
                <span className="treasury-summary-breakdown treasury-composition-values">
                  <span><small>Assets if sold now</small><strong>{formatCurrency(summary?.assets_at_market ?? 0)}</strong></span>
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
                  {formatSignedCurrency(summary?.total_gain ?? 0)}
                </strong>
                <span className="treasury-summary-card-footer treasury-gain-rate">
                  <strong className={signedToneClass(summary?.total_gain_pct, "")}>
                    {formatSignedPercent(summary?.total_gain_pct ?? 0)}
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
                      {formatSignedCurrency(summary?.realized_manual_gain ?? 0)}
                    </strong>
                  </span>
                  <span className="treasury-summary-bargains-group">
                    <span className="treasury-summary-bargains-total-row">
                      <small>Bargains</small>
                      <strong className={signedToneClass(summary?.bargains_total_gain, "")}>
                        {formatSignedCurrency(summary?.bargains_total_gain ?? 0)}
                      </strong>
                    </span>
                    <BargainGainComponents
                      asset={summary?.closed_bargain_asset_mark ?? 0}
                      cash={summary?.realized_bargain_cash_gain ?? 0}
                      accumulation={summary?.reserve_deployment_pnl ?? 0}
                      open={summary?.open_bargain_pnl ?? 0}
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
              onClick={() => setReserveFocusRequest((current) => current + 1)}
            >
              <span className="treasury-summary-label">Vault Reserve</span>
              <strong className="treasury-reserve-total">{formatCurrency(reserveWithFuel)}</strong>
              <span className="treasury-summary-card-footer treasury-summary-double-footer treasury-reserve-breakdown">
                <span className="treasury-reserve-cash-row">
                  <small><abbr title="Available">Avail.</abbr></small>
                  <strong>{formatCurrency(summary?.vault_reserve_available ?? 0)}</strong>
                </span>
                <span className="treasury-reserve-cash-row">
                  <small><abbr title="Committed">Comm.</abbr></small>
                  <strong>{formatCurrency(summary?.vault_reserve_committed ?? 0)}</strong>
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
              onClick={() => setBargainsExpanded((current) => !current)}
            >
              <span className="treasury-summary-label">Bargains</span>
              <span className="treasury-bargain-counts">
                <span className="treasury-bargain-count-row">
                  <strong className="treasury-bargain-count-open">{formatNumber(summary?.open_swing_count ?? 0, 0)}</strong>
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
                    <strong>{formatNumber(summary?.closed_swing_count ?? 0, 0)}</strong>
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
                    <strong>{formatNumber(summary?.total_swing_count ?? 0, 0)}</strong>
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

          {summary && <details className="asset-intel">
            <summary><strong>Market Intelligence</strong>
              <span className="intel-verdict">BTC trend · {trend(summary.daily_market?.directions[0] ?? null)} · Recovery gap {formatPercent(summary.recovery_pct ?? null)}</span>
              <span className="treasury-asset-panel-chevron" aria-hidden="true" />
            </summary>
            <div className="intel-grid">
              {summary.daily_market && <section>
                <h4>BTCUSDT Spot · Daily</h4>
                <p>Close <b>{formatCurrency(summary.daily_market.btc_close)}</b></p>
                <p>EMA50 <b>{formatCurrency(summary.daily_market.ema)}</b></p>
                <p>Distance <b>{formatSignedPercent(summary.daily_market.distance)}</b></p>
                <p>Effective <b>{utc(summary.daily_market.day*86400000)}</b></p>
              </section>}
              <section><h4>Open Bargains <b>Committed</b></h4>
                {Object.entries(summary.phases ?? {}).map(([name,p])=><p key={name}>{name} · {p.count}<b>{formatCurrency(p.committed)}</b></p>)}
              </section>
            </div>
          </details>}
          {bargainsExpanded ? (
            <PortfolioBargainLedger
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
            />
          ) : null}

          <div className="treasury-visibility-grid">
            <article className="treasury-insight-card treasury-allocation-card">
              <header className="treasury-insight-head">
                <div>
                  <h2>Treasure Map</h2>
                  <p className="muted">How the vault is divided right now.</p>
                </div>
                <span className="treasury-insight-count">{allocationHoldings.length} coins</span>
              </header>

              <div className="treasury-allocation-content">
                <div
                  className="treasury-allocation-donut"
                  style={{ background: allocationGradient }}
                  role="img"
                  aria-label="Current Treasury allocation"
                >
                  <div>
                    <strong>{formatPercent(topThreeAllocation)}</strong>
                    <span>Top 3</span>
                  </div>
                </div>
                {allocationHoldings.length || fuelValue > 0 ? <ol className="treasury-allocation-legend">
                  {allocationHoldings.map((holding, index) => (
                    <li key={`${holding.asset_symbol}-${holding.quote_symbol}`}>
                      <span
                        className="treasury-allocation-swatch"
                        style={{ backgroundColor: ALLOCATION_COLORS[index % ALLOCATION_COLORS.length] }}
                        aria-hidden="true"
                      />
                      <strong>{holding.asset_symbol}</strong>
                      <span>{formatPercent(holding.allocation_pct)}</span>
                      <small>{formatCurrency(holding.market_value)}</small>
                    </li>
                  ))}
                  {fuelValue > 0 ? (
                    <li>
                      <span className="treasury-allocation-swatch" style={{ backgroundColor: "var(--treasury-fee-fuel-color)" }} aria-hidden="true" />
                      <strong>Fee Fuel</strong>
                      <span>{formatPercent(fuelAllocationPct)}</span>
                      <small>{formatCurrency(fuelValue)}</small>
                    </li>
                  ) : null}
                </ol> : <p className="treasury-allocation-empty">Add treasure to draw the map.</p>}
              </div>
              <footer className="treasury-allocation-foot">
                <span>Top 3 concentration <strong>{formatPercent(topThreeAllocation)}</strong></span>
                <span>Vault Reserve <strong>{formatPercent(reserveAllocationPct)}</strong></span>
              </footer>
            </article>

            <article className="treasury-insight-card treasury-timeline-card">
              <header className="treasury-insight-head">
                <div>
                  <h2>Treasury Timeline</h2>
                  <p className="muted">Daily valuation and Bargain activity.</p>
                </div>
                <span className="treasury-insight-count">
                  {timeline.length} {timeline.length === 1 ? "day" : "days"}
                </span>
              </header>
              <div className="treasury-timeline-grid">
                <FlippableTimelineSeries timeline={timeline} />
                <FlippableBargainFlowSeries flow={portfolio?.bargain_flow} />
              </div>
              {timeline.length ? (
                <footer className="treasury-timeline-range">
                  <>
                    <span>{formatTimelineDate(timeline[0].snapshot_date)}</span>
                    <span>Daily marks</span>
                    <span>{formatTimelineDate(timeline[timeline.length - 1].snapshot_date)}</span>
                  </>
                </footer>
              ) : null}
            </article>
          </div>

        </section>

        <p className="dialog-scrooge treasury-role-divider">My treasury holdings:</p>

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
                const Card = holding === reserveHolding ? UsdtReserveCard : HoldingCard;
                return (
                  <Card
                    key={`${holding.asset_symbol}-${holding.quote_symbol}`}
                    holding={holding}
                    exchange={exchange}
                    summary={summary!}
                    focusRequest={reserveFocusRequest}
                    onPortfolioUpdated={(response) => {
                      setPortfolio(mergePortfolioPayload(response.portfolio, response.warnings));
                    }}
                    onReload={loadPortfolio}
                  />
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
            <div className="dialog-scrooge dialog-scrooge-warning">
              {portfolio.warnings.map((warning) => (
                <p key={warning}>{warning}</p>
              ))}
            </div>
          </section>
        ) : null}

        <p className="dialog-scrooge page-bottom-section">My treasury rules:</p>

        <Parchment<TreasuryRules> scope="treasury">{treasuryClauses}</Parchment>
      </section>
    </AuthGate>
  );
}
