import { useEffect, useState } from "react";

type Ladder = { levels: number[]; completed: number };
export type DailyMarket = {
  directions: (number | null)[]; adjustment:number|null; rv:number|null;
  ema:number|null; btc_close:number|null; distance:number|null; day:number;
  effects:{label:string;factor:number}[];
};
export const trend = (v:number|null) => v == null ? "Pending" : v > 0 ? "↑ Up" : v < 0 ? "↓ Down" : "Mixed";
type Assessment = Ladder & {
  daily_market?:DailyMarket;
  open:number;
  multiplier?:number;
  adjusted?:number;
  trigger_kind?:string;
  status: "ready";
  evaluated_at_ms: number;
  expires_at_ms: number;
  signal: "buy" | "sell" | "hold";
  level: number;
  campaign_side: "buy" | "sell" | null;
  capacity: number | null;
  consumed: number;
  next_trigger: { kind: "reset" } | { kind: "sell"; level: number; pct: number } | null;
  sell_above: number | null;
  free_slots: number | null;
  limit: number | null;
  buyback_price: number | null;
  verdict: string;
  accumulation?: Ladder & {
    next: { dip_pct: number; budget: number; buy_below: number | null } | null;
    cooldown_until_ms: number | null;
    rearm_started_at_ms: number | null;
    recovery_pct: number;
    signal_above_pct: number;
    confirmation_hours: number;
  };
};

export type StrategyReading = Assessment | {
  status: "no_target" | "unavailable" | "error" | "stale" | "evaluating" | "pending";
  evaluated_at_ms?: number;
};

const unavailable = {
  no_target: "I need a target before I can track this asset.",
  unavailable: "I’m waiting for a reading under the current policy.",
  error: "I couldn’t complete my last check.",
  stale: "My last reading is out of date.",
  evaluating: "I’m checking the latest signal.",
  pending: "I’m verifying an earlier order before acting again.",
  disabled: "Spot execution is off. I’m not checking signals.",
};
const messages: Record<string, string> = {
  balance_unverified: "I’m waiting for a verified Binance balance.",
  trading_unavailable: "I can’t trade on Binance right now.",
  rules_pending: "I’m checking the exchange limits for this pair.",
  sale_minimum: "I can’t meet Binance’s minimum sale without crossing your floor.",
  awaiting_close: "I’ll check whether I can close this Bargain on the next pass.",
  max_open_bargains_per_asset: "I passed on this sale. All Bargain slots are taken.",
  slots_full: "All Bargain slots are taken. I’m watching for a close.",
  accumulate_asset: "I bought more coins with spendable cash.",
  close: "I closed a Bargain on this check.",
  open: "I opened a Bargain on this check.",
  await_rearm: "I’ve used every dip level. I’m waiting for a recovery.",
  buy_reset: "I reset my sale campaign on BUY. I don’t open a Bargain on that signal.",
  await_reset: "I’ve used this campaign. A BUY signal resets it.",
  fully_protected: "Your floor protects the entire target. I won’t open new Bargains.",
  trading_objective_unset: "I need a trading objective before opening a Bargain.",
  invalid_policy: "I can’t trade under this policy.",
  zero_campaign_capacity: "I have no sellable quantity left in this campaign.",
  not_sellable: "I have no coins available to sell right now.",
  no_free_vault_reserve: "I have no spendable cash for this dip.",
  zero_accumulation_quantity: "The allocation is too small for me to buy.",
  accumulation_cooldown: "I’m waiting for the accumulation cooldown to end.",
  order_minimum: "My next order is below the exchange minimum.",
  exchange_filters: "My planned order didn’t pass the exchange checks.",
  close_minimum: "A Bargain is too small for me to close on the exchange.",
  close_funds: "I don’t have enough available funds to close a Bargain.",
  close_blocked: "I couldn’t close a Bargain. Check Activity for details.",
  order_blocked: "My last order was blocked. Check the Ledger.",
  pending: unavailable.pending,
};
const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 8 });
const clock = (ms: number) => new Date(ms).toLocaleTimeString("en-GB", { hour12: false });

function triggerLabel(trigger: Assessment["next_trigger"]): string {
  if (!trigger) return "Paused";
  if (trigger.kind === "reset") return "Reset on BUY L1";
  return `SELL L${trigger.level} (+${trigger.pct}%)`;
}

function verdict(r: Assessment): string {
  const next = r.accumulation?.next;
  switch (r.verdict) {
    case "sell_level_price_not_improved":
      return r.sell_above == null ? unavailable.evaluating : `I need a better sale price than $${number.format(r.sell_above)}.`;
    case "accumulation_price_improvement_not_reached":
      return next?.buy_below == null ? unavailable.evaluating : `I’ll consider adding coins below $${number.format(next.buy_below)}.`;
    case "watch_dip":
      return !next ? unavailable.evaluating : `I’m watching for a ${next.dip_pct}% dip to add more coins.`;
    case "watch_sale":
      return r.next_trigger ? `I’m watching for ${triggerLabel(r.next_trigger)}${r.buyback_price ? " or a buyback" : ""}.`
        : r.buyback_price ? "I’m watching for a buyback." : "I’ve paused new sales.";
    default:
      return messages[r.verdict] ?? unavailable.evaluating;
  }
}

function Levels({ ladder, negative }: { ladder: Ladder; negative: boolean }) {
  return (
    <div className="intel-levels" aria-label={`${ladder.completed} of ${ladder.levels.length} levels used`}>
      {ladder.levels.map((level, i) => (
        <span key={i} data-used={i < ladder.completed} title={`L${i + 1}: ${i < ladder.completed ? "used" : "unused"}`}>
          {negative ? "-" : "+"}{level}%
        </span>
      ))}
    </div>
  );
}

export function AssetIntelligence({ asset, reading, sellable, enabled }: {
  asset: string; reading?: StrategyReading; sellable: number | null; enabled: boolean;
}) {
  const expiry = reading?.status === "ready" ? reading.expires_at_ms : null;
  const [expanded, setExpanded] = useState(false);
  const [expired, setExpired] = useState<number | null>(null);
  useEffect(() => {
    if (!expiry) return;
    const timer = window.setTimeout(() => setExpired(expiry), Math.max(0, expiry - Date.now()));
    return () => window.clearTimeout(timer);
  }, [expiry]);

  if (!enabled || !reading || reading.status !== "ready" || expired === expiry || !reading.verdict) {
    const status = !enabled ? "disabled" : reading?.status === "ready"
      ? (expired === expiry ? "stale" : "evaluating")
      : reading?.status ?? "unavailable";
    return (
      <div className="asset-intel intel-muted">
        <strong>Treasury Intelligence</strong>
        <span className="intel-verdict dialog-scrooge">{unavailable[status]}</span>
      </div>
    );
  }
  const r = reading;
  const dip = r.accumulation;
  return (
    <details className="asset-intel" open={expanded} onToggle={event => setExpanded(event.currentTarget.open)}>
      <summary>
        <strong>Treasury Intelligence</strong>
        <span className="intel-signal" data-side={r.signal}>
          {r.signal === "hold" ? "Neutral" : `${r.signal.toUpperCase()} L${r.level}`}
        </span>
        <span className="intel-verdict dialog-scrooge">{verdict(r)}</span>
        <time title="Last completed strategy check, local time">{clock(r.evaluated_at_ms)}</time>
        <span className="treasury-asset-panel-chevron" aria-hidden="true" />
      </summary>
      {expanded && <div className="intel-grid">
        {r.daily_market && <section>
          <h4>Market Conditions</h4>
          {r.daily_market.directions.map((v,i) => <p key={i}>{["BTC trend · EMA50","Efficiency · ER20","Direction · ADX14"][i]} <b>{trend(v)}</b></p>)}
          <p>Volatility · RV20 <b>{r.daily_market.rv == null ? "Pending" : `${r.daily_market.rv.toFixed(2)}%`}</b></p>
          <p>Goal adjustment <b>{r.daily_market.adjustment == null ? "Pending" : `${r.daily_market.adjustment} pp`}</b></p>
        </section>}
        <section>
          <h4>{r.campaign_side ? `${r.campaign_side.toUpperCase()} campaign` : "No campaign"} <b>{r.completed}/{r.levels.length} used</b></h4>
          {r.campaign_side && <Levels ladder={r} negative={r.campaign_side === "buy"} />}
          <p>Sale trigger · 24h <b>{triggerLabel(r.next_trigger)}</b></p>
          {!!r.multiplier && r.adjusted != null && <p>SELL stake <b>{r.adjusted/r.multiplier}% × {r.multiplier} → {r.adjusted}%</b></p>}
          {r.multiplier && r.daily_market?.effects.map(e=><p key={e.label}>{e.label}<b>×{e.factor}</b></p>)}
          {r.sell_above != null && <p>Sell above <b>${number.format(r.sell_above)}</b></p>}
          {r.capacity != null && <p>Remaining <b>{number.format(Math.max(0, r.capacity - r.consumed))} / {number.format(r.capacity)} {asset}</b></p>}
        </section>
        <section>
          <h4>Bargain Capacity <b>{r.open} {r.limit == null ? "open · Sellable Only" : `/ ${r.limit} open`}</b></h4>
          {r.free_slots === 0 && <p>New SELLs paused. Existing Bargains remain active.</p>}
          {r.buyback_price != null && <p>{r.trigger_kind ?? "Buyback"} at <b>≤ ${number.format(r.buyback_price)}</b></p>}
          {r.limit != null && r.free_slots != null && (
            <div className="intel-capacity" aria-hidden="true">
              <span style={{ width: `${100-r.free_slots * 100 / r.limit}%` }} />
            </div>
          )}
          <p>Sellable <b className={sellable != null && sellable > 0 ? "value-positive" : undefined}>
            {sellable != null ? `${number.format(sellable)} ${asset}` : "Pending"}
          </b></p>
        </section>
        {dip && (
          <section>
            <h4>Accumulation <b>{dip.completed}/{dip.levels.length} used</b></h4>
            <Levels ladder={dip} negative />
            {dip.next && <>
              <p>Est. budget <b>${dip.next.budget.toFixed(2)}</b></p>
              {dip.next.buy_below != null && <p>Buy below <b>${number.format(dip.next.buy_below)}</b></p>}
            </>}
            {dip.cooldown_until_ms && <p>Cooldown until <b>{new Date(dip.cooldown_until_ms).toLocaleString()}</b></p>}
            {dip.completed > 0 && <p>{dip.rearm_started_at_ms ? "Confirming" : "Rearm"} <b>+{dip.recovery_pct}% from low, 24h ≥ {dip.signal_above_pct}% for {dip.confirmation_hours}h</b></p>}
          </section>
        )}
      </div>}
    </details>
  );
}
