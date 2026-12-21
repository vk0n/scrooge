import { useEffect, useState } from "react";

type Ladder = { levels: number[]; completed: number };
type Assessment = Ladder & {
  status: "ready";
  evaluated_at_ms: number;
  expires_at_ms: number;
  signal: "buy" | "sell" | "hold";
  level: number;
  campaign_side: "buy" | "sell" | null;
  capacity: number | null;
  consumed: number;
  sellable: number | null;
  sell_above: number | null;
  open: number;
  limit: number | null;
  buyback_id: string | null;
  buyback_price: number | null;
  marked_id: string | null;
  reverse_level: number;
  block: string | null;
  last_action: "open" | "close" | "accumulate_asset" | null;
  awaiting_close: boolean;
  accumulation?: Ladder & {
    spendable: number;
    buy_below: number | null;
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
const blocks: Record<string, string> = {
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
const shortId = (id: string) => "#" + id.slice(-6).toUpperCase();
const needsReset = (r: Assessment) => r.campaign_side === "sell" && (
  r.completed >= r.levels.length || (r.capacity != null && r.capacity <= r.consumed)
);

function nextSignal(r: Assessment): string {
  const used = r.campaign_side === "sell" ? r.completed : 0;
  if (needsReset(r)) return "Reset on BUY L1";
  return `SELL L${used + 1} (+${r.levels[used]}%)`;
}

function verdict(r: Assessment): string {
  if (r.block && blocks[r.block]) return blocks[r.block];
  if (r.block === "sell_level_price_not_improved" && r.sell_above != null)
    return `I need a better sale price than $${number.format(r.sell_above)}.`;
  if (r.block === "accumulation_price_improvement_not_reached" && r.accumulation?.buy_below != null)
    return `I’ll consider adding coins below $${number.format(r.accumulation.buy_below)}.`;
  if (r.awaiting_close) return "I have a close to review on the next pass.";
  if (r.marked_id)
    return `I’ve marked ${shortId(r.marked_id)} for cleanup on BUY L${r.reverse_level} or higher.`;
  if (r.block === "max_open_bargains_per_asset") return "I passed on this sale. All Bargain slots are taken.";
  if (r.last_action === "accumulate_asset") return "I bought more coins with spendable cash.";
  if (r.last_action === "close") return "I closed a Bargain on this check.";
  if (r.signal === "buy" && r.accumulation) {
    const { levels, completed } = r.accumulation;
    return completed >= levels.length
      ? "I’ve used every dip level. I’m waiting for a recovery."
      : `I’m watching for a ${levels[completed]}% dip to add more coins.`;
  }
  if (r.signal === "buy") return "A BUY signal resets my sale campaign. It doesn’t open a Bargain.";
  if (r.limit != null && r.open >= r.limit) return "All Bargain slots are taken. I’m watching for a close.";
  if (needsReset(r)) return "I’ve used this campaign. A BUY signal resets it.";
  if (r.sellable === 0) return "I have no coins available for a new sale.";
  if (r.signal === "sell" && r.completed >= r.level)
    return `I’ve used this level. Next up: ${nextSignal(r)}.`;
  return `I’m watching for ${nextSignal(r)}${r.buyback_price ? " or a buyback" : ""}.`;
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

export function AssetIntelligence({ asset, reading, enabled }: {
  asset: string; reading?: StrategyReading; enabled: boolean;
}) {
  const expiry = reading?.status === "ready" ? reading.expires_at_ms : null;
  const [expanded, setExpanded] = useState(false);
  const [expired, setExpired] = useState<number | null>(null);
  useEffect(() => {
    if (!expiry) return;
    const timer = window.setTimeout(() => setExpired(expiry), Math.max(0, expiry - Date.now()));
    return () => window.clearTimeout(timer);
  }, [expiry]);

  if (!enabled || !reading || reading.status !== "ready" || expired === expiry) {
    const status = !enabled ? "disabled" : reading?.status === "ready" ? "stale" : reading?.status ?? "unavailable";
    return (
      <div className="asset-intel intel-muted">
        <strong>Treasury Intelligence</strong>
        <span>{unavailable[status]}</span>
      </div>
    );
  }
  const r = reading;
  const dip = r.accumulation;
  const buy = r.campaign_side === "buy";
  const paused = ["fully_protected", "trading_objective_unset", "invalid_policy"].includes(r.block ?? "");
  return (
    <details className="asset-intel" open={expanded} onToggle={event => setExpanded(event.currentTarget.open)}>
      <summary>
        <strong>Treasury Intelligence</strong>
        <span className="intel-signal" data-side={r.signal}>
          {r.signal === "hold" ? "Neutral" : `${r.signal.toUpperCase()} L${r.level}`}
        </span>
        <span className="intel-verdict">{verdict(r)}</span>
        <time title="Last strategy check, local time">{clock(r.evaluated_at_ms)}</time>
        <span className="treasury-asset-panel-chevron" aria-hidden="true" />
      </summary>
      <div className="intel-grid">
        <section>
          <h4>{buy ? "BUY" : "SELL"} campaign <b>{r.completed}/{r.levels.length} used</b></h4>
          <Levels ladder={r} negative={buy} />
          <p>24h trigger <b>{paused ? "Paused" : nextSignal(r)}</b></p>
          {!needsReset(r) && r.sell_above != null && <p>Sell above <b>${number.format(r.sell_above)}</b></p>}
          {r.capacity != null && <p>Remaining <b>{number.format(Math.max(0, r.capacity - r.consumed))} / {number.format(r.capacity)} {asset}</b></p>}
        </section>
        <section>
          <h4>Bargain slots <b>{r.limit == null ? `${r.open} open` : `${r.open}/${r.limit} used`}</b></h4>
          {r.limit != null && (
            <div className="intel-capacity" aria-hidden="true">
              <span style={{ width: `${Math.min(100, r.open * 100 / r.limit)}%` }} />
            </div>
          )}
          {r.sellable != null && <p>Sellable <b>{number.format(r.sellable)} {asset}</b></p>}
          {r.buyback_id && r.buyback_price != null && <p>Buyback {shortId(r.buyback_id)} <b>${number.format(r.buyback_price)}</b></p>}
          {r.marked_id && <p>Cleanup {shortId(r.marked_id)} <b>BUY L{r.reverse_level}+</b></p>}
        </section>
        {dip && (
          <section>
            <h4>Accumulation <b>{dip.completed}/{dip.levels.length} used</b></h4>
            <Levels ladder={dip} negative />
            <p>Spendable at check <b>${dip.spendable.toFixed(2)}</b></p>
            {dip.completed < dip.levels.length && <p>Next 24h dip <b>{paused ? "Paused" : `-${dip.levels[dip.completed]}%`}</b></p>}
            {dip.buy_below != null && dip.completed < dip.levels.length && <p>Buy below <b>${number.format(dip.buy_below)}</b></p>}
            {dip.cooldown_until_ms && <p>Cooldown until <b>{new Date(dip.cooldown_until_ms).toLocaleString()}</b></p>}
            {dip.completed > 0 && <p>{dip.rearm_started_at_ms ? "Confirming" : "Rearm"} <b>+{dip.recovery_pct}% from low, 24h ≥ {dip.signal_above_pct}% for {dip.confirmation_hours}h</b></p>}
          </section>
        )}
      </div>
    </details>
  );
}
