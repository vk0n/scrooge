import type { StatusPayload } from "./OfficePanel";

export function officeGreeting(data: StatusPayload) {
  if (data.warnings.length) return "I've flagged a problem in the Office.";
  const asset = data.symbol === "BTCUSDT" ? "Bitcoin" : data.symbol;
  const position = data.open_trade_info;
  const paused = data.trading_enabled === false;
  if (position) {
    const trade = asset ? `${asset} trade` : "trade";
    const leverage = data.leverage && data.leverage > 1 ? "leveraged " : "";
    const tail = position.trail_active || data.trailing_state?.trail_active;
    return (paused ? "I've paused new trades. " : "") +
      `I'm managing your ${leverage}${trade}.` + (tail ? " The Tail Guard is armed." : "");
  }
  if (paused) return "I've paused new trades.";
  return data.bot_status ? `I'm watching ${asset || "the market"} for an opportunity.` : "Here's my latest report.";
}

export function TradeState({ data }: { data: StatusPayload }) {
  const guard = data.futures_guard;
  if (guard?.pending) return <strong>{guard.pending} pending</strong>;
  if (guard?.issue || guard?.review) return <strong>Blocked</strong>;
  const code = data.bot_status?.code;
  if (data.trading_enabled === false || code === "resting") {
    return <strong aria-label="Resting · Trading paused">
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M19 16A9 9 0 0 1 8 4a9 9 0 1 0 11 12Z M14 4h6l-6 6h6" />
      </svg>
      Resting
    </strong>;
  }
  if (code === "looking_for_buy_opportunity" || code === "looking_for_sell_opportunity") {
    return <strong>
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <circle cx="10" cy="10" r="7" /><path d="m15 15 6 6" />
      </svg>
      {code === "looking_for_buy_opportunity" ? "Seeking Long" : "Seeking Short"}
    </strong>;
  }
  return <strong>{data.bot_status?.label ?? "Awaiting status"}</strong>;
}
