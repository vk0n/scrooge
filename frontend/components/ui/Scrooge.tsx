import { type ReactNode } from "react";
import { resultTone, type Reading } from "../../lib/financial-display";
import { Badge } from "./Surfaces";
import { FinancialValue } from "./Financial";

export function ScroogeMessage({ children }: { children: ReactNode }) {
  return <p className="sds-speech">{children}</p>;
}

// No healthy transport indicator. Callers supply a specific, actionable issue.
export function RiskNotice({ issue, urgent = false }: { issue?: string | null; urgent?: boolean }) {
  if (!issue) return null;
  return <p className="sds-notice" role={urgent ? "alert" : "status"}>{issue}</p>;
}

export function TradeDirection({ side }: { side: "long" | "short" }) {
  return <Badge>{side.toUpperCase()}</Badge>;
}

export function BargainProgress({ phase, next, distance }: {
  phase: string; next: string; distance: Reading;
}) {
  return <div className="sds-row">
    <Badge>{phase}</Badge>
    <span>{next} · <FinancialValue unit="%" value={distance} /></span>
  </div>;
}

export function PerformanceSummary({ result, closed, successRate }: {
  result: Reading; closed: Reading; successRate: Reading;
}) {
  return <dl className="sds-summary">
    <div><dt>Result</dt><dd><FinancialValue value={result} unit="USD" outcome /></dd></div>
    <div><dt>Closed Trades</dt><dd><FinancialValue value={closed} unit="count" /></dd></div>
    <div><dt>Success Rate</dt><dd><FinancialValue value={successRate} unit="%" /></dd></div>
  </dl>;
}

export function AssetRow({ asset, value, gain, onOpen }: {
  asset: string; value: Reading; gain: Reading; onOpen: () => void;
}) {
  return <button type="button" className="sds-row sds-asset" data-gain={resultTone(gain)} onClick={onOpen}>
    <strong>{asset}</strong>
    <span><FinancialValue value={value} unit="USD" />
      <small>Total Gain <FinancialValue value={gain} unit="USD" outcome /></small>
    </span>
    <span aria-hidden="true">›</span>
  </button>;
}

export function LedgerEntry({ dateTime, timeLabel, source, children, map }: {
  dateTime: string; timeLabel: string; source: "Trade" | "Treasury"; children: ReactNode;
  map?: { href: string; subject: string };
}) {
  return <article className="sds-event">
    <div className="sds-row">
      <time dateTime={dateTime}>{timeLabel}</time><Badge>{source}</Badge>
    </div>
    <div>{children}</div>
    {map && <a href={map.href} aria-label={`Map: ${map.subject} · ${timeLabel}`}>Map ↗</a>}
  </article>;
}
