import { type ComponentPropsWithoutRef, type ReactNode } from "react";
import { resultTone, type Reading } from "../../lib/financial-display";
import { Badge } from "./Surfaces";
import { FinancialValue } from "./Financial";

export function ScroogeMessage({ className = "sds-speech", ...props }: ComponentPropsWithoutRef<"p">) {
  return <p className={className} {...props} />;
}

// No healthy transport indicator. Callers supply a specific, actionable issue.
export function RiskNotice({ issue, urgent = false }: { issue?: string | null; urgent?: boolean }) {
  if (!issue) return null;
  return <p className="sds-notice" role={urgent ? "alert" : "status"}>{issue}</p>;
}

export function TradeDirection({ side }: { side: "long" | "short" }) {
  return <Badge>{side.toUpperCase()}</Badge>;
}

export function BargainProgress({ phase, next, distance, schedule, pullback }: {
  phase: string; next: string; distance: Reading; schedule?: string;
  pullback?: { value: number; threshold: number | null };
}) {
  if (pullback) return <small className="phase-reading">
    {next} · Pullback <FinancialValue unit="%" value={pullback.value} /> / <FinancialValue unit="%" value={pullback.threshold} />
    {pullback.threshold != null && pullback.threshold > 0 &&
      <progress aria-label="Pullback toward buyback" max={pullback.threshold} value={Math.max(0,pullback.value)} />}
  </small>;
  if (schedule) return <small className="phase-reading">
    {next} · {distance == null ? "Pending" : <><FinancialValue unit="%" value={distance} /> away</>}
    <span className="phase-next">{schedule}</span>
  </small>;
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

export function AssetRow({ asset, value, gain, onOpen, children, expanded }: {
  asset: string; value: Reading; gain: Reading; onOpen: () => void;
  children?: ReactNode; expanded?: boolean;
}) {
  if (children) return <button type="button" className="treasury-holding-toggle"
    data-gain={resultTone(gain)} aria-expanded={expanded} onClick={onOpen}>
    {children}
    <span className="treasury-holding-chevron" aria-hidden="true" />
  </button>;
  return <button type="button" className="sds-row sds-asset" data-gain={resultTone(gain)} onClick={onOpen}>
    <strong>{asset}</strong>
    <span><FinancialValue value={value} unit="USD" />
      <small>Total Gain <FinancialValue value={gain} unit="USD" outcome /></small>
    </span>
    <span aria-hidden="true">›</span>
  </button>;
}

export function LedgerEntry({ dateTime, timeLabel, source, children, map, ...props }: {
  dateTime?: string; timeLabel: string; source?: "Trade" | "Treasury"; children: ReactNode;
  map?: { href: string; subject: string };
} & ComponentPropsWithoutRef<"article">) {
  return <article className="sds-event" {...props}>
    <div className="log-line-meta">
      {dateTime && <time className="log-line-timestamp" dateTime={dateTime}>{timeLabel}</time>}
      {source && <span className={`ledger-source-badge ledger-source-badge-${source === "Trade" ? "trades" : "treasury"}`}>{source}</span>}
    </div>
    <div className="log-line-message">{children}</div>
    {map && <a href={map.href} aria-label={`Map: ${map.subject} · ${timeLabel}`}>Map ↗</a>}
  </article>;
}
