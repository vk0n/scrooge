import type { computeTradeProgress } from "../../lib/trade-progress";
import styles from "./TradeProgress.module.css";

type Progress = NonNullable<ReturnType<typeof computeTradeProgress>>;
type Props = { progress: Progress; formatPrice: (price: number | null) => string };

function distance(level: number, now: number) {
  const pct = Math.abs(level / now - 1) * 100;
  return pct === 0 ? "At level" : `${pct < 0.001 ? "<0.001" : pct.toFixed(pct < 0.1 ? 3 : 2)}% away`;
}

export function TradeProgress({ progress: p, formatPrice, compact = false }: Props & { compact?: boolean }) {
  const trailing = p.mode === "trail";
  const at = p.currentPercent;
  const track = (
      <span key={p.mode} className={styles.track} aria-hidden="true">
        <span className={styles.risk} style={{ width: `${p.origin}%` }} />
        {at !== null && <span className={styles.fill} style={{
          left: `${Math.min(at, p.origin)}%`, right: `${100 - Math.max(at, p.origin)}%`
        }} />}
        {p.entryPercent !== null && <>
          <span className={styles.entry} style={{ left: `${p.entryPercent}%` }} />
          {!compact && <span className={styles.caption} style={{ left: `clamp(20px, ${p.entryPercent}%, 100% - 20px)` }}>Entry</span>}
        </>}
        {at !== null && <span className={styles.price} style={{ left: `${at}%` }} />}
      </span>
  );
  if (compact) return <span className={`${styles.card} ${styles.compact}`} data-tone={p.tone} data-mode={p.mode}
    role="img" aria-label={`${trailing ? "Tail Guard" : "Trade Progress"}: ${formatPrice(p.now)}, ${p.startLabel} ${formatPrice(p.start)}, ${p.endLabel} ${formatPrice(p.end)}`}>
    {track}
  </span>;
  return (
    <section className={`trade-progress-card ${styles.card}`} data-tone={p.tone} data-mode={p.mode}
      aria-label={trailing ? "Trade Progress · Tail Guard" : "Trade Progress"}>
      <div className={styles.header}>
        <span>{trailing ? "Tail Guard" : "Trade Progress"}</span>
        <strong>{formatPrice(p.now)}</strong>
      </div>
      {track}
      <div className={styles.levels}>
        {[p.start, p.end].map((level, i) => (
          <div key={i}>
            <span className={styles.label}>
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                strokeWidth="1.8" strokeLinejoin="round" strokeLinecap="round" aria-hidden="true">
                {i === 0 ? <path d="M12 2 4 5v6q0 7 8 11 8-4 8-11V5Z M9 12l2 2 4-5" />
                  : <path d="M5 22V3m0 1q3-3 7 0t7 0v10q-3 3-7 0t-7 0" />}
              </svg>
              {i === 0 ? p.startLabel : p.endLabel}
            </span>
            <b>{formatPrice(level)}</b>
            {p.now !== null && <small>{distance(level, p.now)}</small>}
          </div>
        ))}
      </div>
    </section>
  );
}
