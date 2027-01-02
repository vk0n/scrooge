import { financialText, resultTone } from "../../lib/financial-display";
import styles from "./AssetMovement.module.css";

type Coin = {
  asset_symbol: string;
  quantity: number;
  is_dry_powder: boolean;
  rolling_24h_change_pct: number | null;
};

export function AssetMovement({holdings}: {holdings: Coin[]}) {
  const assets = holdings.filter(h => !h.is_dry_powder && h.quantity > 0);
  const changes = assets.flatMap(h => {
    const value = h.rolling_24h_change_pct;
    return value != null && Number.isFinite(value) ? [{symbol:h.asset_symbol, value}] : [];
  }).sort((a,b) => b.value - a.value || a.symbol.localeCompare(b.symbol));
  const up = changes.filter(c => c.value > 0).length;
  const down = changes.filter(c => c.value < 0).length;
  const flat = changes.length - up - down;
  const missing = assets.length - changes.length;
  const movers = [up ? changes[0] : null, down ? changes[changes.length - 1] : null];
  return <section className={styles.panel} aria-label="Asset movements over the last 24 hours">
    {!changes.length ? <p>{assets.length ? "No 24h readings available" : "No assets held"}</p> : <>
      <div className={styles.labels}>
        <b data-tone="profit">↑ {up} up</b>
        <span>24h</span>
        {flat > 0 && <span>{flat} flat</span>}
        <b data-tone="loss">{down} down ↓</b>
      </div>
      <div className={styles.track} aria-hidden="true">
        {up > 0 && <i data-tone="profit" style={{flex:up}} />}
        {flat > 0 && <i style={{flex:flat}} />}
        {down > 0 && <i data-tone="loss" style={{flex:down}} />}
      </div>
      {movers.map((coin,i) => coin && <div key={coin.symbol} className={styles.row}>
        <span>{i ? "Biggest fall" : "Biggest rise"}</span>
        <strong>{coin.symbol} <b data-tone={resultTone(coin.value)}>{financialText(coin.value,"%",true)}</b></strong>
      </div>)}
      {missing > 0 && <p>{missing} without a 24h reading</p>}
    </>}
  </section>;
}
