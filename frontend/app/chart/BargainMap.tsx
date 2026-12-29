import { useEffect, useState } from "react";
import { fetchApi } from "../../lib/api";

type Snapshot = {
  symbol:string; active:boolean; phase:string|null; trigger:number|null; trigger_label:string;
  events:{label:string; at:number; price:number}[];
};
const price = (value:number) => `$${value.toLocaleString("en-US",{maximumFractionDigits:8})}`;
const time = (ms:number) => new Date(ms).toISOString().slice(0,19).replace("T"," ")+" UTC";
const colors:Record<string,string> = {SELL:"#ef9189", BUY:"#7ce1bd", Armed:"#c5a5fa", Peak:"#efc76b"};

export default function BargainMap({id}:{id:string}) {
  const [data,setData] = useState<Snapshot>();
  const [error,setError] = useState(false);
  useEffect(()=>{
    let disposed = false;
    let timer:number|undefined;
    async function load() {
      try {
        const value = await fetchApi<Snapshot>(`/api/portfolio/bargains/${encodeURIComponent(id)}/map`);
        if (disposed) return;
        setData(value);
        setError(false);
        if (!value.active) return;
      } catch { if (!disposed) setError(true); }
      if (!disposed) timer=window.setTimeout(load,60000);
    }
    void load();
    return ()=>{ disposed=true; window.clearTimeout(timer); };
  },[id]);
  if(!data) return <p>{error?"Bargain unavailable.":"Opening Market Map…"}</p>;
  const {events,trigger} = data;
  const values = events.map(e=>e.price);
  if(trigger!=null) values.push(trigger);
  const low = Math.min(...values), high = Math.max(...values);
  const y = (v:number) => high===low ? 124 : 202-156*(v-low)/(high-low);
  const start = events[0].at, end = events[events.length-1].at;
  const x = (t:number) => end===start ? 340 : 40+600*(t-start)/(end-start);
  return <section className="market-map-workspace" aria-label="Bargain Timeline">
    <header><a href="/treasury">← Treasury</a> · <a href="/chart">Futures Map</a>
      <h2>{data.symbol} · {data.active ? data.phase ?? "Open" : "Closed"}</h2>
      <p>Bargain #{id.slice(-8)} · Recorded events</p>
      {error && <p role="alert">Refresh failed. Showing the last snapshot.</p>}
    </header>
    <svg viewBox="0 0 680 250" width="100%" role="img" aria-label="Recorded prices over time">
      {trigger!=null && <g stroke="#efc76b"><line x1="10" x2="670" y1={y(trigger)} y2={y(trigger)} strokeDasharray="6 5"/></g>}
      {events.map((e,i)=><g key={i} fill={colors[e.label] ?? "#90bff8"}>
        <title>{`${e.label} · ${price(e.price)} · ${time(e.at)}`}</title>
        <circle cx={x(e.at)} cy={y(e.price)} r="6"/>
        <text x={x(e.at)} y={y(e.price)-12} textAnchor="middle" fontSize="14">{i+1}</text>
      </g>)}
      <text x="10" y="239" fill="#aab9ca">{time(start)}</text>
      {end>start && <text x="670" y="239" textAnchor="end" fill="#aab9ca">{time(end)}</text>}
    </svg>
    {trigger!=null && <strong style={{color:"#efc76b"}}>{data.trigger_label} ≤ {price(trigger)}</strong>}
    <ol>{events.map((e,i)=><li key={i}><strong style={{color:colors[e.label]}}>{e.label} · {price(e.price)}</strong> · {time(e.at)}</li>)}</ol>
  </section>;
}
