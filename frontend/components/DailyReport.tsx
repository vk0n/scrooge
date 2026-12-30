"use client";

import { useEffect, useRef, useState } from "react";
import { dailyQuery, fetchApi } from "../lib/api";
import { dailyActivity } from "../lib/daily_report";

type Report = {
  date: string;
  latest: string;
  office: { opened:number; closed:number; net:number|null };
  treasury: {
    opened:number; closed:number; value:number|null;
    change:number|null; change_pct:number|null; hodl_edge_change:number|null;
    previous_ms:number|null; latest_ms:number|null; capital_changed:boolean;
  };
  alerts: {code:string; count:number}[];
};

const usd = new Intl.NumberFormat("en-US",{style:"currency",currency:"USD"});
const dateFormat = new Intl.DateTimeFormat("en-GB",{day:"numeric",month:"short",year:"numeric",timeZone:"UTC"});
const money = (n:number|null) => n===null ? "—" : usd.format(n);
const signed = (n:number|null) => (n!==null && n>0 ? "+" : "") + money(n);
const tone = (n:number|null) => !n ? "" : n>0 ? "value-positive" : "value-negative";
const shift = (day:string, days:number) => new Date(Date.parse(day)+days*86400000).toISOString().slice(0,10);

function ReportBody({report}:{report:Report}) {
  const {office,treasury:t,alerts} = report;
  const total = alerts.reduce((sum,item)=>sum+item.count,0);
  const pct = t.change_pct;
  const trades = dailyActivity("Trade", office);
  const bargains = dailyActivity("Bargain", t);
  return <>
    <div className="dialog-scrooge daily-intro">
      {report.date===report.latest && <p>Good morning, Boss.</p>}
      {trades && <p><strong>Office:</strong> {trades}</p>}
      {bargains && <p><strong>Treasury:</strong> {bargains}</p>}
      {!trades && !bargains && <p>It was a quiet day.</p>}
    </div>
    <section>
      <h3>Office <strong className={tone(office.net)}>{signed(office.net)}</strong></h3>
      <small>Net PnL · closed Trades</small>
    </section>
    <section>
      <h3>Treasury <strong>{money(t.value)}</strong></h3>
      <div className="daily-line">Value change <b className={tone(t.change)}>{signed(t.change)}{pct!==null && ` · ${pct>0?"+":""}${pct.toFixed(2)}%`}</b></div>
      {t.hodl_edge_change!==null && <div className="daily-line">Change vs HODL <b className={tone(t.hodl_edge_change)}>{signed(t.hodl_edge_change)}</b></div>}
      {t.capital_changed && <small>Value change includes changes in invested capital.</small>}
      <small>{t.previous_ms && t.latest_ms
        ? `UTC marks: ${new Date(t.previous_ms).toISOString().slice(11,16)} prior → ${new Date(t.latest_ms).toISOString().slice(11,16)}`
        : "Daily comparison unavailable · missing snapshot"}</small>
    </section>
    {total>0 && <details><summary>Alerts recorded · {total}</summary>
      {alerts.map(item=><div className="daily-line" key={item.code}>{item.code?.replaceAll("_"," ") || "System alert"} <b>×{item.count}</b></div>)}
    </details>}
  </>;
}

export default function DailyReport() {
  const modal = useRef<HTMLDialogElement>(null);
  const [day,setDay] = useState<string|null>(null);
  const [report,setReport] = useState<Report|null>(null);
  const [failed,setFailed] = useState(false);
  const [attempt,retry] = useState(0);
  useEffect(()=>{
    if (dailyQuery()) setDay(new URLSearchParams(window.location.search).get("daily"));
  },[]);
  useEffect(()=>{
    if (day===null) return;
    const controller = new AbortController();
    modal.current?.showModal();
    setReport(null);
    setFailed(false);
    void fetchApi<Report>("/api/notifications/daily"+(day?`?day=${day}`:""),{signal:controller.signal})
      .then(data=>{if(!controller.signal.aborted)setReport(data);})
      .catch(()=>{if(!controller.signal.aborted)setFailed(true);});
    return ()=>controller.abort();
  },[day,attempt]);

  function close() {
    setDay(null);
    setReport(null);
    const url=new URL(window.location.href);
    if (url.searchParams.has("daily")) {
      url.searchParams.delete("daily");
      window.history.replaceState(null,"",url);
    }
  }

  return <>
    <button className="nav-service-btn daily-open" type="button" title="Daily Report" aria-label="Daily Report"
      aria-haspopup="dialog" onClick={()=>setDay("")}>
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden="true">
        <rect x="4" y="3" width="16" height="18" rx="2"/><path d="M8 8h8M8 12h8M8 16h4"/>
      </svg>
    </button>
    <dialog className="daily-report" ref={modal} aria-labelledby="daily-heading" onClose={close}
      onClick={e=>{if(e.target===modal.current)modal.current?.close();}}>
      <article>
        <header><h2 id="daily-heading">Daily Report</h2>
          <button type="button" aria-label="Close report" onClick={()=>modal.current?.close()}>×</button>
        </header>
        {report ? <>
          <div className="daily-dates">
            <button type="button" aria-label="Previous day" onClick={()=>setDay(shift(report.date,-1))}>‹</button>
            <time>{dateFormat.format(new Date(report.date))} · UTC</time>
            <button type="button" aria-label="Next day" disabled={report.date>=report.latest} onClick={()=>setDay(shift(report.date,1))}>›</button>
          </div>
          <ReportBody report={report}/>
        </> : failed ? <p role="alert">Report unavailable. <button onClick={()=>retry(n=>n+1)}>Retry</button></p>
          : <p role="status">Opening the report…</p>}
      </article>
    </dialog>
  </>;
}
