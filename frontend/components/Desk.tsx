"use client";

import { createContext, useContext, useEffect, useRef, useState, type ComponentPropsWithoutRef } from "react";
import type { StatusPayload } from "../app/dashboard/OfficePanel";
import type { PortfolioPayload } from "../app/treasury/TreasuryPanel";
import { fetchApi } from "../lib/api";
import { parseTimestampMs } from "../lib/datetime";
import { vaultReserve } from "../lib/vault-reserve";
import { ScroogeMessage } from "./ui/Scrooge";

export const Desk = createContext<{asset:string|null; bargain:string|null; map:boolean}|null>(null);
export const useDesk = () => useContext(Desk);

const PRICE_LIMIT = 180000;
export function usePriceIssue(timestamp: string | null | undefined, enabled: boolean) {
  const time = parseTimestampMs(timestamp);
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (!enabled) return;
    setNow(Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), 30000);
    return () => window.clearInterval(timer);
  }, [enabled]);
  if (!enabled) return null;
  if (!time) return "unverified";
  return now - time > PRICE_LIMIT ? "stale" : null;
}

export function PanelMessage({children, className = "dialog-scrooge", ...props}: ComponentPropsWithoutRef<"p">) {
  const text = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const node = text.current;
    const workspace = node?.closest<HTMLElement>(".workspace");
    if (!node || !workspace || typeof ResizeObserver === "undefined") return;
    // Measure only the natural text height; stretching the outer banner must
    // not prevent both panes from shrinking again when a message gets shorter.
    const align = () => {
      const heights = Array.from(workspace.querySelectorAll<HTMLElement>(".panel-message-text"), el => el.offsetHeight);
      workspace.style.setProperty("--message-height", `${Math.max(0, ...heights)}px`);
    };
    const observer = new ResizeObserver(align);
    observer.observe(node);
    return () => { observer.disconnect(); align(); };
  }, []);
  return <ScroogeMessage className={className} {...props}><span className="panel-message-text" ref={text}>{children}</span></ScroogeMessage>;
}

// The visible panel supplies the header. When hidden, refresh just the report,
// without mounting editors, history or other per-panel subscriptions.
export function useReport<T>(path:string, visible:boolean, current:T|null) {
  const [report,setReport] = useState<{data:T;at:number}>();
  const lastReceived = useRef(0);
  const [failed,setFailed] = useState(false);
  useEffect(()=>{
    if (current) {
      lastReceived.current = Date.now();
      setReport({data:current,at:lastReceived.current});
      setFailed(false);
    }
  },[current]);
  useEffect(()=>{
    if (visible) return;
    const controller = new AbortController();
    let timer:number;
    async function poll() {
      try {
        const data = await fetchApi<T>(path,{signal:controller.signal});
        if (controller.signal.aborted) return;
        lastReceived.current = Date.now();
        setReport({data,at:lastReceived.current});
        setFailed(false);
      } catch { if (!controller.signal.aborted) setFailed(true); }
      if (!controller.signal.aborted) timer = window.setTimeout(poll,60000);
    }
    // Switching panes should not fetch the same snapshot twice in a row.
    const remaining = 60000 - (Date.now() - lastReceived.current);
    if (remaining > 0) timer = window.setTimeout(poll, remaining);
    else void poll();
    return ()=>{controller.abort(); window.clearTimeout(timer);};
  },[path,visible]);
  return {report,failed};
}

export function Autopilot({office,treasury,open}:{
  office:StatusPayload|null;treasury:PortfolioPayload|null;
  open:(path:"/dashboard"|"/treasury")=>void;
}) {
  const [now,setNow] = useState(Date.now);
  const [since] = useState(Date.now);
  const details = useRef<HTMLDetailsElement>(null);
  useEffect(()=>{
    const timer=window.setInterval(()=>setNow(Date.now()),10000);
    const dismiss=(e:Event)=>{if(details.current && !details.current.contains(e.target as Node)) details.current.open=false;};
    document.addEventListener("pointerdown",dismiss);
    return ()=>{window.clearInterval(timer);document.removeEventListener("pointerdown",dismiss);};
  },[]);
  // Both trading panels supply reports for their tab controls even when hidden.
  const futures=useReport("/api/status",true,office);
  const spot=useReport("/api/portfolio",true,treasury);
  const f=futures.report?.data, s=spot.report?.data;
  const guard=f?.futures_guard;
  const reserve=s && vaultReserve(s.summary,s.exchange??null);
  const problems=(failed:boolean,received?:number)=>{
    if (failed || (!received && now-since>30000)) return "Report unavailable";
    if (received && now-received>120000) return "Report delayed";
    return "";
  };
  const officeProblem=problems(futures.failed,futures.report?.at) ||
    (f && f.trading_enabled && !parseTimestampMs(f.last_price_updated_at) ? "Price age unknown" : "");
  const spotProblem=problems(spot.failed,spot.report?.at);
  const rows=[
    {name:"Office",path:"/dashboard",
      issues:[officeProblem,guard?.issue,guard?.review,guard?.pending && `${guard.pending} pending`,...(f?.warnings??[])].filter(Boolean)},
    {name:"Treasury",path:"/treasury",
      issues:[spotProblem,s&&(!s.exchange?.is_balance_verified||s.exchange.is_stale)&&"Balance unverified",
        s?.exchange?.spot_execution_enabled && s.exchange.is_balance_verified && !s.exchange.can_trade && "Spot trading unavailable",
        reserve?.cashShortfall&&"Reserve shortfall",reserve?.fuelShortfall&&"Fee fuel shortfall",...(s?.warnings??[])].filter(Boolean)}
  ] as const;
  const count=rows.reduce((sum,r)=>sum+r.issues.length,0);
  return <div className="autopilot">
    {count>0 && <details ref={details} className="red-flags" onKeyDown={e=>{if(e.key==="Escape") e.currentTarget.open=false;}}>
      <summary>⚠ {count} · Review</summary>
      <div><strong>Needs your attention</strong>
        {rows.map(row=>row.issues.length>0 && <button type="button" key={row.name} onClick={()=>{
          if(details.current)details.current.open=false;
          open(row.path);
        }}><b>{row.name} →</b>{row.issues.map((issue,i)=><span key={i}>{issue}</span>)}</button>)}
      </div>
    </details>}
  </div>;
}
