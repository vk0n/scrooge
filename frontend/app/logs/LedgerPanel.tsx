"use client";

import { Pagination } from "../../components/ui/Pagination";
import { Fragment, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import Link from "next/link";
import { PanelMessage, useDesk } from "../../components/Desk";

import { useViews, usePanelActive } from "../../components/WorkspaceShell";
import { SegmentedControl } from "../../components/ui";
import { buildWebSocketUrl, fetchApi, handleWebSocketAuthClose } from "../../lib/api";
import { DISPLAY_TIMEZONE, formatDateTimeEu } from "../../lib/datetime";
import { splitResult } from "../../lib/ledger-display";

type LedgerScope = "all" | "trades" | "treasury";
type LedgerTone = "neutral" | "open" | "positive" | "negative";

type LedgerEntry = {
  entry_id: string;
  scope: "trades" | "treasury";
  timestamp: string | null;
  code: string;
  tone: LedgerTone;
  message: string;
  source_ref?:string;
  context?:{
    swing_id?:string;
    strategy_action_type?:string;
    reason?:{action_type?:string};
    settlement?:{swing_economics?:{status?:string}};
  };
};

type LedgerPayload = {
  scope: LedgerScope;
  entries: LedgerEntry[];
  returned_entries: number;
  total_entries: number;
  has_earlier: boolean;
  next_cursor: string | null;
  warnings?: string[];
};

const LEDGER_PAGE_SIZE = 30;
const POLL_MS = 60000;
const WS_RECONNECT_MS = 5000;

function classifyLegacyTone(message: string): LedgerTone {
  const normalized = message.trim().toLowerCase();
  if (normalized.includes("i have opened ")) return "open";
  if (normalized.includes("has been liquidated")) return "negative";
  if (normalized.includes("i have closed ") && normalized.includes("result: +")) return "positive";
  if (normalized.includes("i have closed ") && normalized.includes("result: -")) return "negative";
  return "neutral";
}

function entryTone(entry: LedgerEntry): LedgerTone {
  return entry.code === "legacy_log" ? classifyLegacyTone(entry.message) : entry.tone;
}

function bargainAction({scope,code,context}: LedgerEntry) {
  if (scope !== "treasury" || (code !== "treasury_sell" && code !== "treasury_buy")) return;
  if (context?.settlement?.swing_economics?.status === "closed") return "close";
  return context?.reason?.action_type || context?.strategy_action_type;
}

export default function LedgerPanel(): JSX.Element {
  const active = usePanelActive();
  const desk = useDesk();
  const views = useViews();
  const [saved] = useState(() => views.current.ledger);
  const [query,setQuery]=useState(saved?.query ?? "");
  const [search,setSearch]=useState(query.trim());
  const [toneFilter,setToneFilter]=useState(saved?.toneFilter ?? "");
  const filtered=!!(search||toneFilter);
  const [newer,setNewer]=useState<LedgerPayload|null>(null);
  const [scope, setScope] = useState<LedgerScope>(saved?.scope ?? "all");
  const [data, setData] = useState<LedgerPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [cursorHistory, setCursorHistory] = useState<Array<string | null>>(saved?.cursors ?? [null]);
  const [pageIndex, setPageIndex] = useState(saved?.page ?? 0);
  const displayedPage = useRef(pageIndex);
  const logBoxRef = useRef<HTMLDivElement | null>(null);
  const pendingScrollTargetRef = useRef<"top" | "bottom" | null>(null);
  useLayoutEffect(() => {
    const node = logBoxRef.current;
    if (!active || !node || !data) return;
    const rows = Array.from(node.querySelectorAll<HTMLElement>("[data-entry]"));
    let width = node.clientWidth;
    const restore = () => {
      const previous = views.current.ledger;
      if (pendingScrollTargetRef.current || !previous?.anchor || !node.clientHeight) return;
      const row = rows.find(item => item.dataset.entry === previous.anchor);
      if (!row) return;
      // The same message can wrap to a much shorter block in landscape.
      const offset = Math.max(previous.offset, 2 - row.offsetHeight);
      node.scrollTop += row.getBoundingClientRect().top - node.getBoundingClientRect().top - offset;
    };
    const remember = () => {
      if (!node.clientHeight || width !== node.clientWidth) return;
      const top = node.getBoundingClientRect().top;
      const row = rows.find(item => item.getBoundingClientRect().bottom > top);
      views.current.ledger = {scope,query:search,toneFilter,cursors:cursorHistory,page:displayedPage.current,
        anchor:row?.dataset.entry,offset:row ? row.getBoundingClientRect().top-top : 0};
    };
    restore();
    remember();
    const observer = new ResizeObserver(() => {
      if (!node.clientWidth || width === node.clientWidth) return;
      width = node.clientWidth;
      restore();
      remember();
    });
    observer.observe(node);
    node.addEventListener("scroll",remember);
    return () => { observer.disconnect(); node.removeEventListener("scroll",remember); };
  }, [active,data,scope,search,toneFilter,cursorHistory,views]);
  const liveUpdatesRef = useRef(0);
  const currentCursor = cursorHistory[pageIndex] ?? null;
  const firstId=useRef<string>();
  firstId.current=data?.entries[0]?.entry_id;
  const resetPages = useCallback(() => {
    views.current.ledger = undefined;
    setPageIndex(0);
    displayedPage.current = 0;
    setCursorHistory([null]);
    setNewer(null);
    setData(null);
    pendingScrollTargetRef.current="top";
  }, [views]);
  useEffect(()=>{
    if(query.trim()===search)return;
    const timer=window.setTimeout(()=>{resetPages();setSearch(query.trim());},300);
    return ()=>window.clearTimeout(timer);
  },[query,search,resetPages]);
  const show = useCallback((payload:LedgerPayload)=>{
    if (!currentCursor && !pendingScrollTargetRef.current && (logBoxRef.current?.scrollTop??0)>40 && firstId.current &&
      payload.entries[0]?.entry_id!==firstId.current) {
      setNewer(payload);
    } else {setNewer(null);setData(payload);displayedPage.current = pageIndex;}
  },[currentCursor,pageIndex]);

  const loadLedger = useCallback(async (cursor: string | null, signal: AbortSignal, silent = false): Promise<void> => {
    if (!silent) setLoading(true);
    const liveUpdates = liveUpdatesRef.current;
    const superseded = () => signal.aborted || liveUpdates !== liveUpdatesRef.current;
    const params = new URLSearchParams({ scope, limit: String(LEDGER_PAGE_SIZE) });
    if (cursor) params.set("cursor", cursor);
    if (search) params.set("search",search);
    if (toneFilter) params.set("tone",toneFilter);
    try {
      const payload = await fetchApi<LedgerPayload>(`/api/ledger?${params.toString()}`, { signal });
      if (superseded()) return;
      show(payload);
      setError(null);
    } catch (err) {
      if (!superseded()) {
        setError(err instanceof Error ? err.message : "Failed to load the Ledger");
        pendingScrollTargetRef.current = null;
        setPageIndex(displayedPage.current);
      }
    } finally {
      if (!silent && !superseded()) setLoading(false);
    }
  }, [scope,search,toneFilter,show]);

  useEffect((): (() => void) => {
    if (!active) return () => undefined;
    document.body.classList.add("logs-page-active");
    return () => document.body.classList.remove("logs-page-active");
  }, [active]);

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    void loadLedger(currentCursor, controller.signal);
    return () => controller.abort();
  }, [active, currentCursor, loadLedger]);

  useEffect((): (() => void) => {
    if (!active || pageIndex !== 0 || filtered) {
      setWsConnected(false);
      return () => undefined;
    }
    setWsConnected(false);
    let closedByUser = false;
    let reconnectTimer: number | null = null;
    let socket: WebSocket | null = null;
    const connect = (): void => {
      const wsUrl = buildWebSocketUrl("/ws/ledger", {
        scope,
        limit: String(LEDGER_PAGE_SIZE),
      });
      if (!wsUrl) return;
      socket = new WebSocket(wsUrl);
      socket.onopen = () => {
        if (!closedByUser) setWsConnected(true);
      };
      socket.onmessage = (event: MessageEvent<string>) => {
        if (closedByUser) return;
        try {
          const payload = JSON.parse(event.data) as { type?: string; data?: LedgerPayload };
          if (payload.type === "ledger" && payload.data) {
            liveUpdatesRef.current += 1;
            show(payload.data);
            setError(null);
            setLoading(false);
          }
        } catch {
          // Keep fallback polling active when a malformed frame arrives.
        }
      };
      socket.onclose = ({ code }) => {
        if (closedByUser || handleWebSocketAuthClose(code)) return;
        setWsConnected(false);
        reconnectTimer = window.setTimeout(connect, WS_RECONNECT_MS);
      };
      socket.onerror = () => {
        if (!closedByUser) setWsConnected(false);
      };
    };
    connect();
    return () => {
      closedByUser = true;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      if (socket && socket.readyState < WebSocket.CLOSING) socket.close();
    };
  }, [active, scope, pageIndex, filtered,show]);

  useEffect((): (() => void) => {
    if (!active || wsConnected || pageIndex !== 0) return () => undefined;
    const controller = new AbortController();
    const intervalId = window.setInterval(() => void loadLedger(null, controller.signal, true), POLL_MS);
    return () => {
      controller.abort();
      window.clearInterval(intervalId);
    };
  }, [active, wsConnected, pageIndex, loadLedger]);

  useEffect(() => {
    const target = pendingScrollTargetRef.current;
    const node = logBoxRef.current;
    if (!target || !node) return;
    pendingScrollTargetRef.current = null;
    requestAnimationFrame(() => {
      node.scrollTop = target === "bottom" ? node.scrollHeight : 0;
    });
  }, [data]);

  const hasNewerEntries = pageIndex > 0;
  const hasOlderEntries = Boolean(data?.has_earlier && data.next_cursor);

  return (
    <section className="panel page-shell logs-page-panel">
      <PanelMessage className={`dialog-scrooge${error ? " dialog-scrooge-error" : ""}`} role="status">
        {error ? "I couldn't refresh the Ledger." : loading ? "I'm opening the Ledger."
          : hasNewerEntries ? `I've turned to page ${pageIndex+1}.`
          : filtered ? "I'm checking the whole Ledger for matches."
          : "I record every important event here."}
      </PanelMessage>
      <div className="ledger-scope-switch">
        <SegmentedControl<LedgerScope> label="Ledger entries" value={scope}
          options={[{value:"all",label:"All"},{value:"trades",label:"Trades"},{value:"treasury",label:"Treasury"}]}
          onChange={value => { setScope(value); resetPages(); }} />
      </div>
      {desk && <div className="desk-tools">
        <input type="search" className="desk-search" aria-label="Search Ledger" placeholder="Search all pages" maxLength={100}
          value={query} onChange={e=>setQuery(e.target.value)}/>
        <select aria-label="Filter event tone" value={toneFilter} onChange={e=>{resetPages();setToneFilter(e.target.value);}}>
          <option value="">All events</option><option value="open">Openings</option><option value="positive">Positive</option>
          <option value="negative">Negative</option><option value="neutral">Neutral</option>
        </select>
        {desk.asset && <button type="button" onClick={()=>setQuery(desk.asset!)}>{desk.asset}</button>}
        <small>{DISPLAY_TIMEZONE}</small>
        {newer && !loading && !pageIndex && <button type="button" onClick={()=>{pendingScrollTargetRef.current="top";setData(newer);setNewer(null);}}>↑ New entries</button>}
      </div>}
      {data?.warnings?.length ? (
        <ul className="warning-list">
          {data.warnings.map((warning) => <li key={warning}>{warning}</li>)}
        </ul>
      ) : null}
      {data ? (
        <>
          <div ref={logBoxRef} className="log-box log-feed log-box-newest-first">
            {data.entries.length ? data.entries.map((entry,index) => {
              const tone = entryTone(entry);
              const message = splitResult(entry.message);
              const stamp=formatDateTimeEu(entry.timestamp,entry.timestamp??"Unknown date");
              const day=stamp.slice(0,10);
              const previous=data.entries[index-1];
              const id=entry.context?.swing_id || entry.source_ref?.match(/^spot_(?:adaptive|armed):(.+)$/)?.[1];
              return (
                <Fragment key={entry.entry_id}>
                {desk && (!previous || formatDateTimeEu(previous.timestamp).slice(0,10)!==day) && <strong className="ledger-date">{day}</strong>}
                <article data-entry={entry.entry_id} className={`log-line log-line-${tone}`} data-bargain-action={bargainAction(entry)}>
                  <span className="log-line-meta">
                    {entry.timestamp ? (
                      <span className="log-line-timestamp">{desk ? stamp.slice(11) : `[${stamp}]`}</span>
                    ) : null}
                    {scope === "all" ? (
                      <span className={`ledger-source-badge ledger-source-badge-${entry.scope}`}>
                        {entry.scope === "trades" ? "Trade" : "Treasury"}
                      </span>
                    ) : null}
                  </span>
                  <span className="log-line-message">
                    {message.lead}
                    {message.result ? (
                      <>
                        <span className={`log-line-result log-line-result-${tone}`}>{message.result}</span>
                      </>
                    ) : null}
                    {desk && id && <Link prefetch={false} href={`/chart?bargain=${encodeURIComponent(id)}`}> Map ↗</Link>}
                    {desk && entry.scope==="trades" && entry.timestamp && <Link prefetch={false} href={`/chart?at=${encodeURIComponent(entry.timestamp)}`}> Futures Map ↗</Link>}
                  </span>
                </article>
                </Fragment>
              );
            }) : <p className="ledger-empty-state">{filtered?"No matching entries.":"No entries in this ledger yet."}</p>}
          </div>
          <Pagination label="Ledger pages" loading={loading}
            start={displayedPage.current * LEDGER_PAGE_SIZE + 1}
            end={displayedPage.current * LEDGER_PAGE_SIZE + data.returned_entries}
            total={data.total_entries}
            previous={hasNewerEntries ? () => {
              pendingScrollTargetRef.current = "bottom";
              setPageIndex(current => Math.max(0, current - 1));
            } : undefined}
            first={() => {
              pendingScrollTargetRef.current = "top";
              setPageIndex(0);
            }}
            next={hasOlderEntries ? () => {
              if (!data.next_cursor) return;
              pendingScrollTargetRef.current = "top";
              setCursorHistory(current => [...current.slice(0, pageIndex + 1), data.next_cursor]);
              setPageIndex(current => current + 1);
            } : undefined}
          />
        </>
      ) : null}
    </section>
  );
}
