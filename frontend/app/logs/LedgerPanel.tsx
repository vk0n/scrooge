"use client";

import { Fragment, useCallback, useEffect, useRef, useState } from "react";
import { useDesk } from "../../components/Desk";

import { usePanelActive } from "../../components/WorkspaceShell";
import { buildWebSocketUrl, fetchApi, handleWebSocketAuthClose } from "../../lib/api";
import { DISPLAY_TIMEZONE, formatDateTimeEu } from "../../lib/datetime";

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

function splitResult(message: string): { lead: string; result: string | null } {
  const resultMatch = /(.*?)(Result:\s*[^\n]+)$/i.exec(message);
  return {
    lead: resultMatch ? (resultMatch[1] ?? "").trimEnd() : message,
    result: resultMatch ? (resultMatch[2] ?? null) : null,
  };
}

export default function LedgerPanel(): JSX.Element {
  const active = usePanelActive();
  const desk = useDesk();
  const [query,setQuery]=useState("");
  const [search,setSearch]=useState("");
  const [toneFilter,setToneFilter]=useState("");
  const filtered=!!(search||toneFilter);
  const [newer,setNewer]=useState<LedgerPayload|null>(null);
  const desktop=!!desk;
  const [scope, setScope] = useState<LedgerScope>("all");
  const [data, setData] = useState<LedgerPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [cursorHistory, setCursorHistory] = useState<Array<string | null>>([null]);
  const [pageIndex, setPageIndex] = useState<number>(0);
  const displayedPage = useRef(0);
  const logBoxRef = useRef<HTMLDivElement | null>(null);
  const pendingScrollTargetRef = useRef<"top" | "bottom" | null>(null);
  const liveUpdatesRef = useRef(0);
  const currentCursor = cursorHistory[pageIndex] ?? null;
  const firstId=useRef<string>();
  firstId.current=data?.entries[0]?.entry_id;
  function resetPages() {
    setPageIndex(0);
    displayedPage.current = 0;
    setCursorHistory([null]);
    setNewer(null);
    setData(null);
    pendingScrollTargetRef.current="top";
  }
  useEffect(()=>{
    if(query.trim()===search)return;
    const timer=window.setTimeout(()=>{resetPages();setSearch(query.trim());},300);
    return ()=>window.clearTimeout(timer);
  },[query,search]);
  const show = useCallback((payload:LedgerPayload)=>{
    if (desktop && !currentCursor && !pendingScrollTargetRef.current && (logBoxRef.current?.scrollTop??0)>40 && firstId.current &&
      payload.entries[0]?.entry_id!==firstId.current) {
      setNewer(payload);
    } else {setNewer(null);setData(payload);displayedPage.current = pageIndex;}
  },[desktop,currentCursor,pageIndex]);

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
      <p className={`dialog-scrooge${error ? " dialog-scrooge-error" : ""}`} role="status">
        {error ? "I couldn't refresh the Ledger." : loading ? "I'm opening the Ledger."
          : hasNewerEntries ? `I've turned to page ${pageIndex+1}.`
          : filtered ? "I'm checking the whole Ledger for matches."
          : wsConnected ? "I'll add new entries at the top." : "I'm checking for new entries periodically."}
      </p>
      <div className="ledger-scope-switch" role="group" aria-label="Ledger entries">
        {(["all", "trades", "treasury"] as LedgerScope[]).map((option) => (
          <button
            key={option}
            type="button"
            className={`ledger-scope-button${scope === option ? " ledger-scope-button-active" : ""}`}
            aria-pressed={scope === option}
            onClick={() => {
              if (scope === option && pageIndex === 0) return;
              setScope(option);
              resetPages();
            }}
          >
            {option[0].toUpperCase() + option.slice(1)}
          </button>
        ))}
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
                <article className={`log-line log-line-${tone}`} data-bargain-action={bargainAction(entry)}>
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
                        {message.lead ? " " : ""}
                        <span className={`log-line-result log-line-result-${tone}`}>{message.result}</span>
                      </>
                    ) : null}
                    {desk && id && <a href={`/chart?bargain=${encodeURIComponent(id)}`}> Map ↗</a>}
                    {desk && entry.scope==="trades" && entry.timestamp && <a href={`/chart?at=${encodeURIComponent(entry.timestamp)}`}> Futures Map ↗</a>}
                  </span>
                </article>
                </Fragment>
              );
            }) : <p className="ledger-empty-state">{filtered?"No matching entries.":"No entries in this ledger yet."}</p>}
          </div>
          {hasNewerEntries || hasOlderEntries ? (
            <div className="toolbar logs-history-toolbar logs-history-toolbar-with-indicator">
              <button
                type="button"
                className="dialog-user-btn trade-history-nav-button logs-history-nav-button logs-history-nav-button-later"
                onClick={() => {
                  pendingScrollTargetRef.current = "bottom";
                  setPageIndex((current) => Math.max(0, current - 1));
                }}
                disabled={loading || !hasNewerEntries}
              >
                Later
              </button>
              {hasNewerEntries ? (
                <button
                  type="button"
                  className="dialog-user-btn trade-history-nav-button logs-history-nav-button logs-history-nav-button-latest"
                  disabled={loading}
                  onClick={() => {
                    pendingScrollTargetRef.current = "top";
                    setPageIndex(0);
                  }}
                >
                  Latest
                </button>
              ) : <span className="logs-history-center-spacer" aria-hidden="true" />}
              <span className="logs-history-indicator">
                Showing {displayedPage.current * LEDGER_PAGE_SIZE + 1}-
                {displayedPage.current * LEDGER_PAGE_SIZE + data.returned_entries} of {data.total_entries}
              </span>
              <button
                type="button"
                className="dialog-user-btn trade-history-nav-button logs-history-nav-button logs-history-nav-button-earlier"
                onClick={() => {
                  if (!data.next_cursor) return;
                  pendingScrollTargetRef.current = "top";
                  setCursorHistory((current) => [...current.slice(0, pageIndex + 1), data.next_cursor]);
                  setPageIndex((current) => current + 1);
                }}
                disabled={loading || !hasOlderEntries}
              >
                Earlier
              </button>
            </div>
          ) : null}
        </>
      ) : null}
    </section>
  );
}
