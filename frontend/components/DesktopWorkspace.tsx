"use client";

import dynamic from "next/dynamic";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { memo, useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from "react";
import { PRIMARY_LINKS } from "../lib/navigation";
import { DEFAULT_SPLIT, STORAGE_KEY, panelUrl, readWorkspace, selectionFor, splitBounds, type Side } from "../lib/workspace";
import { PanelActive } from "./WorkspaceShell";
import Nav from "./Nav";
import { Autopilot, Desk } from "./Desk";
import type { StatusPayload } from "../app/dashboard/OfficePanel";
import type { PortfolioPayload } from "../app/treasury/TreasuryPanel";

const Office = memo(dynamic(() => import("../app/dashboard/OfficePanel")));
const Treasury = memo(dynamic(() => import("../app/treasury/TreasuryPanel")));
const AssetMap = memo(dynamic(() => import("../app/treasury/TreasuryPanel").then(module => module.AssetMap)));
const MarketMap = memo(dynamic(() => import("../app/chart/MarketMapPanel")));
const BargainMap = memo(dynamic(() => import("../app/chart/BargainMap")));
const Ledger = memo(dynamic(() => import("../app/logs/LedgerPanel")));

// Mount on first visit. Keep each scroll container and its local form state alive.
function View({ selected, active, preload = false, children }: { selected: boolean; active: boolean; preload?: boolean; children: ReactNode }) {
  const [visited, setVisited] = useState(selected);
  useEffect(() => { if (selected) setVisited(true); }, [selected]);
  if (!visited && !selected && !preload) return null;
  return (
    <div className="workspace-view" hidden={!selected}>
      <PanelActive.Provider value={active && selected}>{children}</PanelActive.Provider>
    </div>
  );
}

export default function DesktopWorkspace() {
  const path = usePathname();
  const params = useSearchParams();
  const router = useRouter();
  const grid = useRef<HTMLDivElement>(null);
  const [saved] = useState(readWorkspace);
  const selection = selectionFor(path, new URLSearchParams(params), saved);
  const { left, right } = selection;
  const bargain = params.get("bargain");
  const asset = bargain ? null : params.get("asset");
  const at = bargain || asset ? null : params.get("at");
  const [portfolio, setPortfolio] = useState<PortfolioPayload | null>(null);
  const [status,setStatus] = useState<StatusPayload|null>(null);
  const [expanded, setExpanded] = useState<Side | null>(null);
  const showingAsset = !!asset && right === "/chart" && expanded !== "left";
  const desk=useMemo(()=>({asset,bargain,map:right==="/chart"&&expanded!=="left"}),[asset,bargain,right,expanded]);
  useEffect(() => {
    // Browser history can change the other side while one pane is expanded.
    setExpanded(current => current && (current === "left" ? left : right) !== path ? null : current);
  }, [path, left, right]);
  const [split, setSplit] = useState(saved.split);
  const [bounds, setBounds] = useState(() => splitBounds(window.innerWidth - 48));
  const percent = Math.max(bounds.min, Math.min(bounds.max, split));

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setBounds(splitBounds(entry.contentRect.width - 16)));
    observer.observe(grid.current!);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify({ left, right, split, defaultSplit: DEFAULT_SPLIT })); } catch { /* Private browsing */ }
  }, [left, right, split]);
  useEffect(() => {
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !document.querySelector("dialog[open], .chart-fullscreen-active")) setExpanded(null);
    };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, []);

  function follow(event: MouseEvent<HTMLDivElement>) {
    if (event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
    const link = (event.target as Element).closest("a");
    if (!link || link.target || link.origin !== location.origin || link.getAttribute("href")?.startsWith("#")) return;
    if (!PRIMARY_LINKS.some(item => item.href === link.pathname)) return;
    event.preventDefault();
    const destination = link.pathname;
    const side = destination === "/dashboard" || destination === "/treasury" ? "left" : "right";
    if (expanded && side !== expanded) setExpanded(null);
    const nextBargain = destination === "/chart" ? new URL(link.href).searchParams.get("bargain") : bargain;
    const nextAsset = destination === "/chart" ? new URL(link.href).searchParams.get("asset") : asset;
    const nextTime = destination === "/chart" ? new URL(link.href).searchParams.get("at") : at;
    const depth = side === "right" && left === "/treasury" && location.hash.startsWith("#activity/")
      ? location.hash : "";
    router.push(panelUrl(destination, selection, nextBargain, nextAsset,nextTime) + depth, { scroll: false });
  }

  function pane(side: Side, children: ReactNode) {
    const focused = expanded === side;
    const links = side === "left" ? PRIMARY_LINKS.slice(0, 2) : PRIMARY_LINKS.slice(2);
    const label = focused ? "Restore split view" : `Expand ${side} panel`;
    return (
      <section className="workspace-pane" hidden={!!expanded && !focused} aria-label={side === "left" ? "Trading" : "Analysis"}>
        <nav className="workspace-tabs" aria-label={side === "left" ? "Trading views" : "Analysis views"}>
          {links.map(({ href, label }) => side === "left" ? (
            <div key={href} className="trading-tab">
              <a href={panelUrl(href, selection, bargain, asset,at)}
                aria-current={selection[side] === href ? "page" : undefined}>{label}</a>
              <div className="panel-tools" id={href === "/dashboard" ? "office-tools" : "treasury-tools"} />
            </div>
          ) : (
            <a key={href} href={panelUrl(href, selection, bargain, asset,at)}
              aria-current={selection[side] === href ? "page" : undefined}>{label}</a>
          ))}
          <button type="button" title={label} aria-label={label} onClick={() => setExpanded(focused ? null : side)}>
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
              <path d={focused ? "M9 3v6H3m12-6v6h6M9 21v-6H3m12 6v-6h6" : "M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6"} />
            </svg>
          </button>
        </nav>
        {side === "left" && <div id="trading-feedback" />}
        {children}
      </section>
    );
  }
  return (
    <Desk.Provider value={desk}>
    <Nav desktop><Autopilot office={status} treasury={portfolio}
      open={destination=>{
        setExpanded(null);
        if (left!==destination) router.push(panelUrl(destination,selection,bargain,asset,at),{scroll:false});
        const views=grid.current?.querySelectorAll(".workspace-pane:first-child .workspace-view");
        const view=destination==="/dashboard"?views?.[0]:views?.[views.length-1];
        if(view && (left===destination || views?.length===2))view.scrollTop=0;
      }}/></Nav>
    <div ref={grid} className="workspace" onClickCapture={follow}
      style={{ gridTemplateColumns: expanded ? "minmax(0,1fr)" : `minmax(0,${percent}fr) 16px minmax(0,${100-percent}fr)` }}>
      {pane("left", <>
        <View selected={left === "/dashboard"} active={expanded !== "right"} preload><Office onReport={setStatus} /></View>
        <View selected={left === "/treasury"} active={expanded !== "right"} preload>
          <Treasury onPortfolio={setPortfolio} showingAsset={showingAsset} />
        </View>
      </>)}
      <div className="workspace-divider" role="separator" aria-label="Resize panels" aria-orientation="vertical"
        title="Drag to resize · Double-click to reset" tabIndex={0} hidden={!!expanded}
        aria-valuemin={bounds.min} aria-valuemax={bounds.max} aria-valuenow={percent}
        onPointerDown={event => event.currentTarget.setPointerCapture(event.pointerId)}
        onPointerMove={event => {
          if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
          const rect = grid.current!.getBoundingClientRect();
          setSplit(Math.max(bounds.min, Math.min(bounds.max, Math.round(100*(event.clientX-rect.left-8)/(rect.width-16)))));
        }}
        onDoubleClick={() => setSplit(DEFAULT_SPLIT)}
        onKeyDown={event => {
          const values: Record<string, number> = { ArrowLeft: percent-1, ArrowRight: percent+1, Home: bounds.min, End: bounds.max, Enter: DEFAULT_SPLIT };
          if (Object.hasOwn(values, event.key)) {
            event.preventDefault();
            setSplit(Math.max(bounds.min, Math.min(bounds.max, values[event.key])));
          }
        }} />
      {pane("right", <>
        <View selected={right === "/chart" && !bargain && !asset} active={expanded !== "left"}><MarketMap key={at??"live"} eventTime={at}/></View>
        {asset && <View key={`asset:${asset}`} selected={right === "/chart"} active={expanded !== "left"}>
          <p><a href="/chart">← Futures Map</a></p>
          <AssetMap asset={asset} portfolio={portfolio} />
        </View>}
        {bargain && <View key={bargain} selected={right === "/chart"} active={expanded !== "left"}><BargainMap id={bargain} /></View>}
        <View selected={right === "/logs"} active={expanded !== "left"}><Ledger /></View>
      </>)}
    </div>
    </Desk.Provider>
  );
}
