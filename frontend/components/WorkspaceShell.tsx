"use client";

import dynamic from "next/dynamic";
import { usePathname } from "next/navigation";
import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { DESKTOP } from "../lib/workspace";
import { PRIMARY_LINKS } from "../lib/navigation";
import Nav from "./Nav";
import AuthGate from "./AuthGate";
import { Desk } from "./Desk";
import type { BargainView } from "../app/treasury/TreasuryPanel";

const singlePanel = {asset:null,bargain:null,map:false};

const DesktopWorkspace = dynamic(() => import("./DesktopWorkspace"), { ssr: false });
export const PanelActive = createContext(true);
export const usePanelActive = () => useContext(PanelActive);
type LedgerView = {
  scope: "all" | "trades" | "treasury"; query: string; toneFilter: string;
  cursors: Array<string | null>; page: number; anchor?: string; offset: number;
};
export type AssetOrder = "market_value" | "total_gain" | "open_bargain_count" | "target_delta_pct";
type Views = {
  ledger?: LedgerView;
  bargains?: BargainView;
  overviewOpen?: boolean;
  summaryFaces?: Partial<Record<"treasure" | "gain", boolean>>;
  activity?: Omit<BargainView, "phase"> & { symbol: string };
  activityOrigin?: {symbol: string; top: number};
  mapOrigin?: {activity: string | null; id: string};
  assets?: {order:AssetOrder; expanded:Set<string>; returnTo?:string};
};
const ViewContext = createContext<React.MutableRefObject<Views> | null>(null);
export function useViews() {
  const views = useContext(ViewContext);
  if (!views) throw new Error("Missing workspace view context");
  return views;
}

export default function WorkspaceShell({ children }: { children: ReactNode }) {
  const path = usePathname();
  const views = useRef<Views>({});
  useEffect(() => {
    if (path === "/login") views.current = {};
  }, [path]);
  const [wide, setWide] = useState<boolean | null>(null);
  useEffect(() => {
    const query = window.matchMedia(DESKTOP);
    const update = () => setWide(query.matches);
    update();
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);
  if (path === "/login") return <main className="login-shell">{children}</main>;
  const primary = PRIMARY_LINKS.some(link => link.href === path);
  const desktop = primary && wide === true;
  return (
    <main className={desktop ? "app-shell desktop-shell" : "app-shell"}>
      {!desktop && <Nav />}
      <ViewContext.Provider value={views}>
      {desktop ? <AuthGate><DesktopWorkspace /></AuthGate> : primary && wide === null ? null :
        <Desk.Provider value={primary ? singlePanel : null}>{children}</Desk.Provider>}
      </ViewContext.Provider>
    </main>
  );
}
