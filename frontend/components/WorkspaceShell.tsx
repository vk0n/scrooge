"use client";

import dynamic from "next/dynamic";
import { usePathname } from "next/navigation";
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { DESKTOP } from "../lib/workspace";
import { PRIMARY_LINKS } from "../lib/navigation";
import Nav from "./Nav";
import AuthGate from "./AuthGate";
import { Desk } from "./Desk";

const singlePanel = {asset:null,bargain:null,map:false};

const DesktopWorkspace = dynamic(() => import("./DesktopWorkspace"), { ssr: false });
export const PanelActive = createContext(true);
export const usePanelActive = () => useContext(PanelActive);

export default function WorkspaceShell({ children }: { children: ReactNode }) {
  const path = usePathname();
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
      {desktop ? <AuthGate><DesktopWorkspace /></AuthGate> : primary && wide === null ? null :
        <Desk.Provider value={primary ? singlePanel : null}>{children}</Desk.Provider>}
    </main>
  );
}
