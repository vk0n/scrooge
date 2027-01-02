"use client";

import { useEffect, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { usePanelActive } from "./WorkspaceShell";

export function PanelFeedback({ children }: { children: ReactNode }) {
  const active = usePanelActive();
  const [slot, setSlot] = useState<HTMLElement | null>(null);
  useEffect(() => { setSlot(document.getElementById("trading-feedback")); }, []);
  return !active && slot ? createPortal(children, slot) : <>{children}</>;
}

// Controls stay owned by the panel that checks permissions and handles consent.
export function PanelTools({ area, children }: { area: "office" | "treasury"; children: ReactNode }) {
  const [slot, setSlot] = useState<HTMLElement | null>(null);
  useEffect(() => {
    setSlot(document.getElementById(`${area}-tools`) ?? document.getElementById("panel-tools"));
  }, [area]);
  return slot ? createPortal(children, slot) : null;
}
