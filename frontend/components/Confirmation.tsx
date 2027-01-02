"use client";

import { useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Dialog } from "./ui/Dialog";
import { Button } from "./ui/Actions";
import { ScroogeMessage } from "./ui/Scrooge";

export type Decision = {
  title: string;
  action: string;
  message: string;
  estimateNote?: string;
  details?: [string, string][];
  expiresAt?: number;
  danger?: boolean;
};

// Keep consent local to its owner: navigating away or removing a row cancels it.
export function useConfirmation(scope = "", owner?: React.RefObject<HTMLElement>) {
  const [request, setRequest] = useState<{ decision: Decision; scope: string } | null>(null);
  const pending = useRef<((accepted: boolean) => void) | null>(null);
  const mounted = useRef(false);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      pending.current?.(false);
      pending.current = null;
    };
  }, []);

  function ask(decision: Decision): Promise<boolean> {
    const parent = owner?.current?.closest("dialog[open]");
    if (!mounted.current || pending.current || (owner && !parent) ||
        Array.from(document.querySelectorAll("dialog[open]")).some(node => node !== parent)) return Promise.resolve(false);
    return new Promise(resolve => {
      pending.current = resolve;
      setRequest({ decision, scope });
    });
  }

  function finish(accepted: boolean) {
    const resolve = pending.current;
    pending.current = null;
    setRequest(null);
    resolve?.(accepted);
  }

  const dialog = request && createPortal(
    <Confirmation decision={request.decision} changed={request.scope !== scope} finish={finish} />,
    document.body
  );
  return { ask, dialog };
}

function Confirmation({ decision, changed, finish }: {
  decision: Decision;
  changed: boolean;
  finish: (accepted: boolean) => void;
}) {
  const id = useId();
  const { title, message, details, action, danger, expiresAt, estimateNote } = decision;
  const [invalid, setInvalid] = useState("");

  useEffect(() => {
    if (changed) {
      setInvalid("The details changed. Review them again.");
      return;
    }
    if (expiresAt == null) return;
    const timer = window.setTimeout(() => setInvalid("Preview expired. Request a new preview."), expiresAt - Date.now());
    return () => window.clearTimeout(timer);
  }, [changed, expiresAt]);

  function decide(accepted: boolean) {
    // A suspended tab can resume before its expiration timer fires.
    if (accepted && (changed || invalid || (expiresAt != null && Date.now() >= expiresAt))) {
      if (!invalid && !changed) setInvalid("Preview expired. Request a new preview.");
      return;
    }
    finish(accepted);
  }

  return (
    <Dialog title={title} className="decision" onDismiss={() => decide(false)}
      descriptionId={id + "-message" + (estimateNote ? ` ${id}-estimate` : "")}>
      <ScroogeMessage className="dialog-scrooge" id={id + "-message"}>{message}</ScroogeMessage>
      {details?.length ? <dl>
        {details.map(([label, value]) => (
          <div key={label}><dt>{label}</dt><dd>{value}</dd></div>
        ))}
      </dl> : null}
      {estimateNote && <small id={`${id}-estimate`}>{estimateNote}</small>}
      {invalid ? <p role="alert">{invalid}</p> : null}
      <footer>
        <Button onClick={() => decide(false)}>Cancel</Button>
        <Button tone={danger ? "danger" : "owner"}
          disabled={changed || !!invalid} onClick={() => decide(true)}>{action}</Button>
      </footer>
    </Dialog>
  );
}
