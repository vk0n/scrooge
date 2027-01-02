"use client";
import { Input, Select } from "./ui/Fields";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { fetchApi } from "../lib/api";
import { changes, clauseDraft, clauses, confirmedReload, valueAt, type Scope, type Sheet } from "../lib/parchment";
import { useConfirmation } from "./Confirmation";
import { useDesk } from "./Desk";
import { Button, ContractAction, Dialog } from "./ui";
import { createPortal } from "react-dom";
import { PanelTools } from "./PanelTools";

function describeError(error: unknown) {
  const message = error instanceof Error ? error.message : "I couldn't read the configuration.";
  if (message.startsWith("API 409:")) return "The configuration changed elsewhere. Your draft is intact. Cancel Revision to load the latest copy.";
  if (message.startsWith("API 422:")) {
    try { return String(JSON.parse(message.slice(9)).detail); } catch { return message; }
  }
  return message;
}

export function Parchment<T extends object>({ scope, children, disabled = false }: {
  scope: Scope; children: (values: T) => ReactNode; disabled?: boolean;
}) {
  const treasury = scope === "treasury";
  const desk=useDesk();
  const [verified,setVerified]=useState("");
  const [dirty,setDirty]=useState(false);
  const path = treasury ? "/api/config/treasury-rules" : "/api/config/raw";
  const key = treasury ? "rules" : "editable";
  const name = treasury ? "Treasury Rules" : "Futures Contract";
  const [base, setBase] = useState<Sheet>();
  const [draft, setDraft] = useState<Sheet>();
  const [advanced, setAdvanced] = useState(false);
  const [open, setOpen] = useState(false);
  const area = treasury ? "Treasury" : "Office";
  const [busy, setBusy] = useState(`I'm reading the ${name}.`);
  const [error, setError] = useState("");
  const [info, setInfo] = useState("");
  const [unconfirmed, setUnconfirmed] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const editor = useRef<HTMLElement>(null);
  const { ask, dialog } = useConfirmation(String(disabled), editor);
  const form = useRef<HTMLFormElement>(null);

  useEffect(() => {
    if (!open || base) return;
    let active = true;
    setBusy(`I'm reading the ${name}.`);
    setError("");
    fetchApi<Sheet>(path, { signal: AbortSignal.timeout(10000) })
      .then(sheet => { if (active) { setBase(sheet); setBusy(""); } })
      .catch(err => { if (active) { setError(describeError(err)); setBusy(""); } });
    return () => { active = false; };
  }, [path, name, refresh, open, base]);

  async function review(switchView: boolean) {
    if (!base || busy || disabled) return;
    let writing = false;
    let saved = false;
    setError("");
    setInfo("");
    try {
      let next = base;
      if (draft && form.current) {
        if (!form.current.reportValidity()) return;
        const entries = new FormData(form.current);
        const source = advanced ? { raw_text: entries.get("yaml") } : { values: clauseDraft(draft[key]!, entries) };
        setBusy("I'm checking your draft.");
        next = await fetchApi<Sheet>(path, {
          method: "POST", signal: AbortSignal.timeout(10000),
          body: { ...source, revision: base.revision, preview: true }
        });
        if (switchView) {
          setDraft(next);
          setAdvanced(!advanced);
          return;
        }
      }
      const details = changes(scope, base[key]!, next[key]!);
      if (!details.length && !unconfirmed) {
        setInfo("I found no changes to seal.");
        return;
      }
      setBusy("I'm waiting for your decision.");
      const accepted = await ask({
        title: details.length ? name : "Reload saved configuration",
        action: details.length ? "Seal and Restart" : "Restart",
        message: (details.length ? (treasury
          ? "I'll apply these Treasury rules to open Bargains too."
          : "I'll change only the Futures contract.") : "I'll reload the saved file.") +
          " Reloading won't pause or resume Futures trading.",
        details, danger: true
      });
      if (!accepted) return;
      let sheet = base;
      if (details.length) {
        setBusy(`I'm sealing the ${name}.`);
        writing = true;
        sheet = await fetchApi<Sheet>(path, {
          method: "POST", signal: AbortSignal.timeout(10000),
          body: { revision: base.revision, raw_text: next.raw_text, preview: false }
        });
        writing = false;
        setBase(sheet);
        setDraft(undefined);
        setUnconfirmed(true);
      } else {
        const current = await fetchApi<Sheet>(path, {signal: AbortSignal.timeout(10000)});
        if (current.revision !== base.revision) throw new Error("The saved configuration changed. Reload the page before restarting.");
      }
      saved = true;
      setBusy("I'm checking which rules are active.");
      const latest = await confirmedReload(path, sheet.revision);
      setBase(latest);
      setVerified(new Date().toISOString().slice(0,19).replace("T"," ")+" UTC");
      setDraft(undefined);
      setUnconfirmed(false);
      setInfo(desk ? "" : `I've verified the active ${name}.`);
    } catch (err) {
      const message = describeError(err);
      setError(saved ? "I couldn't verify the active rules. " + message
        : writing && !/^API 4/.test(String((err as Error).message)) ? "I couldn't verify the save. Check the file before retrying. " + message : message);
    } finally {
      setBusy("");
    }
  }

  const locked = disabled || !!busy;
  const dismiss = () => {
    if (busy && base) return;
    setOpen(false);
    if (!draft && !unconfirmed) {
      setBase(undefined);
      setVerified("");
      setInfo("");
    }
  };
  return <>
    <PanelTools area={scope}><ContractAction area={area} onOpen={() => setOpen(true)} /></PanelTools>
    {(open || draft || unconfirmed) && createPortal(<Dialog open={open} className="sds-dialog contract-dialog"
      title={`${area} · My Contract`} onDismiss={dismiss} dismissOnBackdrop>
    <section ref={editor} className={"section-block page-bottom-section" + (treasury ? " treasury-rules-section" : "")}>
      <Button disabled={!!busy && !!base} onClick={dismiss}>Back to {area}</Button>
      {dialog}
      {desk && base && <div className="sheet-state">
        <strong>{name}</strong>
        <span>{draft ? dirty?"Unsaved changes":"Editing draft" : unconfirmed?"Saved · activation unconfirmed":
          verified?"Reload verified":"Saved copy"}</span>
      </div>}
      {draft ? (
        <form className="contract-editor" ref={form} onChange={()=>setDirty(true)} onSubmit={event => { event.preventDefault(); void review(false); }}>
          <div className="clause-heading">
            {desk && !advanced ? <select aria-label="Jump to clause" value="" onChange={e=>{
              const section=form.current?.querySelectorAll("fieldset")[Number(e.target.value)];
              section?.scrollIntoView({block:"center"});
              section?.querySelector<HTMLElement>("input,select")?.focus({preventScroll:true});
            }}><option value="" disabled>Jump to clause…</option>
              {clauses(scope,draft[key]!).map(({title},i)=><option key={title} value={i}>{i+1}. {title}</option>)}
            </select>:<strong>{name}</strong>}
            <button type="button" onClick={() => void review(true)} disabled={locked}>
              {advanced ? "Edit Clauses" : "Advanced Editor"}
            </button>
          </div>
          {advanced ? (
            <label className="dialog-user-field contract-editor-field">
              <span className="kv-label">{name} YAML</span>
              <textarea name="yaml" defaultValue={draft.raw_text} disabled={locked} spellCheck={false} required />
            </label>
          ) : (
            <div className="contract-sheet clause-sheet">
              {clauses(scope, draft[key]!).map(({ title, fields }, index) => (
                <fieldset key={title} disabled={locked}>
                  <legend className="contract-term">{index + 1}. {title}</legend>
                  <div className="clause-fields">
                    {fields.map(({path, label, options, unit, min, max, pattern, integer, optional}) => {
                      const initial = String(valueAt(draft[key]!, path) ?? "");
                      const caption = unit && unit !== "L" ? `${label} (${unit})` : label;
                      return options ? (
                          <Select key={path} label={caption} name={path} defaultValue={initial}>
                            {options.map(value => <option key={value} value={value}>
                              {value === "true" ? "On" : value === "false" ? "Off" : unit === "L" ? "L" + value : value}
                            </option>)}
                          </Select>
                        ) : (
                          <Input key={path} label={caption} name={path} type={pattern ? "text" : "number"} pattern={pattern} min={min} max={max}
                            step={integer ? 1 : "any"} defaultValue={initial} required={!optional} placeholder={optional ? "Automatic" : undefined} />
                        );
                    })}
                  </div>
                </fieldset>
              ))}
            </div>
          )}
          <div className="toolbar config-toolbar">
            <button type="button" className="config-action-btn" disabled={!!busy} onClick={() => {
              setDraft(undefined); setError(""); setInfo(""); setBase(undefined); setRefresh(n => n + 1);
            }}>Cancel Revision</button>
            <button type="submit" className="dialog-user-btn config-action-btn" disabled={locked}>Review Changes</button>
          </div>
        </form>
      ) : base ? (
        <>
          <div className="contract-sheet" aria-label={name}>{children(base[key] as T)}</div>
          <div className="toolbar config-toolbar config-toolbar-centered">
            <button type="button" className="dialog-user-btn config-action-btn config-action-btn-centered" disabled={locked}
              onClick={() => { setDirty(false); setDraft(base); setAdvanced(false); setError(""); setInfo(""); }}>
              {treasury ? "Revise Rules" : "Update Contract"}
            </button>
            {unconfirmed && <button type="button" disabled={locked} onClick={() => void review(false)}>Review Restart</button>}
          </div>
        </>
      ) : !busy ? <button type="button" onClick={() => setRefresh(n => n + 1)}>Retry</button> : null}
      {error && <p role="alert" className="dialog-scrooge dialog-scrooge-error">{error}</p>}
      {(busy || info) && <p role="status" className="dialog-scrooge">{busy || info}</p>}
    </section>
    </Dialog>, document.body)}
  </>;
}
