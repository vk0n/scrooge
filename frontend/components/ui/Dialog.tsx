"use client";

import { useLayoutEffect, useId, useRef, type ReactNode } from "react";

// Mount only while open. Native modal semantics handle focus trapping and
// inert siblings; consumers own dismissal and decide what counts as consent.
export function Dialog({ title, children, onDismiss, descriptionId, className = "sds-dialog", open = true }: {
  title: string; children: ReactNode; onDismiss: () => void;
  descriptionId?: string; className?: string; open?: boolean;
}) {
  const id = useId();
  const dialog = useRef<HTMLDialogElement>(null);
  // Close while still attached, so the browser restores the invoking control.
  useLayoutEffect(() => {
    if (!open) return;
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, [open]);
  return <dialog ref={dialog} className={className} aria-labelledby={id} aria-describedby={descriptionId}
    onCancel={event => { event.preventDefault(); onDismiss(); }}>
    <h2 id={id}>{title}</h2>
    {children}
  </dialog>;
}
