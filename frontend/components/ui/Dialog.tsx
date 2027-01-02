"use client";

import { useLayoutEffect, useId, useRef, type MouseEvent, type ReactNode } from "react";

function onBackdrop(event: MouseEvent<HTMLDialogElement>) {
  if (event.target !== event.currentTarget) return false;
  const { left, right, top, bottom } = event.currentTarget.getBoundingClientRect();
  return event.clientX < left || event.clientX >= right || event.clientY < top || event.clientY >= bottom;
}

// Mount only while open. Native modal semantics handle focus trapping and
// inert siblings; consumers own dismissal and decide what counts as consent.
export function Dialog({ title, children, onDismiss, descriptionId, className = "sds-dialog", open = true, dismissOnBackdrop = false }: {
  title: string; children: ReactNode; onDismiss: () => void;
  descriptionId?: string; className?: string; open?: boolean; dismissOnBackdrop?: boolean;
}) {
  const id = useId();
  const dialog = useRef<HTMLDialogElement>(null);
  const startedOutside = useRef(false);
  // Close while still attached, so the browser restores the invoking control.
  useLayoutEffect(() => {
    if (!open) return;
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, [open]);
  return <dialog ref={dialog} className={className} aria-labelledby={id} aria-describedby={descriptionId}
    onPointerDown={event => {
      startedOutside.current = dismissOnBackdrop && event.button === 0 && onBackdrop(event);
    }}
    onPointerCancel={() => { startedOutside.current = false; }}
    onClick={event => {
      const dismiss = startedOutside.current && onBackdrop(event);
      startedOutside.current = false;
      if (dismiss) onDismiss();
    }}
    onCancel={event => { event.preventDefault(); onDismiss(); }}>
    <h2 id={id}>{title}</h2>
    {children}
  </dialog>;
}
