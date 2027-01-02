"use client";

import { forwardRef, useEffect, useRef, type ReactNode } from "react";
import { Button } from "./Actions";

export function SegmentedControl<T extends string>({ label, options, value, onChange }: {
  label: string; options: readonly { value: T; label: string; disabled?: boolean }[];
  value: T; onChange: (value: T) => void;
}) {
  return <div role="group" aria-label={label} className="sds-segments">
    {options.map(option => <Button key={option.value} aria-pressed={option.value === value}
      disabled={option.disabled} onClick={() => { if (option.value !== value) onChange(option.value); }}>
      {option.label}
    </Button>)}
  </div>;
}

// Cursor-backed lists may not know the total. The reader owns all cursors.
export function Pagination({ label, page, later, earlier, pending }: {
  label: string; page: number; later?: () => void; earlier?: () => void; pending?: boolean;
}) {
  return <nav aria-label={label} className="sds-pagination">
    <Button disabled={pending || !later} onClick={later}>Later</Button>
    <span aria-live="polite">Page {page}</span>
    <Button disabled={pending || !earlier} onClick={earlier}>Earlier</Button>
  </nav>;
}

// The parent sets the available height. Do not add another scroll container
// inside a page that already scrolls. Each section starts with its own heading.
export const DailySections = forwardRef<HTMLDivElement, {
  label: string; first: ReactNode; second: ReactNode;
}>(function DailySections({ label, first, second }, ref) {
  return <div ref={ref} className="sds-sections" role="region" aria-label={label} tabIndex={0}>
    <section>{first}</section>
    <section>{second}</section>
  </div>;
});

export function DetailHeader({ parent, title, onBack }: {
  parent: string; title: string; onBack: () => void;
}) {
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { heading.current?.focus({ preventScroll: true }); }, [title]);
  return <header className="sds-detail">
    <Button onClick={onBack}><span aria-hidden="true">‹ </span>{parent}</Button>
    <h2 tabIndex={-1} ref={heading}>{title}</h2>
  </header>;
}
