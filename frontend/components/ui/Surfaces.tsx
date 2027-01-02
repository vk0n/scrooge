import { type ComponentPropsWithoutRef, type ReactNode } from "react";

export function Card({ className = "", ...props }: ComponentPropsWithoutRef<"div">) {
  return <div {...props} className={`sds-card ${className}`} />;
}

export function Disclosure({ summary, children, className = "", ...props }: ComponentPropsWithoutRef<"details"> & {
  summary: ReactNode;
}) {
  return <details {...props} className={`sds-disclosure ${className}`}>
    <summary>{summary}</summary>
    <div>{children}</div>
  </details>;
}

export function Badge({ children, tone = "neutral" }: {
  children: ReactNode; tone?: "neutral" | "warning" | "error";
}) {
  return <span className="sds-badge" data-tone={tone}>{children}</span>;
}

export function EmptyState({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return <div className="sds-empty"><p role="status">{children}</p>{action}</div>;
}

export function Skeleton({ label }: { label: string }) {
  return <div className="sds-skeleton" role="status" aria-label={label}>
    <span aria-hidden="true" /><span aria-hidden="true" />
  </div>;
}
