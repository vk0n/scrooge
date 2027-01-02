"use client";

import { forwardRef, type ComponentPropsWithoutRef, type ReactNode } from "react";
import { resultTone, type Reading } from "../../lib/financial-display";

type ButtonProps = ComponentPropsWithoutRef<"button"> & {
  tone?: "plain" | "owner" | "danger" | ReturnType<typeof resultTone>;
  pending?: boolean;
};

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { type = "button", tone = "plain", pending = false, disabled, className = "", ...props }, ref
) {
  return <button {...props} ref={ref} type={type} className={`sds-button ${className}`}
    data-tone={tone} disabled={disabled || pending} aria-busy={pending || undefined} />;
});

type IconProps = Omit<ButtonProps, "children"> & { label: string; children: ReactNode };

export const IconButton = forwardRef<HTMLButtonElement, IconProps>(function IconButton(
  { label, children, ...props }, ref
) {
  return <Button title={label} {...props} ref={ref} aria-label={label} data-icon="">
    <span aria-hidden="true">{children}</span>
  </Button>;
});

export const ContractAction = forwardRef<HTMLButtonElement, {
  area: "Office" | "Treasury"; onOpen: () => void;
}>(function ContractAction({ area, onOpen }, ref) {
  return <IconButton ref={ref} label={`${area}: My Contract`} onClick={onOpen}>
    <span className="sds-quill" />
  </IconButton>;
});

// The opener reflects PnL. Consent is a separate, explicit decision.
export function CloseTradeAction({ pnl, onReview, pending, disabled }: {
  pnl: Reading; onReview: () => void; pending?: boolean; disabled?: boolean;
}) {
  return <Button className="position-close-btn" tone={resultTone(pnl)} pending={pending} disabled={disabled}
    onClick={onReview} aria-haspopup="dialog">Close Trade</Button>;
}
