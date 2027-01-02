import { type ReactNode } from "react";
import { financialText, resultTone, type Reading, type Unit } from "../../lib/financial-display";

type ValueProps = { value: Reading; unit: Unit; decimals?: number; outcome?: boolean };

export function FinancialValue({ value, unit, decimals, outcome = false }: ValueProps) {
  const text = financialText(value, unit, outcome, decimals);
  return <bdi className="sds-value" dir="ltr" data-tone={outcome ? resultTone(value) : undefined}>
    {text === "—" ? <><span aria-hidden="true">—</span><span className="sds-sr">Unavailable</span></> : text}
  </bdi>;
}

export function PriceValue(props: Omit<ValueProps, "unit" | "outcome">) {
  return <FinancialValue {...props} unit="USD" />;
}

export function PercentageValue(props: Omit<ValueProps, "unit">) {
  return <FinancialValue {...props} unit="%" />;
}

export function Metric({ label, children, primary = false }: {
  label: string; children: ReactNode; primary?: boolean;
}) {
  return <dl className="sds-metric" data-primary={primary}>
    <dt>{label}</dt><dd>{children}</dd>
  </dl>;
}
