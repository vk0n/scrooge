import { formatDecimal } from "./decimal-format";

export type Reading = number | null | undefined;
export type Unit = "USD" | "%" | "count" | { asset: string };

export function resultTone(value: Reading) {
  if (value == null || !Number.isFinite(value) || value === 0) return "neutral";
  return value > 0 ? "profit" : "loss";
}

// Display only. The caller supplies percentage points and the source's precision.
export function financialText(value: Reading, unit: Unit, signed = false, decimals?: number, compact = false) {
  if (value == null || !Number.isFinite(value)) return "—";
  const asset = typeof unit === "object";
  const digits = decimals ?? (asset ? 8 : unit === "count" ? 0 : 2);
  const minimum = asset || compact ? 0 : digits;
  const sign = value < 0 ? "−" : value > 0 && signed ? "+" : "";
  const prefix = unit === "USD" ? "$" : "";
  const suffix = asset ? `\u00a0${unit.asset}` : unit === "%" ? "%" : "";
  const magnitude = Math.abs(value);
  const text = formatDecimal(magnitude, minimum, digits);
  // A non-zero reading below display resolution must retain its direction.
  if (magnitude > 0 && magnitude < 1 && text === formatDecimal(0, minimum, digits)) {
    return `${value < 0 ? ">−" : "<"}${prefix}${formatDecimal(10 ** -digits, digits, digits)}${suffix}`;
  }
  return sign + prefix + text + suffix;
}
