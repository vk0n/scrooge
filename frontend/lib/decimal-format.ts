// Reuse the locale formatter across cells and refreshes. Only precision is
// cached; the current price or balance is always formatted on demand.
const formats = new Map<string, Intl.NumberFormat>();

export function formatDecimal(value: number, minimum: number, maximum: number): string {
  const key = `${minimum}:${maximum}`;
  let formatter = formats.get(key);
  if (!formatter) {
    formatter = new Intl.NumberFormat("en-US", {
      minimumFractionDigits: minimum,
      maximumFractionDigits: maximum,
    });
    formats.set(key, formatter);
  }
  return formatter.format(value);
}
