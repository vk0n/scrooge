type Price = number | null;
type Options = {
  side: "long" | "short" | null;
  tailGuardArmed: boolean;
  trailPrice: Price;
  trailPeakPrice: Price;
};

const valid = (n: Price): n is number => n !== null && Number.isFinite(n) && n > 0;

export function computeTradeProgress(sl: Price, entry: Price, tp: Price, current: Price, options: Options) {
  const trailing = options.tailGuardArmed;
  const start = trailing ? options.trailPrice : sl;
  const end = trailing ? options.trailPeakPrice : tp;
  if (!valid(entry) || !valid(start) || !valid(end) || start === end) return null;
  const direction = Math.sign(end - start);
  if (options.side && direction !== (options.side === "long" ? 1 : -1)) return null;

  // The favourable direction is always right, including for shorts.
  const percent = (price: number) => 100 * (price - start) / (end - start);
  const atEntry = percent(entry);
  const now = valid(current) ? current : null;
  const currentPercent = now === null ? null : Math.max(0, Math.min(100, percent(now)));
  const move = now === null ? 0 : (now - entry) * direction;
  return {
    mode: trailing ? "trail" : "normal",
    start, end, now, currentPercent,
    entryPercent: !trailing && atEntry >= 0 && atEntry <= 100 ? atEntry : null,
    origin: trailing ? 0 : Math.max(0, Math.min(100, atEntry)),
    tone: move === 0 ? "neutral" : move > 0 ? "positive" : "negative",
    startLabel: trailing ? "Trail" : "Safety Net",
    endLabel: trailing ? (direction > 0 ? "Max" : "Min") : "Treasure Mark",
  };
}
