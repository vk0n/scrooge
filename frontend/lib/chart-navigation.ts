export type ChartRange = [number, number];

export function mergeChartSeries<T extends { time: string }>(older: T[] = [], newer: T[] = []): T[] {
  if (!older.length) return newer;
  if (!newer.length) return older;

  // Keep all events at a timestamp (e.g. two fills or an equity step), preferring the refreshed batch.
  const points = new Map<string, T[]>();
  for (const batch of [older, newer]) {
    const timestamps = new Set<string>();
    for (const item of batch) {
      if (!timestamps.has(item.time)) {
        timestamps.add(item.time);
        points.set(item.time, []);
      }
      points.get(item.time)!.push(item);
    }
  }
  return [...points.keys()].sort().flatMap((key) => points.get(key)!);
}

export function liveChartRange(edge: number, span: number): ChartRange {
  const right = edge + span * 0.025;
  return [right - span, right];
}

export function panChartRange(range: ChartRange, fraction: number): ChartRange {
  const shift = (range[1] - range[0]) * fraction;
  return [range[0] + shift, range[1] + shift];
}

export function zoomChartRange(range: ChartRange, factor: number, anchorFraction: number, minSpan: number, maxSpan: number): ChartRange {
  const previousSpan = range[1] - range[0];
  const span = Math.min(Math.max(previousSpan * factor, minSpan), Math.max(maxSpan, minSpan));
  const fraction = Math.max(0, Math.min(1, anchorFraction));
  const left = range[0] + (previousSpan - span) * fraction;
  return [left, left + span];
}

export function constrainChartRange(range: ChartRange, first: number, last: number, hasMore: boolean): ChartRange {
  const span = range[1] - range[0];
  const maxLeft = last - span * 0.94;
  const minLeft = Math.min(maxLeft, first - span * (hasMore ? 0.5 : 0.025));
  const left = Math.min(maxLeft, Math.max(minLeft, range[0]));
  return [left, left + span];
}

export function visibleRsiRange(
  points: Array<{ tsMs: number; value: number | null }>,
  [start, end]: ChartRange,
  guides: Array<number | null | undefined> = [],
): ChartRange | undefined {
  let min = Infinity;
  let max = -Infinity;
  let previous: { tsMs: number; value: number } | null = null;
  const include = (value: number): void => {
    min = Math.min(min, value);
    max = Math.max(max, value);
  };
  const isRsi = (value: number | null | undefined): value is number =>
    typeof value === "number" && value >= 0 && value <= 100;

  for (const { tsMs, value } of points) {
    if (!Number.isFinite(tsMs) || !isRsi(value)) {
      previous = null;
      continue;
    }
    if (tsMs >= start && tsMs <= end) include(value);
    // The line may enter the view between two recorded samples.
    if (previous && previous.tsMs < end && tsMs > start) {
      const delta = tsMs - previous.tsMs;
      for (const edge of [start, end]) {
        if (previous.tsMs < edge && edge < tsMs) {
          include(previous.value + (value - previous.value) * (edge - previous.tsMs) / delta);
        }
      }
    }
    previous = { tsMs, value };
  }
  if (min > max) return undefined;

  for (const guide of guides) {
    if (isRsi(guide)) include(guide);
  }
  const spread = max - min;
  const span = Math.min(100, Math.max(14, spread + 2 * Math.max(3, spread * 0.12)));
  const lower = Math.min(100 - span, Math.max(0, (min + max - span) / 2));
  return [Math.floor(lower), Math.min(100, Math.ceil(lower + span))];
}
