const day = 86400000;

export function dailyWindow<T extends { snapshot_date: string }>(points: T[], days: number) {
  if (!days || !points.length) return points;
  const first = Date.parse(points[points.length - 1].snapshot_date) - (days - 1) * day;
  return points.filter(p => Date.parse(p.snapshot_date) >= first);
}

export function dailySeries(points: { snapshot_date: string; value: number | null | undefined }[], baseline: boolean) {
  const times = points.map(p => Date.parse(p.snapshot_date));
  const span = times[times.length - 1] - times[0];
  const positions = times.map(t => span ? (t - times[0]) / span : 0.5);
  const values = points.map(p => p.value).filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  if (!values.length) return null;
  const low = Math.min(...values), high = Math.max(...values);
  const min = baseline ? Math.min(low, 0) : low;
  const max = baseline ? Math.max(high, 0) : high;
  const y = (v: number) => min === max ? 50 : 94 - 88 * (v - min) / (max - min);
  const segments: { x: number; y: number }[][] = [];
  let consecutive = false;
  points.forEach(({value}, i) => {
    if (value == null || !Number.isFinite(value)) {
      consecutive = false;
      return;
    }
    if (!consecutive || times[i] - times[i - 1] > day) segments.push([]);
    segments[segments.length - 1].push({x: positions[i] * 100, y: y(value)});
    consecutive = true;
  });
  return { low, high, positions, segments, y, base: baseline ? y(0) : 100 };
}

export function nearestPosition(positions: number[], fraction: number) {
  let left = 0, right = positions.length - 1;
  while (left < right) {
    const mid = Math.floor((left + right) / 2);
    if (positions[mid] < fraction) left = mid + 1;
    else right = mid;
  }
  return left > 0 && fraction - positions[left - 1] < positions[left] - fraction ? left - 1 : left;
}
