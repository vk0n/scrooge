const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const ts = require("typescript");

const source = readFileSync(join(__dirname, "../lib/chart-navigation.ts"), "utf8");
const { outputText } = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
});
const navigation = {};
new Function("exports", outputText)(navigation);
const { constrainChartRange, liveChartRange, mergeChartSeries, panChartRange, visibleRsiRange, zoomChartRange } = navigation;

test("joining chart pages preserves distinct same-time events and refreshes overlapping points", () => {
  const older = [{ time: "01", balance: 20 }, { time: "02", balance: 21 }, { time: "03", balance: 22 }];
  const newer = [{ time: "03", balance: 25 }, { time: "03", balance: 28 }, { time: "04", balance: 30 }];
  assert.deepEqual(mergeChartSeries(older, newer), [...older.slice(0, 2), ...newer]);
  assert.deepEqual(older.map((point) => point.balance), [20, 21, 22]);
});

test("panning moves only the viewport and zoom keeps the cursor's time anchored", () => {
  const range = [1_000, 2_000];
  assert.deepEqual(panChartRange(range, -0.4), [600, 1_600]);
  assert.deepEqual(zoomChartRange(range, 0.5, 0.2, 100, 3_000), [1_100, 1_600]);
  assert.deepEqual(zoomChartRange(range, 0.01, 0.5, 100, 3_000), [1_450, 1_550]);
});

test("viewport allows room for history and keeps the live edge inside the chart", () => {
  assert.deepEqual(constrainChartRange([0, 100], 100, 500, true), [50, 150]);
  assert.deepEqual(constrainChartRange([0, 100], 100, 500, false), [97.5, 197.5]);
  assert.deepEqual(constrainChartRange([500, 600], 100, 500, false), [406, 506]);
  assert.deepEqual(liveChartRange(500, 100), [402.5, 502.5]);
});

test("RSI scale follows the visible samples without losing the strategy guides", () => {
  const points = [{ tsMs: 10, value: 50 }, { tsMs: 20, value: 52 }, { tsMs: 100, value: 96 }];
  assert.deepEqual(visibleRsiRange(points, [10, 20], [42, 62]), [39, 65]);
  assert.deepEqual(visibleRsiRange(points, [100, 110]), [86, 100]);
  assert.deepEqual(visibleRsiRange([{ tsMs: 10, value: 1 }], [0, 20]), [0, 14]);
});

test("RSI scales the line between samples and does not interpolate missing data", () => {
  const points = [{ tsMs: 0, value: 10 }, { tsMs: 10, value: 30 }];
  assert.deepEqual(visibleRsiRange(points, [4, 6]), [13, 27]);
  assert.equal(visibleRsiRange([points[0], { tsMs: 5, value: null }, points[1]], [4, 6]), undefined);
});
