const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");

const read = path => readFileSync(join(__dirname, "..", path), "utf8");
const css = read("styles/tokens.css");
const [defaults, reduced] = css.split("@media (prefers-reduced-motion: reduce)");
const declarations = source => new Map(Array.from(
  source.matchAll(/--sds-([\w-]+):\s*([^;]+);/g), m => [m[1], m[2]]
));
const tokens = declarations(defaults.split("@media")[0]);

function resolve(name, chain = []) {
  assert.ok(tokens.has(name), `Unknown token: ${name}`);
  assert.ok(!chain.includes(name), `Cycle: ${chain.join(" → ")} → ${name}`);
  return tokens.get(name).replace(/var\(--sds-([\w-]+)\)/g,
    (_, next) => resolve(next, [...chain, name]));
}

test("foundation and layout references resolve without missing or cyclic tokens", () => {
  for (const key of tokens.keys()) resolve(key);
  for (const path of ["styles/tokens.css", "styles/foundations.css", "components/ui/ui.css", "app/globals.css", "app/mobile.css", "app/workspace.css", "app/terminal.css"]) {
    for (const [, key] of read(path).matchAll(/var\(--sds-([\w-]+)/g)) resolve(key);
  }
});

function rgb(hex) {
  assert.match(hex, /^#[a-f0-9]{6}$/i);
  return hex.slice(1).match(/../g).map(channel => parseInt(channel, 16));
}

function luminance(channels) {
  const [r, g, b] = channels.map(channel => {
    const c = channel / 255;
    return c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4;
  });
  return .2126 * r + .7152 * g + .0722 * b;
}

function contrast(fg, bg, min = 4.5) {
  const a = luminance(rgb(resolve(fg)));
  const b = luminance(Array.isArray(bg) ? bg : rgb(resolve(bg)));
  const ratio = (Math.max(a, b) + .05) / (Math.min(a, b) + .05);
  assert.ok(ratio >= min, `${fg} on ${bg}: ${ratio.toFixed(2)} < ${min}`);
}

test("financial figures, text and essential cues contrast with their surfaces", () => {
  for (const bg of ["canvas", "panel", "paper", "inset", "control", "hover"]) {
    for (const fg of ["text", "muted", "profit", "loss", "neutral", "error", "warning", "owner", "selection"]) {
      contrast(fg, bg);
    }
    contrast("focus", bg, 3);
    contrast("field-edge", bg, 3);
  }
  contrast("selection-on-tint", "selection-fill");
  contrast("danger-text", "danger-fill");
  for (const stop of resolve("owner-fill").match(/#[\da-f]{6}/gi)) contrast("owner-text", rgb(stop));
  // Composite both ends of the translucent burgundy strip over the underlying paper.
  const stops = [...resolve("speech-fill").matchAll(/rgb\((\d+) (\d+) (\d+) \/ (\d+)%\)/g)];
  assert.equal(stops.length, 2);
  for (const [, r, g, b, pct] of stops) {
    const alpha = Number(pct) / 100;
    const paper = rgb(resolve("paper"));
    contrast("speech-text", [r,g,b].map((v,i) => alpha * Number(v) + (1-alpha) * paper[i]));
  }
});

test("type scale grows with the user's root size and reduced motion eliminates travel", () => {
  let previous = 0;
  for (const role of ["chart", "meta", "support", "body", "reading", "heading", "figure", "result"]) {
    const size = resolve(`type-${role}`);
    assert.match(size, /^[.\d]+rem$/);
    assert.ok(parseFloat(size) > previous);
    previous = parseFloat(size);
  }
  const overrides = declarations(reduced);
  for (const [key, value] of tokens) {
    if (value.endsWith("ms")) assert.equal(overrides.get(key), "0ms", key);
  }
});
