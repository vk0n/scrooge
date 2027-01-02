const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const ts = require("typescript");

function load(name, imports = {}, globals = {}) {
  const source = readFileSync(join(__dirname, "../lib", name + ".ts"), "utf8");
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
  });
  const exports = {};
  new Function("exports", "require", ...Object.keys(globals), outputText)(
    exports, key => imports[key], ...Object.values(globals),
  );
  return exports;
}

const { sendInstruction } = load("futures-instructions");
const { spotAllocation } = load("spot_allocation");
const { dailyWindow, dailySeries, nearestPosition } = load("spot_timeline");
const { computeTradeProgress } = load("trade-progress");

test("reusing decimal formats preserves precision across panels and new prices", () => {
  const { formatDecimal } = load("decimal-format");
  for (const [min,max] of [[0,2],[2,2],[0,8],[2,6],[0,2]]) {
    const reference = new Intl.NumberFormat("en-US", { minimumFractionDigits:min, maximumFractionDigits:max });
    for (const value of [0,1.2,-0.00000123,123456.78912345]) {
      assert.equal(formatDecimal(value,min,max),reference.format(value));
    }
  }
});

test("The bell silences only the system sound after successful foreground playback", async () => {
  const handlers = {};
  const alerts = [];
  let plays = 0, blocked = false, focused = true;
  const serviceWorker = new EventTarget();
  const { listenForBell } = load("push", {}, {
    navigator: { serviceWorker }, window: { setTimeout, clearTimeout },
    document: { visibilityState: "visible", hasFocus: () => focused },
    Audio: class {
      async play() { if (blocked) throw new Error("Autoplay blocked"); plays++; }
      pause() {}
    }
  });
  const client = {
    focused: true, visibilityState: "visible",
    postMessage(data, ports) { serviceWorker.dispatchEvent(new MessageEvent("message", { data, ports })); }
  };
  const self = {
    addEventListener(type, handler) { handlers[type] = handler; },
    clients: { matchAll: async () => [client, client] },
    registration: { showNotification(title, options) { alerts.push(options); } }
  };
  new Function("self", "Notification", readFileSync(join(__dirname, "../public/sw.js"), "utf8"))(
    self, { prototype: { silent: false } }
  );
  const stop = listenForBell();
  const push = () => new Promise(resolve => handlers.push({
    data: { json: () => ({ url: "/dashboard?report=1" }) }, waitUntil: resolve
  }));
  await push();
  blocked = true;
  await push();
  blocked = false;
  focused = false;
  await push();
  client.focused = false;
  await push();
  stop();
  assert.equal(plays, 1);
  assert.deepEqual(alerts.map(a => a.silent), [true, undefined, undefined, undefined]);
  assert.ok(alerts.every(a => a.data.url === "/dashboard?report=1"));
});

test("Trade Progress maps the entry proportionally and gain to the right on both sides", () => {
  for (const sign of [1, -1]) {
    const options = { side: sign === 1 ? "long" : "short", tailGuardArmed:false };
    const at = price => computeTradeProgress(100 - sign * 6, 100, 100 + sign * 2, price, options);
    assert.equal(at(100).entryPercent, 75);
    assert.equal(at(100 + sign).currentPercent, 87.5);
    assert.equal(at(100 + sign).tone, "positive");
    assert.equal(at(100 - sign).tone, "negative");
    assert.equal(at(null).currentPercent, null);
    assert.equal(at(100 + sign * 5).currentPercent, 100);
    assert.equal(at(100 - sign * 9).currentPercent, 0);
  }
});

test("Tail Guard zooms into trail-to-extreme and never invents an unavailable peak", () => {
  const options = {side:"short", tailGuardArmed:true, trailPrice:90, trailPeakPrice:89};
  const result = computeTradeProgress(90, 100, 92, 89.75, options);
  assert.equal(result.currentPercent, 25);
  assert.equal(result.entryPercent, null);
  assert.equal(result.endLabel, "Min");
  for (const trailPeakPrice of [null,90,91]) {
    assert.equal(computeTradeProgress(90,100,92,89.75,{...options,trailPeakPrice}),null);
  }
});

test("Daily Report uses separate Trade and Bargain summaries and omits idle sections", () => {
  const { dailyActivity } = load("daily_report");
  assert.equal(dailyActivity("Trade", {closed:0, opened:1}), "I opened 1 Trade.");
  assert.equal(dailyActivity("Trade", {closed:2, opened:1}), "I closed 2 Trades and opened a new one.");
  assert.equal(dailyActivity("Bargain", {closed:1, opened:2}), "I closed 1 Bargain and opened 2 new ones.");
  assert.equal(dailyActivity("Bargain", {closed:4, opened:0}), "I closed 4 Bargains.");
  assert.equal(dailyActivity("Trade", {closed:0, opened:0}), "");
});

test("Timeline uses UTC calendar windows and breaks lines at missing dates and readings", () => {
  const points = ["2025-12-25","2025-12-26","2025-12-28","2025-12-29","2026-01-01"]
    .map((snapshot_date,i) => ({snapshot_date,value:[10,20,30,null,40][i]}));
  assert.deepEqual(dailyWindow(points,7),points.slice(1));
  assert.deepEqual(dailyWindow(points,0),points);
  const chart = dailySeries(points,false);
  assert.deepEqual(chart.segments.map(s=>s.length),[2,1,1]);
  assert.deepEqual(chart.positions,[0,1/7,3/7,4/7,1]);
  assert.equal(nearestPosition(chart.positions,0.69),3);
  assert.equal(nearestPosition(chart.positions,1.1),4);
  assert.equal(nearestPosition(chart.positions,-1),0);
});

test("HODL keeps the zero baseline, isolated marks and unavailable data distinct", () => {
  const point = {snapshot_date:"2026-01-01",value:0};
  assert.equal(dailySeries([],true),null);
  assert.equal(dailySeries([{...point,value:null}],true),null);
  const flat=dailySeries([point],true);
  assert.equal(flat.base,50);
  assert.deepEqual(flat.segments,[[{x:50,y:50}]]);
  for(const value of [-32,32]){
    const chart=dailySeries([{...point,value}],true);
    assert.equal(chart.base,chart.y(0));
    assert.equal(chart.y(value)<chart.base,value>0);
  }
});

test("Treasury Map counts reserve once and groups only smaller positions", () => {
  const assets = [5, 20, 15, 10, 12, 18].map((allocation_pct, i) => ({
    asset_symbol: `A${i}`, allocation_pct, is_dry_powder: false
  }));
  const { count, segments } = spotAllocation([
    ...assets, { asset_symbol:"USDT", is_dry_powder:true, allocation_pct:18 },
    { asset_symbol:"UNKNOWN", allocation_pct:null }
  ], 20);
  assert.equal(count, 6);
  assert.deepEqual(segments.map(s => [s.label, s.pct]), [
    ["A1",20], ["A5",18], ["A2",15], ["A4",12], ["Other",15], ["Reserve",20]
  ]);
  assert.equal(segments.at(-1).start, 80);
});

test("Treasury Map handles empty, reserve-only and small allocations", () => {
  assert.deepEqual(spotAllocation([], 0).segments, []);
  assert.equal(spotAllocation([], 100).segments[0].length, 100);
  const small = spotAllocation([{ asset_symbol:"BTC", allocation_pct:0.001 }], 99.999);
  assert.ok(small.segments[0].length > 0);
  assert.equal(small.count, 1);
});
const { vaultReserve } = load("vault-reserve");
const { confirmedFill, spotEntriesMatch, transferMatches } = load("spot-receipts");

test("Treasury requires a confirmed change to the reviewed revision", () => {
  const receipt = {action:"spot_entries",status:"completed",result:{paused:true,revision:4}};
  assert.equal(spotEntriesMatch(receipt,true,3),true);
  assert.equal(spotEntriesMatch(receipt,false,3),false);
  assert.equal(spotEntriesMatch(receipt,true,2),false);
  for (const override of [{confirmation_expired:true},{status:"pending"},{action:"stop"},{result:null}])
    assert.equal(spotEntriesMatch({...receipt,...override},true,3),false);
});
const { selectionFor, panelUrl, splitBounds, readWorkspace } = load("workspace");

test("desktop ledger history keeps one map subject and preserves the timestamp", () => {
  const at = "2026-11-18T09:00:00+02:00";
  const query = (order, asset) => new URL(panelUrl("/logs",readWorkspace(),order,asset,at),"https://localhost").searchParams;
  assert.equal(query(null,null).get("at"),at);
  assert.equal(query("1",null).has("at"),false);
  assert.equal(query(null,"SOL").has("at"),false);
});

test("desktop navigation keeps the opposite panel and selected Bargain", () => {
  const start = { left: "/treasury", right: "/chart" };
  const ledger = new URL(panelUrl("/logs", start, "order + 5"), "http://localhost");
  assert.equal(ledger.searchParams.get("bargain"), "order + 5");
  assert.deepEqual(selectionFor(ledger.pathname, ledger.searchParams, readWorkspace()),
    { left: "/treasury", right: "/logs" });
  assert.deepEqual(selectionFor("/chart", new URLSearchParams("bargain=1"), readWorkspace()), start);
  assert.deepEqual(selectionFor("/chart", new URLSearchParams("asset=SOL"), readWorkspace()), start);
  assert.deepEqual(selectionFor("/dashboard", new URLSearchParams("right=/login"), start),
    { left: "/dashboard", right: "/chart" });
});

test("workspace preferences are bounded and optional", () => {
  const localStorage = {getItem: () => '{"split":999,"left":"external","right":"/logs"}'};
  assert.deepEqual(load("workspace", {}, {localStorage}).readWorkspace(), {left:"/dashboard",right:"/logs",split:50});
  assert.equal(readWorkspace().split, 50);
  for (const [saved, expected] of [[{split:45},50],[{split:62},62],[{split:45,defaultSplit:50},45]]) {
    const storage = {getItem: () => JSON.stringify(saved)};
    assert.equal(load("workspace", {}, {localStorage:storage}).readWorkspace().split, expected);
  }
  for (const width of [928, 992, 1068, 1148, 1248, 1334]) {
    const { min, max } = splitBounds(width);
    assert.ok(min < max && min + max === 100);
    assert.ok(width * min / 100 >= 440);
  }
  for (const width of [1352, 1392, 1872, 2512, 3392]) {
    const { min, max } = splitBounds(width);
    assert.ok(min <= 45 && max >= 55 && width * min / 100 >= 600 && width * (100-max) / 100 >= 600);
  }
});

test("Office and Market Map share one socket until the final subscriber leaves", () => {
  const sockets = [];
  class Socket {
    static OPEN = 1;
    constructor() { sockets.push(this); }
    close() { this.closed = true; }
  }
  const { subscribeStatus } = load("status-stream", {"./api": {buildWebSocketUrl: () => "ws://localhost/ws/status"}},
    {WebSocket: Socket, window: {clearTimeout}});
  const messages = [];
  const first = subscribeStatus(() => {}, () => messages.push("office"));
  const second = subscribeStatus(() => {}, () => messages.push("map"));
  assert.equal(sockets.length, 1);
  const send = () => sockets[0].onmessage({data: '{"type":"status","data":{}}'});
  send();
  first();
  assert.ok(!sockets[0].closed);
  send();
  second();
  assert.ok(sockets[0].closed);
  send();
  assert.deepEqual(messages, ["office", "map", "map"]);
});
const receipt = (step, status) => ({ command_id: step, action: step.replaceAll("-", "_"), status });

function apiAt(pathname, status, search="") {
  const events = [];
  const navigations = [];
  const window = {
    location: { pathname, search, replace: path => navigations.push(path) },
    dispatchEvent: event => events.push(event.type),
  };
  const fetch = async () => new Response('{"detail":"Unauthorized"}', { status });
  return { ...load("api", {}, { window, fetch }), events, navigations };
}

test("Daily Report retains only its date through session expiry", async () => {
  const api = apiAt("/dashboard",401,"?daily=2026-12-29&next=/logs");
  await assert.rejects(api.fetchApi("/api/auth/session"));
  assert.deepEqual(api.navigations,["/login?daily=2026-12-29"]);
  assert.equal(apiAt("/login",401,"?daily=invalid").dailyQuery(),"");
});

test("protected 401s clear the view and replace it with login once", async () => {
  const api = apiAt("/treasury", 401);
  const results = await Promise.allSettled([api.fetchApi("/api/portfolio"), api.fetchApi("/api/auth/session")]);
  assert.ok(results.every(result => result.status === "rejected" && /API 401/.test(result.reason.message)));
  assert.deepEqual(api.events, [api.SESSION_EXPIRED_EVENT]);
  assert.deepEqual(api.navigations, ["/login"]);
});

test("login errors and transient API failures do not navigate", async () => {
  for (const [page, endpoint, status] of [
    ["/login", "/api/auth/session", 401],
    ["/dashboard", "/api/auth/login", 401],
    ["/treasury", "/api/portfolio", 503],
  ]) {
    const api = apiAt(page, status);
    await assert.rejects(api.fetchApi(endpoint), new RegExp(`API ${status}`));
    assert.deepEqual(api.events, []);
    assert.deepEqual(api.navigations, []);
  }
});

test("only an unauthorized WebSocket close redirects to login", () => {
  const api = apiAt("/logs", 401);
  assert.equal(api.handleWebSocketAuthClose(1006), false);
  assert.deepEqual(api.navigations, []);
  assert.equal(api.handleWebSocketAuthClose(4401), true);
  assert.deepEqual(api.events, [api.SESSION_EXPIRED_EVENT]);
  assert.deepEqual(api.navigations, ["/login"]);
});

test("clause edits preserve unrelated values and review just the changed levels", () => {
  const { clauseDraft, changes } = load("parchment");
  const values = {
    signal: { levels_pct: [2], accumulation_levels_pct: [10], base_tranches_pct: [10], accumulation_tranches_pct: [3] },
    progression: { close_profit_pct: 5 }, waiter_cleanup: { enabled: true, aging: [] }, extra: 23
  };
  const form = new FormData();
  form.set("progression.close_profit_pct", "6");
  form.set("waiter_cleanup.enabled", "true");
  form.set("signal.levels_pct.0", "2");
  const draft = clauseDraft(values, form);
  assert.equal(draft.extra, 23);
  assert.deepEqual(changes("treasury", values, draft), [["Fallback Goal", "5% → 6%"]]);
  assert.equal(values.progression.close_profit_pct, 5);
});

test("restart requires a matching bot receipt and a fresh read, never a second POST", async () => {
  for (const [receipt, saved, success] of [
    [{ status: "completed", result: { revision: "a" } }, "a", true],
    [{ status: "completed", result: { revision: "a" } }, "b", false],
    [{ status: "completed" }, "a", false],
    [{ status: "failed" }, "a", false]
  ]) {
    const calls = [];
    const { confirmedReload } = load("parchment", { "./api": { fetchApi: async path => {
      calls.push(path);
      return [{command_id: "id"}, receipt, {revision: saved}][calls.length - 1];
    } } });
    const task = confirmedReload("/rules", "a");
    if (success) assert.equal((await task).revision, "a");
    else await assert.rejects(task);
    assert.deepEqual(calls, ["/api/control/restart", "/api/control/commands/id",
      ...(receipt.status === "completed" ? ["/rules"] : [])]);
  }
});

test("a processed command alone is not a fill; BNB fuel uses net received", () => {
  const command = receipt("spot_order", "completed");
  assert.equal(confirmedFill(command, "a", false), null);
  command.result = { intent_id: "a", executed_quantity: 0.5 };
  assert.equal(confirmedFill(command, "b", false), null);
  assert.equal(confirmedFill(command, "a", false), 0.5);
  assert.equal(confirmedFill({ ...command, confirmation_expired: true }, "a", false), null);
  command.action = "spot_fee_fuel";
  assert.equal(confirmedFill(command, "a", true), null);
  command.result.fee_fuel_bnb_received = 0.499;
  assert.equal(confirmedFill(command, "a", true), 0.499);
  assert.equal(confirmedFill(command, "a", false), null);
});

test("a transfer must match Binance confirmation, amount and direction", () => {
  const command = receipt("treasury_transfer", "completed");
  command.result = { direction: "to_office", quantity: 10 };
  assert.equal(transferMatches(command, "to_office", 10), false);
  command.result.exchange_transfer_id = "123";
  assert.equal(transferMatches(command, "to_office", 10), true);
  assert.equal(transferMatches(command, "from_office", 10), false);
  assert.equal(transferMatches(command, "to_office", 1), false);
  assert.equal(transferMatches({ ...command, status: "failed" }, "to_office", 10), false);
});

function office() {
  const sent = [];
  const reports = [];
  return {
    sent, reports,
    submit: async step => {
      sent.push(step);
      return receipt(step, "pending");
    },
    wait: async () => {},
    read: async step => receipt(step, "completed"),
    report: result => reports.push(result),
  };
}

test("pause can complete before a failed close without masking it", async () => {
  const client = office();
  let resolveClose;
  const delayed = new Promise(resolve => { resolveClose = resolve; });
  client.read = async id => {
    if (id === "close-position") return delayed;
    return receipt(id, "completed");
  };
  client.report = result => {
    client.reports.push(result);
    if (result.status === "completed") resolveClose(receipt("close-position", "failed"));
  };
  await sendInstruction("stop", true, client);
  assert.deepEqual(client.sent, ["close-position", "stop"]);
  assert.deepEqual(client.reports.slice(-2), [receipt("stop", "completed"), receipt("close-position", "failed")]);
});

test("lost POST replies are not retried and do not erase the other receipt", async () => {
  for (const lost of ["close-position", "stop"]) {
    const client = office();
    const submit = client.submit;
    client.submit = async step => {
      const result = await submit(step);
      if (step === lost) throw new Error("disconnected");
      return result;
    };
    await sendInstruction("stop", true, client);
    assert.deepEqual(client.sent, lost === "stop" ? ["close-position", "stop"] : ["close-position"]);
    const unknown = client.reports.find(r => r.status === "unknown");
    assert.equal(unknown.action, receipt(lost).action);
    if (lost === "stop") assert.ok(client.reports.some(r => r.action === "close_position" && r.status === "completed"));
    else assert.match(unknown.message, /pause was not sent.*New entries may still be enabled/);
  }
});

test("flat office only pauses; transient errors and unrelated replies do not confirm it", async () => {
  const client = office();
  let reads = 0;
  client.read = async id => {
    reads++;
    if (reads === 1) throw new Error("offline");
    if (reads === 2) return { ...receipt(id, "failed"), command_id: "old" };
    if (reads === 3) return { ...receipt(id, "failed"), action: "start" };
    return receipt(id, "completed");
  };
  await sendInstruction("stop", false, client);
  assert.deepEqual(client.sent, ["stop"]);
  assert.deepEqual(client.reports, [receipt("stop", "pending"), receipt("stop", "completed")]);
});

test("both server and client timeouts leave the outcome unknown", async () => {
  for (const expired of [true, false]) {
    const client = office();
    let reads = 0;
    client.read = async id => {
      reads++;
      return { ...receipt(id, expired ? "failed" : "processing"), confirmation_expired: expired };
    };
    await sendInstruction("close-position", false, client);
    assert.equal(reads, expired ? 1 : 15);
    assert.equal(client.reports.at(-1).status, "unknown");
    assert.deepEqual(client.sent, ["close-position"]);
  }
});

const summary = { dry_powder: 200, total_value: 1000, spot_fee_fuel: { book_value_quote: 20, quantity_bnb: 0.05 } };
const snapshot = total => ({ is_balance_verified: true, balances: [{ asset_symbol: "BNB", total }] });

test("reserve counts only managed cash and fuel at cost, not extra BNB", () => {
  assert.deepEqual(vaultReserve(summary, snapshot(2)), {
    total: 220, fuelValue: 20, allocationPct: 22, cashShortfall: 0, fuelShortfall: false,
  });
  assert.equal(vaultReserve({ dry_powder: 0, total_value: 0 }, null).allocationPct, 0);
});

test("only verified balances establish a fuel shortfall; fuel cannot cover a USDT shortage", () => {
  const deficient = { ...summary, vault_reserve_commitment_shortfall: 10 };
  assert.equal(vaultReserve(deficient, null).fuelShortfall, false);
  assert.equal(vaultReserve(deficient, { ...snapshot(0), is_balance_verified: false }).fuelShortfall, false);
  const reserve = vaultReserve(deficient, snapshot(0.02));
  assert.equal(reserve.fuelShortfall, true);
  assert.equal(reserve.cashShortfall, 10);
});
