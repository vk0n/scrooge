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

const { sendInstruction } = load("office-instructions");
const { vaultReserve } = load("vault-reserve");
const { confirmedFill, transferMatches } = load("treasury-receipts");
const receipt = (step, status) => ({ command_id: step, action: step.replaceAll("-", "_"), status });

function apiAt(pathname, status) {
  const events = [];
  const navigations = [];
  const window = {
    location: { pathname, replace: path => navigations.push(path) },
    dispatchEvent: event => events.push(event.type),
  };
  const fetch = async () => new Response('{"detail":"Unauthorized"}', { status });
  return { ...load("api", {}, { window, fetch }), events, navigations };
}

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
  assert.deepEqual(changes("treasury", values, draft), [["Bargain Goal", "5% → 6%"]]);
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
    else assert.match(unknown.message, /didn't send the pause/);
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
