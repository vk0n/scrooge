const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync, existsSync } = require("node:fs");
const { resolve, dirname } = require("node:path");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const ts = require("typescript");

// Render the actual component modules without adding a DOM or test framework.
const cache = new Map();
function load(base) {
  if (cache.has(base)) return cache.get(base);
  if (base.endsWith(".module.css")) return { default: new Proxy({}, { get: (_, name) => name }) };
  const file = [base + ".ts", base + ".tsx"].find(existsSync);
  const { outputText } = ts.transpileModule(readFileSync(file, "utf8"), {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
  });
  const exports = {};
  cache.set(base, exports);
  new Function("exports", "require", outputText)(exports, name =>
    name.startsWith(".") ? load(resolve(dirname(file), name)) : require(name));
  return exports;
}
const ui = name => load(resolve(__dirname, "../components/ui", name));
const render = (component, props) => renderToStaticMarkup(React.createElement(component, props));
const { financialText, resultTone } = load(resolve(__dirname, "../lib/financial-display"));

test("all Bargain surfaces share the six-character reference", () => {
  const { swingReference } = load(resolve(__dirname, "../lib/bargain-display"));
  assert.equal(swingReference("swing-132a-9ae7ff"), "#9AE7FF");
});

test("a detailed asset row preserves its metrics and disclosure state", () => {
  const html = render(ui("Scrooge").AssetRow, {
    asset: "BTC", value: 100, gain: -2, expanded: true, children: "Stack · Total Gain"
  });
  assert.match(html, /aria-expanded="true"/);
  assert.match(html, /data-gain="loss"/);
  assert.match(html, /Stack · Total Gain/);
});

test("Bargain readings distinguish unknown distance from an armed pullback", () => {
  const { BargainProgress } = ui("Scrooge");
  const pending = render(BargainProgress, { phase:"Static", next:"Goal +4%", distance:null, schedule:"Adaptive tomorrow" });
  assert.match(pending,/Pending/);
  assert.doesNotMatch(pending, /0.00%|progress/);
  const armed = render(BargainProgress, { phase:"Armed", next:"Peak", pullback:{value:1,threshold:3} });
  assert.match(armed,/<progress[^>]*max="3"[^>]*value="1"/);
});

test("Ledger keeps the full narration, restoration key and machine time", () => {
  const children = "I sold the coins. I’ll keep the proceeds for this Bargain.";
  const html = render(ui("Scrooge").LedgerEntry, {
    children, "data-entry":"event-1", dateTime:"2026-12-28T12:00:00Z", timeLabel:"12:00", source:"Treasury"
  });
  assert.ok(html.includes(children));
  assert.match(html,/data-entry="event-1"/);
  assert.match(html,/<time[^>]+dateTime="2026-12-28T12:00:00Z"/i);
});

test("Pagination separates navigation from commands and keeps first-page access", () => {
  const Pagination = ui("Pagination").Pagination;
  const props = {label:"Trade history pages", start:1, end:5, total:11, first:()=>{}};
  assert.equal(render(Pagination,props),"");
  const first = render(Pagination,{...props,next:()=>{}});
  assert.match(first,/1–5 of 11/);
  assert.match(first,/aria-label="Later" disabled/);
  assert.doesNotMatch(first,/dialog-user-btn|Showing|Latest/);
  const last = render(Pagination,{...props,start:11,end:11,previous:()=>{}});
  assert.match(last,/aria-label="Latest"/);
  assert.match(last,/aria-label="Earlier" disabled/);
  const sorted = render(Pagination,{...props,sorted:true,loading:true,previous:()=>{},next:()=>{}});
  assert.match(sorted,/First page/);
  assert.match(sorted,/Previous/);
  assert.equal(sorted.match(/disabled/g).length,3);
});

test("Office names Bitcoin and keeps leverage figures out of Scrooge's greeting", () => {
  const { officeGreeting } = load(resolve(__dirname, "../app/dashboard/OfficeStatus"));
  const data = { warnings:[], symbol:"BTCUSDT", leverage:3, bot_status:{code:"looking_for_buy_opportunity"} };
  assert.match(officeGreeting(data),/watching Bitcoin/);
  for (const side of ["long","short"]) {
    const trade = {...data,open_trade_info:{side,trail_active:true}};
    assert.equal(officeGreeting(trade),"I'm managing your leveraged Bitcoin trade. The Tail Guard is armed.");
    assert.equal(officeGreeting({...trade,leverage:1,open_trade_info:{side}}),"I'm managing your Bitcoin trade.");
    assert.match(officeGreeting({...trade,trading_enabled:false}),/paused new trades/);
    assert.doesNotMatch(officeGreeting({...trade,symbol:"ETHUSDT",leverage:null}),/Bitcoin|leverage/);
  }
});

test("Office search and rest have icons and yield to exchange checks", () => {
  const { TradeState } = load(resolve(__dirname, "../app/dashboard/OfficeStatus"));
  for (const [code,label] of [["looking_for_buy_opportunity","Seeking Long"],["looking_for_sell_opportunity","Seeking Short"],["resting","Resting"]]) {
    const data = { bot_status:{code} };
    const html = render(TradeState,{data});
    assert.ok(html.includes(label) && html.includes("<svg"));
    assert.match(render(TradeState,{data:{...data,trading_enabled:false}}),/Resting/);
    assert.match(render(TradeState,{data:{...data,futures_guard:{pending:"Entry"}}}),/Entry pending/);
    assert.match(render(TradeState,{data:{...data,futures_guard:{issue:"Review"}}}),/Blocked/);
  }
});

test("Office shows only the market mood and matching trend icon", () => {
  const { MarketIntelligence } = load(resolve(__dirname, "../components/MarketIntelligence"));
  for (const [votes,mood,trend] of [
    [[1,-1,0],"Mixed","mixed"], [[0,0,0],"Neutral","neutral"],
    [[1,1,-1],"Leaning bullish","up"], [[-1,0,0],"Leaning bearish","down"],
    [[1,1,0],"Bullish","up"], [[-1,-1,0],"Bearish","down"],
    [null,"Awaiting data","waiting"]
  ]) {
    const html=render(MarketIntelligence,{votes});
    assert.equal(html.replace(/<[^>]*>/g,""),"Market"+mood);
    assert.ok(html.includes(`data-trend="${trend}"`));
  }
});

test("Assets shows priced movements separately from the outlook", () => {
  const { AssetMovement } = load(resolve(__dirname, "../app/treasury/AssetMovement"));
  const holdings = [2,-4,0,null,9,10].map((value,i) => ({
    asset_symbol:`A${i}`, quantity:i===5 ? 0 : 1, is_dry_powder:i===4, rolling_24h_change_pct:value
  }));
  const html = render(AssetMovement,{holdings});
  const content = html.replace(/<[^>]*>/g, "");
  for (const text of ["1 up","1 down","24h","1 flat","1 without","A0","A1"])
    assert.ok(content.includes(text),text);
  assert.doesNotMatch(html,/A4|A5|<details|NaN/);
  assert.doesNotMatch(html,/Buybacks|Static|Armed|Committed|Recovery gap/);
  const empty = render(AssetMovement,{holdings:[]});
  assert.match(empty,/No assets held/);
});

test("collapsed Trade keeps the same progress marker without the level details", () => {
  const { TradeProgress } = load(resolve(__dirname, "../app/dashboard/TradeProgress"));
  const { computeTradeProgress } = load(resolve(__dirname, "../lib/trade-progress"));
  for (const side of ["long", "short"]) {
    const sign = side === "long" ? 1 : -1;
    const progress = computeTradeProgress(100 - sign * 10, 100, 100 + sign * 10, 100 + sign * 5,
      {side,tailGuardArmed:false,trailPrice:null,trailPeakPrice:null});
    const props = {progress,formatPrice:String};
    const compact = render(TradeProgress, {...props,compact:true});
    const full = render(TradeProgress, props);
    for (const html of [compact,full]) assert.match(html, /class="price" style="left:75%"/);
    assert.doesNotMatch(compact, /class="levels"|class="caption"|class="header"/);
    assert.match(full, /class="levels"/);
  }
});

test("Ledger preserves every word of Scrooge's narration when highlighting the result", () => {
  const { splitResult } = load(resolve(__dirname, "../lib/ledger-display"));
  for (const message of ["Good day, Sir.", "I closed the Trade.\nA fine day, Sir!  Result: +$12.00",
    "I closed the Trade.\r\nResult: −$1.00", "Result: $0.00"]) {
    const { lead, result } = splitResult(message);
    assert.equal(lead + (result ?? ""), message);
    assert.equal(!!result, message.includes("Result:"));
  }
});

test("unknown, zero and a loss smaller than display precision remain distinct", () => {
  for (const n of [null, undefined, Infinity, -Infinity, NaN]) {
    assert.equal(financialText(n, "USD", true), "—");
    assert.equal(resultTone(n), "neutral");
  }
  assert.equal(financialText(-0, "USD", true), "$0.00");
  assert.equal(financialText(-.0001, "USD", true), ">−$0.01");
  assert.equal(financialText(.0001, "%"), "<0.01%");
  assert.equal(financialText(1200, "count"), "1,200");
  assert.equal(financialText(2.65, "%", true), "+2.65%");
  assert.equal(financialText(.00000001, {asset:"BTC"}, true), "+0.00000001\u00a0BTC");
  assert.equal(financialText(1e-9, {asset:"ETH"}, false, 9), "0.000000001\u00a0ETH");
  assert.equal(financialText(null, "%", true, 2, true), "—");
  assert.equal(financialText(-.00000001, "USD", true, 6, true), ">−$0.000001");
  assert.equal(financialText(1.1, "USD", false, 6, true), "$1.1");
});

test("positive balances stay plain; a financial outcome has a sign and tone", () => {
  const { FinancialValue } = ui("Financial");
  const props = { unit:"USD", value:4332.6 };
  assert.doesNotMatch(render(FinancialValue, props), /data-tone|\+/);
  assert.match(render(FinancialValue, {...props, outcome:true}), /data-tone="profit".*\+\$4,332.60/);
  assert.match(render(FinancialValue, {...props, value:null}), /Unavailable/);
});

test("instruction openers never implicitly submit and busy actions cannot repeat", () => {
  const { CloseTradeAction, Button, ContractAction } = ui("Actions");
  for (const [pnl, tone] of [[-1,"loss"],[1,"profit"],[0,"neutral"],[null,"neutral"]]) {
    const html = render(CloseTradeAction, {pnl, onReview:()=>assert.fail()});
    assert.match(html, new RegExp(`data-tone="${tone}"`));
    assert.match(html, /type="button"/);
    assert.match(html, /aria-haspopup="dialog"/);
  }
  assert.match(render(Button,{pending:true}), /disabled="".*aria-busy="true"/);
  assert.match(render(ContractAction,{area:"Treasury"}), /aria-label="Treasury: My Contract"/);
});

test("field labels, hints and errors are linked even when callers supply an ID", () => {
  const html = render(ui("Fields").Input,{id:"qty",label:"Quantity",hint:"BTC",error:"Required"});
  assert.match(html, /for="qty"/);
  assert.match(html, /aria-invalid="true"/);
  const ids = html.match(/aria-describedby="([^"]+)"/)[1].split(" ");
  assert.equal(ids.length,2);
  for (const id of ids) assert.ok(html.includes(`id="${id}"`));
});

test("the daily view has two sections without jump controls; healthy states are silent", () => {
  const html = render(ui("Navigation").DailySections,{label:"Office",first:"Status",second:"History"});
  assert.equal(html.match(/<section>/g).length, 2);
  assert.doesNotMatch(html, /<button|<a /);
  const { RiskNotice, AssetRow } = ui("Scrooge");
  assert.equal(render(RiskNotice,{}), "");
  assert.match(render(RiskNotice,{urgent:true,issue:"Unconfirmed"}), /role="alert"/);
  assert.match(render(AssetRow,{asset:"BTC",gain:-1,value:1200}), /data-gain="loss"/);
});
