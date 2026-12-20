import { fetchApi } from "./api";

export type Scope = "office" | "treasury";
export type Sheet = { revision: string; raw_text: string; editable?: object; rules?: object };
type Field = {
  path: string; label: string; unit?: string;
  min?: number; max?: number; integer?: boolean; optional?: boolean;
  options?: string[]; pattern?: string;
};
type Clause = { title: string; fields: Field[] };

function field(path: string, label: string, unit = "", min?: number, max?: number): Field {
  return { path, label, unit, min, max };
}
function toggle(path: string, label: string): Field {
  return { path, label, options: ["true", "false"] };
}
function rsi(key: string, label: string) {
  return field("params.rsi_" + key, label, "RSI", 0, 100);
}

const office: Clause[] = [
  { title: "Market mandate", fields: [
    { path: "symbol", label: "Futures pair", pattern: "[a-zA-Z0-9]{3,20}" },
    { ...field("leverage", "Leverage", "x", 1, 125), integer: true },
    { path: "strategy_mode", label: "Decision mode", options: ["realtime", "discrete"] },
    toggle("use_full_balance", "Full balance"),
    { ...field("qty", "Fixed quantity", "units", 0), optional: true }
  ] },
  { title: "Observation windows", fields: [
    ...["Execution", "BB / ATR", "RSI / EMA"].map((label, i) => ({
      path: "intervals." + ["small", "medium", "big"][i], label, pattern: "[1-9][0-9]{0,4}[mhdw]"
    })),
    ...["bb", "atr", "rsi", "ema"].map(key => ({
      path: "indicator_inputs." + key, label: key.toUpperCase() + " input", options: ["closed", "intrabar"]
    }))
  ] },
  { title: "Long entry", fields: [rsi("long_open_threshold", "Long open"), rsi("long_qty_threshold", "Long size")] },
  { title: "Short entry", fields: [rsi("short_open_threshold", "Short open"), rsi("short_qty_threshold", "Short size")] },
  { title: "Protective terms", fields: [
    field("params.sl_mult", "Safety Net", "x ATR", 0), field("params.tp_mult", "Treasure Mark", "x ATR", 0),
    field("params.trail_atr_mult", "Tail Guard", "x ATR", 0)
  ] },
  ...["Long", "Short"].map(side => ({
    title: side + " supervision", fields: [
      rsi("extreme_" + side.toLowerCase(), side + " extreme"),
      rsi(side.toLowerCase() + "_tp_threshold", side + " treasure"),
      rsi(side.toLowerCase() + "_close_threshold", side + " exit")
    ]
  }))
];

export function valueAt(values: object, path: string): unknown {
  return path.split(".").reduce<unknown>((item, key) => (item as Record<string, unknown>)?.[key], values);
}

export function clauses(scope: Scope, values: object): Clause[] {
  if (scope === "office") return office;
  function series(key: string, label: string, max?: number) {
    const path = "signal." + key;
    return (valueAt(values, path) as number[]).map((_, i) => field(path + "." + i, label + " L" + (i + 1), "%", 0, max));
  }
  function relief(key: string, label: string) {
    const path = "waiter_cleanup." + key;
    return [
      field(path + ".min_age_days", label + " age", "days", 0),
      { path: path + ".required_reverse_level", label: label + " reverse", options: ["1", "2", "3", "4"], unit: "L" }
    ];
  }
  const aging = valueAt(values, "waiter_cleanup.aging") as object[];
  return [
    { title: "Market bell", fields: [field("signal_refresh_seconds", "Refresh", "s", 30)] },
    { title: "Signal ladders", fields: [
      ...series("levels_pct", "Bargain"), ...series("accumulation_levels_pct", "Accumulation"),
      field("signal.accumulation_cooldown_hours", "Cooldown", "h", 0),
      field("signal.accumulation_min_price_improvement_pct", "Price improvement", "%", 0, 100),
      field("signal.accumulation_rearm_recovery_pct", "Rearm recovery", "%", 0, 100),
      field("signal.accumulation_rearm_signal_above_pct", "Rearm above", "%"),
      field("signal.accumulation_rearm_confirmation_hours", "Confirmation", "h", 0)
    ] },
    { title: "Campaign stakes", fields: [
      ...series("base_tranches_pct", "Campaign", 100), ...series("accumulation_tranches_pct", "Reserve", 100)
    ] },
    { title: "Bargain goal", fields: [field("progression.close_profit_pct", "Bargain Goal", "%", 0)] },
    { title: "Inventory discipline", fields: [
      field("progression.campaign_capacity_pct", "Campaign capacity", "%", 0, 100),
      field("progression.full_deploy_threshold_pct", "Full deploy threshold", "%", 0, 100)
    ] },
    { title: "Patient waiters", fields: [
      toggle("waiter_cleanup.enabled", "Cleanup"),
      { ...field("waiter_cleanup.max_open_bargains_per_asset", "Open per asset", "", 1), integer: true },
      toggle("waiter_cleanup.aging_cleanup_enabled", "Aging"),
      ...aging.flatMap((_, i) => relief("aging." + i, "Aging " + (i + 1)))
    ] },
    { title: "Loss and capacity relief", fields: [
      toggle("waiter_cleanup.deep_loss_enabled", "Deep loss"),
      field("waiter_cleanup.deep_loss.unrealized_pnl_pct", "Deep loss PnL", "%", undefined, 0),
      ...relief("deep_loss", "Deep loss"), toggle("waiter_cleanup.capacity_cleanup.enabled", "Capacity cleanup"),
      ...relief("capacity_cleanup", "Capacity")
    ] }
  ];
}

export function clauseDraft(values: object, entries: FormData) {
  const draft = structuredClone(values);
  entries.forEach((entry, path) => {
    const parts = path.split(".");
    const key = parts.pop()!;
    const parent = (parts.length ? valueAt(draft, parts.join(".")) : draft) as Record<string, unknown>;
    const old = parent[key];
    if (typeof old === "boolean") parent[key] = entry === "true";
    else if (typeof old === "string") parent[key] = entry;
    else parent[key] = entry === "" ? null : Number(entry);
  });
  return draft;
}

export function changes(scope: Scope, before: object, after: object): [string, string][] {
  const fields = new Map<string, Field>();
  for (const values of [before, after]) {
    for (const clause of clauses(scope, values)) {
      for (const item of clause.fields) fields.set(item.path, item);
    }
  }
  const details: [string, string][] = [];
  for (const { path, label, unit } of fields.values()) {
    const from = valueAt(before, path);
    const to = valueAt(after, path);
    const format = (v: unknown) => v == null ? "unset" : typeof v === "boolean" ? (v ? "On" : "Off")
      : unit === "L" ? "L" + v : String(v) + (unit || "");
    if (from !== to) details.push([label, format(from) + " → " + format(to)]);
  }
  return details;
}

export async function confirmedReload(path: string, revision: string): Promise<Sheet> {
  const command = await fetchApi<{command_id: string}>("/api/control/restart", {
    method: "POST", signal: AbortSignal.timeout(10000)
  });
  const signal = AbortSignal.timeout(30000);
  while (!signal.aborted) {
    const receipt = await fetchApi<{status: string; result?: {revision?: string}}>(
      "/api/control/commands/" + encodeURIComponent(command.command_id), {signal}
    );
    if (receipt.status === "failed") throw new Error("I couldn't confirm the restart. Check the Ledger.");
    if (receipt.status === "completed") {
      const latest = await fetchApi<Sheet>(path, {signal});
      if (receipt.result?.revision !== revision || latest.revision !== revision) {
        throw new Error("I couldn't verify the active revision. Check the Ledger.");
      }
      return latest;
    }
    await new Promise(resolve => setTimeout(resolve, 1000));
  }
  throw new Error("Restart still unconfirmed. Check the Ledger.");
}
