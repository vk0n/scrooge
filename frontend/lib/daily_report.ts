type Activity = { closed: number; opened: number };

export function dailyActivity(noun: "Trade" | "Bargain", { closed, opened }: Activity): string {
  const count = (n: number) => `${n} ${noun}${n === 1 ? "" : "s"}`;
  if (closed && opened) return `I closed ${count(closed)} and opened ${opened === 1 ? "a new one" : `${opened} new ones`}.`;
  if (closed) return `I closed ${count(closed)}.`;
  if (opened) return `I opened ${count(opened)}.`;
  return "";
}
