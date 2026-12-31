// Landscape tablets share the workspace. Keep short phone screens single-panel.
export const DESKTOP = "(min-width: 960px) and (min-height: 540px) and (orientation: landscape)";
export const STORAGE_KEY = "scrooge.workspace.v1";
export const DEFAULT_SPLIT = 50;
export type Side = "left" | "right";
export type Selection = {left: "/dashboard" | "/treasury"; right: "/chart" | "/logs"};

export function readWorkspace() {
  let saved;
  try { saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "{}"); } catch { /* Storage may be disabled. */ }
  const selection: Selection = {
    left: saved?.left === "/treasury" ? "/treasury" : "/dashboard",
    right: saved?.right === "/logs" ? "/logs" : "/chart"
  };
  // The previous workspace persisted 45 even when the divider was never moved.
  const split = saved?.split === 45 && saved.defaultSplit === undefined
    ? DEFAULT_SPLIT : Number(saved?.split);
  return { ...selection, split: split >= 25 && split <= 75 ? split : DEFAULT_SPLIT };
}

export function selectionFor(path: string, params: URLSearchParams, previous: Selection): Selection {
  const left = path === "/dashboard" || path === "/treasury" ? path : params.get("left");
  const right = path === "/chart" || path === "/logs" ? path : params.get("right");
  return {
    left: left === "/treasury" || left === "/dashboard" ? left : params.has("bargain") || params.has("asset") ? "/treasury" : previous.left,
    right: right === "/logs" || right === "/chart" ? right : previous.right
  };
}

export function panelUrl(path: string, selection: Selection, bargain: string | null, asset: string | null = null, at:string|null=null) {
  const params = new URLSearchParams();
  if (path === "/dashboard" || path === "/treasury") params.set("right", selection.right);
  else params.set("left", selection.left);
  if (bargain) params.set("bargain", bargain);
  else if (asset) params.set("asset", asset);
  else if (at) params.set("at",at);
  return `${path}?${params}`;
}

export function splitBounds(width: number) {
  // Width excludes shell padding and the divider. Leave room to drag on tablets.
  const minPane = width < 1352 ? 440 : 600;
  const min = Math.min(49, Math.max(25, Math.ceil(minPane * 100 / width)));
  return { min, max: 100 - min };
}
