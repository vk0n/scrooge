type Holding = {
  asset_symbol: string;
  is_dry_powder: boolean;
  allocation_pct: number | null;
};

const colors = ["#e2b65e", "#60bcb9", "#929ce6", "#d79272", "#b68cc9"];

export function spotAllocation(holdings: Holding[], reservePct: number) {
  // The reserve already includes dry powder and the BNB set aside for fees.
  const assets = holdings
    .filter(h => !h.is_dry_powder && (h.allocation_pct ?? 0) > 0)
    .map(h => ({ label: h.asset_symbol, pct: h.allocation_pct ?? 0 }))
    .sort((a, b) => b.pct - a.pct);
  const visible = assets.length > colors.length ? colors.length - 1 : assets.length;
  const slices = assets.slice(0, visible).map((asset, i) => ({ ...asset, color: colors[i] }));
  if (visible < assets.length) {
    const pct = assets.slice(visible).reduce((sum, asset) => sum + asset.pct, 0);
    slices.push({ label: "Other", pct, color: "#596880" });
  }
  if (reservePct > 0) slices.push({ label: "Reserve", pct: reservePct, color: "#b6c9dc" });
  let offset = 0;
  const segments = slices.map(slice => {
    const start = offset;
    offset += slice.pct;
    const gap = slices.length > 1 ? Math.min(0.55, slice.pct * 0.1) : 0;
    return { ...slice, start, length: slice.pct - gap };
  });
  return { count: assets.length, segments };
}
