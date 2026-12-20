type ReserveSummary = {
  dry_powder: number;
  total_value: number;
  vault_reserve_commitment_shortfall?: number;
  spot_fee_fuel?: { book_value_quote: number; quantity_bnb: number };
};

type BalanceSnapshot = {
  is_balance_verified: boolean;
  balances: { asset_symbol: string; total: number }[];
};

export function vaultReserve(summary: ReserveSummary, snapshot: BalanceSnapshot | null) {
  const fuel = summary.spot_fee_fuel;
  const fuelValue = fuel?.book_value_quote ?? 0;
  const total = summary.dry_powder + fuelValue;
  const shortfall = summary.vault_reserve_commitment_shortfall ?? 0;
  // External BNB can back the recorded fuel, but never increases its valuation.
  const bnb = snapshot?.is_balance_verified
    ? snapshot.balances.find(balance => balance.asset_symbol === "BNB")?.total ?? 0
    : null;
  return {
    total,
    fuelValue,
    allocationPct: summary.total_value > 0 ? total / summary.total_value * 100 : 0,
    cashShortfall: shortfall >= 0.005 ? shortfall : 0,
    fuelShortfall: bnb !== null && (fuel?.quantity_bnb ?? 0) - bnb > 1e-8,
  };
}
