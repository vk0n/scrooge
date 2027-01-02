export type TreasuryReceipt = {
  command_id: string;
  action: string;
  confirmation_expired?: boolean;
  status: "pending" | "processing" | "completed" | "failed";
  message?: string;
  result?: {
    paused?: boolean;
    revision?: number;
    intent_id?: string;
    exchange_transfer_id?: string | number;
    direction?: string;
    quantity?: number;
    executed_quantity?: number;
    fee_fuel_bnb_received?: number;
  };
};

export function spotEntriesMatch(receipt: TreasuryReceipt, paused: boolean, revision: number): boolean {
  return !receipt.confirmation_expired && receipt.status === "completed" && receipt.action === "spot_entries"
    && receipt.result?.paused === paused && receipt.result.revision === revision + 1;
}

export function confirmedFill(receipt: TreasuryReceipt, intentId: string, feeFuel: boolean): number | null {
  const { result } = receipt;
  if (receipt.confirmation_expired || receipt.status !== "completed" ||
      receipt.action !== (feeFuel ? "spot_fee_fuel" : "spot_order") || result?.intent_id !== intentId) return null;
  const quantity = feeFuel ? result.fee_fuel_bnb_received : result.executed_quantity;
  return typeof quantity === "number" && Number.isFinite(quantity) && quantity > 0 ? quantity : null;
}

export function transferMatches(receipt: TreasuryReceipt, direction: "to_office" | "from_office", amount: number): boolean {
  const { result } = receipt;
  return !receipt.confirmation_expired && receipt.status === "completed" && receipt.action === "treasury_transfer"
    && !!result?.exchange_transfer_id && result.direction === direction && result.quantity === amount;
}
