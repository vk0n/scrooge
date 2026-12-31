"""Replay a single account's ordered, settled ledger in the USDT preview."""

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, localcontext


STABLE_ASSETS = frozenset({"USDT", "USDC", "FDUSD", "BUSD", "DAI", "TUSD", "USD"})
ZERO = Decimal(0)
UNIT = Decimal("1e-18")


class InvalidLedger(ValueError):
    """The projection must not publish a partial or misleading balance."""


@dataclass
class Target:
    quantity: Decimal = ZERO
    basis: Decimal | None = ZERO
    gap: Decimal = ZERO
    recovered_by_trade: Decimal = ZERO
    recovered_by_accumulation: Decimal = ZERO

    def recover(self, delta: Decimal, *, accumulation: bool) -> Decimal:
        restored = min(self.gap, max(ZERO, delta))
        self.gap += max(ZERO, -delta) - restored
        if accumulation:
            self.recovered_by_accumulation += restored
        else:
            self.recovered_by_trade += restored
        return max(ZERO, delta - restored)

    def settle_quantity(self, delta: Decimal, strategy_sell: bool, objective: str) -> Decimal:
        growth = self.recover(delta, accumulation=False) if strategy_sell else max(ZERO, delta)
        return self.quantity + (growth if objective == "accumulate_asset" else ZERO)

    def apply(self, event):
        if self.quantity != event["previous_target"]:
            raise InvalidLedger("Discontinuous target history")
        kind = event["kind"]
        expected = event["next_target"]
        if kind == "policy":
            if not self.quantity and expected:
                self.basis = None
            elif self.basis is not None and self.quantity:
                self.basis = self.basis * expected / self.quantity
        elif kind == "settlement":
            delta = event["net_asset"]
            if event["cash_gain"] != event["net_quote"]:
                raise InvalidLedger("Bargain cash does not match settled movements")
            expected = self.settle_quantity(delta, event["strategy_sell"], event["objective"])
            if delta < 0 and event["closing_price"] is None:
                raise InvalidLedger("Missing shortfall valuation")
            if self.basis is not None:
                self.basis += max(ZERO, -delta) * (event["closing_price"] or ZERO) - event["cash_gain"]
        else:
            delta = event["net_quantity"]
            if kind == "accumulation":
                if delta <= 0:
                    raise InvalidLedger("No acquired inventory")
                delta = self.recover(delta, accumulation=True)
            expected = max(ZERO, self.quantity + delta)
            if delta < 0:
                if self.quantity and self.basis is not None:
                    self.basis = self.basis * expected / self.quantity
            elif self.basis is not None:
                cost = event["acquisition_cost"]
                self.basis = self.basis + cost if cost is not None else None
        if expected != event["next_target"]:
            raise InvalidLedger("Target change does not match settlement")
        self.quantity = expected
        if not self.quantity:
            self.basis = ZERO


def project_targets(events, policies):
    """Replay explicit target changes, independently of the physical stack."""
    with localcontext() as context:
        context.prec = 86
        targets = defaultdict(Target)
        incomplete = {p["asset"] for p in policies if p.pop("missing_settlement")}
        for event in events:
            if event["asset"] not in incomplete:
                targets[event["asset"]].apply(event)
        for policy in policies:
            state = targets.get(policy["asset"])
            policy.update(effective_entry_cost=None, effective_cost_basis=None, inventory_recovery=None)
            if state is None:
                continue
            if state.quantity != policy["target_quantity"]:
                raise InvalidLedger("Target history disagrees with current policy")
            if state.quantity > Decimal("1e-8") and state.basis is not None:
                basis = max(ZERO, state.basis)
                policy["effective_entry_cost"] = (basis / state.quantity).quantize(UNIT)
                policy["effective_cost_basis"] = basis.quantize(UNIT)
            policy["inventory_recovery"] = {
                "gap": state.gap, "trades": state.recovered_by_trade,
                "accumulation": state.recovered_by_accumulation,
            }


@dataclass
class Stack:
    quantity: Decimal = ZERO
    basis: Decimal | None = ZERO

    def add(self, quantity, cost):
        self.quantity += quantity
        self.basis = None if self.basis is None or cost is None else self.basis + cost

    def remove(self, quantity):
        if quantity > self.quantity:
            raise InvalidLedger("Insufficient inventory in custody")
        moved = None if self.basis is None else self.basis * quantity / self.quantity
        self.quantity -= quantity
        if not self.quantity:
            self.basis = ZERO
        elif moved is not None:
            self.basis -= moved
        return moved


def project_spot_book(movements, *, accrued: Decimal, retention_pct: Decimal | None):
    """Caller supplies one account in ascending execution and posting order."""
    with localcontext() as context:
        context.prec = 86
        if accrued < 0:
            raise InvalidLedger("Negative protected balance")
        stacks = defaultdict(Stack)
        committed = defaultdict(Decimal)
        for row in movements:
            asset, delta = row["asset"], row["quantity_delta"]
            stack = stacks[asset, row["custody"]]
            if row["leg"] == "quote" and asset != "USDT":
                raise InvalidLedger("Unsupported quote currency")
            if delta < 0:
                moved = stack.remove(-delta)
                if row["destination_custody"]:
                    stacks[asset, row["destination_custody"]].add(-delta, moved)
            else:
                cost = row["entry_cost_usdt"]
                if row["leg"] == "asset":
                    cost = -row["quote_delta"] - row["quote_fee_delta"]
                elif cost is None and asset in STABLE_ASSETS:
                    cost = delta
                stack.add(delta, cost)
            if row["open_sell"] and asset == "USDT" and row["leg"] in ("quote", "fee"):
                committed[row["swing_id"]] += delta

        holdings = []
        total = ZERO
        for (asset, custody), stack in sorted(stacks.items()):
            if not stack.quantity:
                continue
            if asset in STABLE_ASSETS:
                total += stack.quantity
            holdings.append({
                "asset": asset, "custody": custody, "quantity": stack.quantity,
                "cost_basis": stack.basis.quantize(UNIT) if stack.basis is not None else None,
                "average_cost": (stack.basis / stack.quantity).quantize(UNIT) if stack.basis else None,
            })
        reserved = min(total, sum((max(ZERO, amount) for amount in committed.values()), ZERO))
        available = total - reserved
        retained = min(available, accrued)
        return holdings, {
            "total": total, "committed": reserved, "available": available,
            "retention_pct": retention_pct, "accrued": accrued, "retained": retained,
            "spendable": available - retained,
        }
