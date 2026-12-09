import unittest

from core.treasury_effective_cost import replay_treasury_target_costs


PAIR = ("NEAR", "USDT")


def trade(at: int, side: str, quantity: float, price: float, **extra):
    return {
        "transaction_id": f"trade-{at}", "executed_at_ms": at, "tx_type": side,
        "asset_symbol": PAIR[0], "quote_symbol": PAIR[1], "quantity": quantity, "price": price,
        **extra,
    }


def bargain(at: int, cash: float, asset: float = 0.0, objective: str = "accumulate_cash", price: float = 2.0):
    swing = {
        "swing_id": f"swing-{at}", "closed_at_ms": at, "asset_symbol": PAIR[0], "quote_symbol": PAIR[1],
        "trading_objective": objective,
    }
    economics = {
        "status": "closed", "realized_cash_gain_quote": cash, "realized_net_asset_change": asset,
        "weighted_closing_price": price,
    }
    return swing, economics


class TreasuryEffectiveCostTests(unittest.TestCase):
    def cost(self, transactions, outcomes=(), accumulations=(), **history):
        swings = [swing for swing, _ in outcomes]
        economics = {swing["swing_id"]: result for swing, result in outcomes}
        return replay_treasury_target_costs(
            transactions, swings, economics, list(accumulations),
            {"manual": [], "swings": [], "policies": [], **history},
        ).get(PAIR)

    def test_cash_profit_reduces_target_cost_once_and_sell_preserves_it(self):
        deposit = trade(1, "deposit", 500, 1.997)
        profit = bargain(2, cash=50)
        sale = trade(3, "sell", 300, 3)
        buy = trade(4, "buy", 50, 3, executed_quote_quantity=150, commissions={"USDT": 0.25})

        self.assertAlmostEqual(self.cost([deposit], [profit]), 1.897)
        self.assertAlmostEqual(self.cost([deposit, sale], [profit]), 1.897)
        self.assertAlmostEqual(self.cost([deposit, sale, buy], [profit]), (200 * 1.897 + 150.25) / 250)

    def test_asset_profit_and_losses_use_settlement_economics(self):
        deposit = trade(1, "deposit", 100, 2)
        asset_profit = bargain(2, cash=0, asset=10, objective="accumulate_asset")
        asset_loss = bargain(3, cash=5, asset=-4, objective="accumulate_asset", price=3)
        cash_loss = bargain(4, cash=-8)
        self.assertAlmostEqual(self.cost([deposit], [asset_profit]), 200 / 110)
        self.assertAlmostEqual(self.cost([deposit], [asset_profit, asset_loss]), 207 / 110)
        self.assertAlmostEqual(self.cost([deposit], [asset_profit, asset_loss, cash_loss]), 215 / 110)

    def test_target_policy_and_manual_ratchet_determine_buy_weight_not_stack(self):
        deposit = trade(1, "deposit", 100, 2)
        strategy_sell = trade(3, "sell", 40, 3, source="binance_strategy", swing_id="open")
        buy = trade(4, "buy", 10, 3)
        policy = {"asset_symbol": PAIR[0], "quote_symbol": PAIR[1], "target_quantity": 80, "updated_at_ms": 2}
        ratchet = {"transaction_id": "trade-4", "previous_target_quantity": 80, "next_target_quantity": 90}
        self.assertAlmostEqual(
            self.cost([deposit, strategy_sell, buy], policies=[policy], manual=[ratchet]),
            (80 * 2 + 10 * 3) / 90,
        )

    def test_standalone_accumulation_adds_both_cost_and_target_quantity(self):
        deposit = trade(1, "deposit", 100, 2)
        accumulation = {
            "asset_symbol": PAIR[0], "quote_symbol": PAIR[1], "applied_at_ms": 2,
            "previous_target_quantity": 100, "next_target_quantity": 110, "deployed_quote_quantity": 15,
        }
        self.assertAlmostEqual(self.cost([deposit], accumulations=[accumulation]), 215 / 110)

    def test_closed_bargain_after_a_manual_sale_is_weighted_on_remaining_target(self):
        deposit = trade(1, "deposit", 100, 2)
        sale = trade(2, "sell", 50, 3)
        self.assertAlmostEqual(self.cost([deposit, sale], [bargain(3, cash=10)]), 1.8)
