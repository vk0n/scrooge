import unittest

from core.spot_buyback import advance, DAY, market_reading, buyback_plan
from core.spot_execution_rules import cleanup_buy_limit


class BuybackTests(unittest.TestCase):
    def test_limit_includes_fees_and_never_rounds_above_committed(self):
        info = {"filters": [
            dict(filterType="LOT_SIZE", stepSize="0.001", minQty="0.001"),
            dict(filterType="MIN_NOTIONAL", minNotional="5"),
            dict(filterType="PRICE_FILTER", tickSize="0.01"),
        ]}
        qty, price = cleanup_buy_limit(info, 10, 100, .001, 9.99)
        self.assertLessEqual(float(qty * price) * 1.001, 100)
        with self.assertRaises(ValueError):
            cleanup_buy_limit(info, 10, 100, .001, 10)

    def test_age_alone_never_arms_and_armed_peak_survives_daily_rv_change(self):
        market = market_reading(dict(adx=0, efficiency=0, rv20=4), dict(ema=0), 90)
        state = advance(None, 0, 100, 10, market, 90 * DAY, 150)
        self.assertEqual((state["phase"], state["goal"]), ("Adaptive", -4))
        state = advance(state, 0, 100, 10, market, 90 * DAY + 60000, 103)
        self.assertEqual(state["phase"], "Armed")
        state = advance(state, 0, 100, 10, market, 90 * DAY + 120000, 120)
        market.update(day=110, rv=5)
        state = advance(state, 0, 100, 10, market, 110 * DAY, 118)
        self.assertEqual((state["phase"], state["peak"], state["trigger"]), ("Armed", 120, 114))

    def test_static_reuses_snapshot_but_checks_current_ticker(self):
        state = advance(None,0,100,5,{},DAY,102)
        plan = buyback_plan(state,dict(trading_objective="accumulate_cash"),
                            dict(weighted_opening_price=100,remaining_quantity=1),94,100,.001,.02)
        self.assertTrue(plan["eligible"])
        self.assertEqual(plan["quantity"],1.02)
        self.assertEqual(state["observed"],102)

    def test_anniversaries_and_market_replacement(self):
        opened = 4500123
        market = market_reading(dict(adx=1,efficiency=1),dict(ema=1),14)
        self.assertEqual(market["limit"],5)
        first = opened+14*DAY
        state = advance(None,opened,100,5,market,first-1,110)
        self.assertEqual((state["phase"],state["goal"]),("Static",5))
        state = advance(state,opened,100,10,market,first,110)
        self.assertEqual((state["phase"],state["goal"]),("Adaptive",1))
        opposite = market_reading(dict(adx=-1,efficiency=-1),dict(ema=-1),15)
        self.assertIsNone(opposite["limit"])
        state = advance(state,opened,100,10,opposite,15*DAY,110)
        self.assertEqual(state["goal"],5)
        for week,expected in [(7,8),(8,10),(15,24),(16,27)]:
            state = advance(state,opened,100,5,market,first+week*7*DAY,160)
            self.assertEqual(state["deduction"],expected)

    def test_rv_not_clipped_or_replaced_by_goal(self):
        now = 100*DAY
        market = market_reading(dict(adx=1,efficiency=1,rv20=13),dict(ema=1),100)
        state = advance(None,0,100,5,market,now,104)
        self.assertEqual(state["phase"],"Armed")
        state = advance(state,0,100,5,market,now+60000,94)
        self.assertAlmostEqual(state["trigger"],90.48)
        self.assertFalse(buyback_plan(state,dict(trading_objective="accumulate_cash"),
                         dict(weighted_opening_price=100,remaining_quantity=1),94,100,.001,0)["eligible"])
        market["rv"] = None
        self.assertIsNone(advance(state,0,100,5,market,now+120000,85)["trigger"])
