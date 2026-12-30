import unittest
from unittest.mock import Mock, patch

from bot.spot_regime import SpotDailyCache
from bot.spot_strategy import ProgressiveSpotSwingExecutor
from core.spot_execution_rules import absorb_sell_dust
from core.spot_indicators import DAY, daily_readings
from core.spot_regime import sell_multiplier, size_sell_signal


class SpotDefaultTests(unittest.TestCase):
    def test_nine_rules_and_no_cap(self):
        self.assertEqual(sell_multiplier({}, {}), 1)
        self.assertEqual(sell_multiplier({"rv20":4, "adx14":15, "er20":.5, "return20":-1},
                                         {"distance":-10}), 1)
        for adx in (25,30):
            self.assertEqual(sell_multiplier({"rv20":5,"adx14":adx,"er20":.51,"return20":-1}, {}), 8)
        self.assertEqual(sell_multiplier({"rv20":3, "adx14":14, "return20":1, "er20":.5},
                                         {"distance":15}), 1/16)
        for ema,eff,adx,factor in [(-1,1,0,2),(1,-1,0,.5),(1,0,-1,1)]:
            self.assertEqual(sell_multiplier({"efficiency":eff,"adx":adx},{"ema":ema}),factor)
        for side in ("buy","hold"):
            signal = {"opportunity":side}
            self.assertIs(size_sell_signal(signal, 8), signal)

    def test_effective_day_and_gap(self):
        rows = [[i*DAY, 10+i, 11+i, 9+i, 10+i, 0, (i+1)*DAY-1] for i in range(60)]
        readings = daily_readings(rows, btc=True)
        self.assertEqual(readings[60]["ema"], 1)
        self.assertEqual(readings[60]["efficiency"], 1)
        self.assertEqual(readings[60]["adx"], 1)
        self.assertEqual(sell_multiplier(daily_readings(rows[:-2]+rows[-1:])[60], {}), 1)
        cache = SpotDailyCache(Mock(), Mock())
        cache.cache = {("ETHUSDT",60): {"rv20":5}}
        self.assertEqual(cache.multiplier("ETHUSDT", 60*DAY-2), 1)
        self.assertEqual(cache.multiplier("ETHUSDT", 60*DAY-1), 2)
        self.assertEqual(cache.multiplier("ETHUSDT", 61*DAY-1), 1)

    @patch("bot.spot_strategy.load_spot_swing", return_value=None)
    def test_live_dust_after_preflight(self, _load):
        info = {"filters":[dict(filterType="LOT_SIZE", minQty="1", stepSize="1", maxQty="100"),
                           dict(filterType="MIN_NOTIONAL", minNotional="5")]}
        executor = Mock()
        executor.preflight_strategy_candidate.return_value = info
        strategy = ProgressiveSpotSwingExecutor(executor, logger=Mock())
        for remaining, expected in [(95,95),(100,100)]:
            decision = dict(action_type="open", side="sell", requested_quantity=95,
                            reason=dict(sellable_before=100, campaign_remaining_quantity=remaining))
            self.assertFalse(strategy._defer_untradeable_candidate(
                asset="ETH", quote="USDT", signal=dict(current_price=1, trading_objective="accumulate_cash"),
                campaign={}, decision=decision))
            self.assertEqual(decision["requested_quantity"], expected)
        self.assertEqual(absorb_sell_dust(info, 4, 8, 8, market_price=1,
                         trading_objective="accumulate_cash", close_profit_pct=10,
                         estimated_fee_rate=.001), (4,0))
