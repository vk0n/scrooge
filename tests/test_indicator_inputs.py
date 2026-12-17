from __future__ import annotations

import unittest

from core.indicator_inputs import indicator_selection_plan, normalize_indicator_inputs


class IndicatorInputsTests(unittest.TestCase):
    def test_canonical_input_overrides_strategy_default_for_the_whole_group(self) -> None:
        inputs = normalize_indicator_inputs({"bb": "closed"}, strategy_mode="realtime")
        self.assertEqual(inputs, {"ema": "intrabar", "rsi": "intrabar", "bb": "closed", "atr": "intrabar"})

        plan = indicator_selection_plan(inputs)
        self.assertEqual((plan.bbl_mode, plan.bbm_mode, plan.bbu_mode), ("closed", "closed", "closed"))

    def test_legacy_input_keys_and_modes_are_rejected(self) -> None:
        for inputs in ({"bbl": "closed"}, {"bb": "discrete"}, {"ema": "realtime"}):
            with self.subTest(inputs=inputs), self.assertRaisesRegex(ValueError, "indicator_inputs"):
                normalize_indicator_inputs(inputs)
