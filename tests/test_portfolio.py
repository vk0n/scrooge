import io
import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
import urllib.parse
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))

from services import portfolio_service
from core.runtime_db import (
    apply_spot_swing_cash_retention,
    append_portfolio_transaction,
    append_spot_swing_execution,
    create_spot_swing,
    load_spot_swing,
    list_portfolio_transactions,
    mark_exchange_account_snapshot_error,
    save_exchange_account_snapshot,
    save_spot_signal_snapshot,
    upsert_portfolio_daily_snapshot,
)
from core.spot_progression import ProgressiveSwingConfig, initialize_sell_campaign_capacity
from core.spot_signal import SpotSignalConfig


class PortfolioPriceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(portfolio_service._PRICE_CACHE, clear=True))
        self.enterContext(patch.object(portfolio_service, "PRICE_ENDPOINTS", [portfolio_service.SPOT_TICKER]))
        self.enterContext(patch.object(portfolio_service, "PRICE_CACHE_SECONDS", 30))
        self.state = self.enterContext(patch.object(portfolio_service, "load_runtime_state_snapshot", return_value={}))
        self.request = self.enterContext(patch.object(portfolio_service.urllib.request, "urlopen"))

    def test_batch_skips_stables_state_and_cached_prices(self):
        self.state.return_value = {"symbol": "BTCUSDT", "last_price": 50000, "last_price_updated_at": "now"}
        portfolio_service._PRICE_CACHE["ETHUSDT"] = (time.monotonic(), 2000, "cached")
        pairs = [(a, "USDT") for a in ("BTC", "USDT", "ETH", "XRP", "ATOM", "XRP")]
        self.request.return_value = io.BytesIO(b'[{"symbol":"ATOMUSDT","price":"7"},{"symbol":"XRPUSDT","price":"2"}]')
        prices = portfolio_service._fetch_market_prices(pairs)
        self.state.assert_called_once()
        self.assertEqual([result[0] for result in prices.values()], [50000, 1, 2000, 2, 7])
        self.assertEqual(prices[pairs[2]][2], "cached")
        query = urllib.parse.urlsplit(self.request.call_args.args[0]).query
        self.assertEqual(json.loads(urllib.parse.parse_qs(query)["symbols"][0]), ["XRPUSDT", "ATOMUSDT"])
        portfolio_service._fetch_market_prices(pairs)
        self.request.assert_called_once()

    def test_partial_batch_retries_only_unresolved_symbols(self):
        self.request.side_effect = [
            io.BytesIO(b'[{"symbol":"XRPUSDT","price":"2"},{"symbol":"BTCUSDT","price":"0"},'
                       b'{"symbol":"FOREIGN","price":"400"}]'),
            io.BytesIO(b'{"symbol":"BTCUSDT","price":"50000"}'),
        ]
        prices = portfolio_service._fetch_market_prices([("XRP","USDT"),("BTC","USDT")])
        self.assertEqual(prices["BTC","USDT"][0], 50000)
        self.assertNotIn("FOREIGN", portfolio_service._PRICE_CACHE)
        self.assertTrue(self.request.call_args.args[0].endswith("?symbol=BTCUSDT"))

    def test_failed_batch_preserves_missing_quotes_and_custom_endpoint_order(self):
        pairs = [("XRP","USDT"),("ATOM","USDT")]
        self.request.side_effect = OSError("offline")
        prices = portfolio_service._fetch_market_prices(pairs)
        self.assertEqual(self.request.call_count, 3)
        for price, warning, at in prices.values():
            self.assertIsNone(price)
            self.assertIn("offline", warning)
            self.assertIsNone(at)
        self.request.reset_mock()
        with patch.object(portfolio_service,"PRICE_ENDPOINTS",["https://example.invalid/ticker"]):
            portfolio_service._fetch_market_prices(pairs)
        self.assertEqual(self.request.call_count, 2)
        self.assertTrue(all("?symbol=" in call.args[0] for call in self.request.call_args_list))

    def test_timeline_boundaries_match_direct_count(self):
        swings = [{"opened_at_ms": start, "closed_at_ms": end}
                  for start,end in [(1,7),(1,None),(8,8),(12,10),(13,None)]]
        times = [13,0,1,7,8,9,12,11]
        points = [{"snapshot_date":"unknown","captured_at_ms":ts} for ts in times]
        results = portfolio_service._attach_bargain_timeline_counts(points, swings, now_ms=12)
        for row, ts in zip(results, times):
            cutoff = min(ts or 12, 12)
            visible = [s for s in swings if s["opened_at_ms"] <= cutoff]
            closed = sum(s["closed_at_ms"] is not None and s["closed_at_ms"] <= cutoff for s in visible)
            self.assertEqual(row["total_bargain_count"], len(visible))
            self.assertEqual(row["closed_bargain_count"], closed)
            self.assertEqual(row["open_bargain_count"], len(visible)-closed)


class PortfolioPhaseOneTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = patch.dict(
            os.environ,
            {
                "SCROOGE_DB_PATH": str(Path(self.tmp.name) / "runtime.sqlite3"),
                "SCROOGE_SPOT_EXECUTION_ENABLED": "1",
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.enterContext(patch.object(portfolio_service, "PRICE_ENDPOINTS", []))
        self.prices = patch.object(
            portfolio_service,
            "_fetch_market_price",
            side_effect=lambda asset, quote: (
                {"BTC": 100.0, "ETH": 20.0, "USDT": 1.0}.get(asset),
                None,
                "2026-09-22 13:45:00",
            ),
        )
        self.prices.start()
        self.addCleanup(self.prices.stop)

    def add(self, asset: str, quantity: float, price: float, custody_location: str = "unassigned") -> dict:
        result, _ = portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "buy",
                "asset_symbol": asset,
                "quantity": quantity,
                "price": price,
                "quote_symbol": "USDT",
                "custody_location": custody_location,
            }
        )
        return result["transaction"]

    def test_holdings_are_sorted_by_allocation(self):
        self.add("ETH", 1, 10)
        self.add("BTC", 1, 90)
        save_spot_signal_snapshot(
            {
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "opportunity": "sell",
                "level": 1,
                "base_tranche_pct": 10,
                "rolling_change_pct": 6.25,
                "current_price": 100,
                "reference_price": 94.117647,
                "current_at_ms": 1_790_000_000_000,
                "reference_at_ms": 1_789_913_600_000,
                "window_ms": 86_400_000,
                "strategy_eligible": True,
                "eligibility_reason": "eligible",
                "trading_objective": "accumulate_cash",
                "levels_pct": [5, 8, 12, 18],
                "base_tranches_pct": [10, 20, 30, 40],
                "reason_code": "rolling_24h_level_reached",
            }
        )
        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        self.assertEqual([holding["asset_symbol"] for holding in snapshot["holdings"]], ["BTC", "ETH"])
        self.assertEqual([round(holding["allocation_pct"], 2) for holding in snapshot["holdings"]], [83.33, 16.67])
        self.assertEqual(snapshot["holdings"][0]["rolling_24h_change_pct"], 6.25)
        self.assertIsNone(snapshot["holdings"][1]["rolling_24h_change_pct"])
        self.assertEqual(snapshot["summary"]["total_value_day_change"], 100)
        self.assertEqual(snapshot["summary"]["total_value_day_change_pct"], 500)
        self.assertEqual(snapshot["summary"]["prices_updated_at"], "2026-09-22 13:45:00")
        self.assertTrue(all(holding["market_price_updated_at"] for holding in snapshot["holdings"]))

    def test_historical_repair_fill_keeps_cash_leg_and_surplus_outside_the_stack(self):
        self.add("BTC", 9.75, 90, "binance")
        self.add("USDT", 30, 1, "binance")
        portfolio_service.update_portfolio_asset_policy(
            "BTC", {"target_quantity": 10, "minimum_holding_pct": 50, "trading_objective": "accumulate_cash"},
        )
        before, _ = portfolio_service.load_portfolio_snapshot()
        fields = {
            "asset_symbol": "BTC", "quote_symbol": "USDT", "custody_location": "binance",
            "source": "binance_manual", "capital_effect": "none", "inventory_repair_id": "historic-btc",
        }
        append_portfolio_transaction({
            **fields, "transaction_id": "historic-sell", "tx_type": "sell",
            "quantity": 0.5, "price": 100, "executed_quote_quantity": 50,
        })
        append_portfolio_transaction({
            **fields, "transaction_id": "historic-buy", "tx_type": "buy",
            "quantity": 0.8, "price": 95, "executed_quote_quantity": 76,
            "inventory_repair_managed_quantity": 0.75, "inventory_repair_unmanaged_quantity": 0.05,
        })
        save_exchange_account_snapshot({
            "captured_at_ms": int(time.time() * 1000), "can_trade": True,
            "balances": [
                {"asset_symbol": "BTC", "free": 10.05, "locked": 0},
                {"asset_symbol": "USDT", "free": 4, "locked": 0},
            ],
        })

        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        asset = next(holding for holding in snapshot["holdings"] if holding["asset_symbol"] == "BTC")
        self.assertEqual(asset["quantity"], 10)
        self.assertEqual(asset["target_quantity"], 10)
        self.assertEqual(asset["manual_realized_gain"], 0)
        self.assertAlmostEqual(asset["binance_repair_surplus_quantity"], 0.05)
        self.assertAlmostEqual(asset["binance_unexplained_custody_variance"], 0)
        self.assertEqual(snapshot["summary"]["invested_capital"], before["summary"]["invested_capital"])
        self.assertEqual(snapshot["summary"]["dry_powder"], 4)
        receipt = next(row for row in list_portfolio_transactions(asset_symbol="BTC")
                       if row["transaction_id"] == "historic-buy")
        self.assertEqual(receipt["quantity"], 0.8)

    def test_historical_reclassification_does_not_change_invested_capital_or_target(self):
        self.add("ETH", 2.00562, 15, "binance")
        portfolio_service.update_portfolio_asset_policy(
            "ETH", {"target_quantity": 2, "minimum_holding_pct": 50, "trading_objective": "accumulate_cash"},
        )
        before, _ = portfolio_service.load_portfolio_snapshot()
        append_portfolio_transaction({
            "tx_type": "withdraw", "asset_symbol": "ETH", "quote_symbol": "USDT",
            "quantity": 0.00562, "custody_location": "binance", "source": "inventory_reconciliation",
            "capital_effect": "none", "inventory_repair_reclassification": True,
        })
        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        asset = snapshot["holdings"][0]
        self.assertAlmostEqual(asset["quantity"], 2)
        self.assertEqual(asset["target_quantity"], 2)
        self.assertEqual(asset["inventory_repair_unmanaged_quantity"], 0.00562)
        self.assertEqual(snapshot["summary"]["invested_capital"], before["summary"]["invested_capital"])

    def test_portfolio_day_boundary_uses_utc_midnight(self):
        now_ms = int(datetime(2026, 9, 30, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)

        snapshot_date, day_start_ms = portfolio_service._portfolio_day_boundary(now_ms)

        self.assertEqual(snapshot_date, "2026-09-30")
        self.assertEqual(
            day_start_ms,
            int(datetime(2026, 9, 30, 0, 0, tzinfo=timezone.utc).timestamp() * 1000),
        )

    def test_summary_counts_only_open_spot_swings(self):
        create_spot_swing(
            {
                "swing_id": "open-btc-swing",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "buy",
                "trading_objective": "accumulate_cash",
                "source": "strategy",
                "opened_at_ms": 1_700_000_000_000,
            }
        )
        append_spot_swing_execution(
            {
                "execution_id": "open-btc-buy",
                "swing_id": "open-btc-swing",
                "symbol": "BTCUSDT",
                "side": "buy",
                "quantity": 1,
                "price": 90,
                "source": "strategy",
            }
        )
        create_spot_swing(
            {
                "swing_id": "rejected-btc-swing",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_cash",
                "source": "strategy",
                "opened_at_ms": 1_700_000_050_000,
            }
        )
        create_spot_swing(
            {
                "swing_id": "closed-eth-swing",
                "asset_symbol": "ETH",
                "quote_symbol": "USDT",
                "origin_side": "buy",
                "trading_objective": "accumulate_cash",
                "source": "strategy",
                "opened_at_ms": 1_700_000_100_000,
            }
        )
        for execution_id, side, price in (
            ("closed-eth-buy", "buy", 10),
            ("closed-eth-sell", "sell", 12),
        ):
            append_spot_swing_execution(
                {
                    "execution_id": execution_id,
                    "swing_id": "closed-eth-swing",
                    "symbol": "ETHUSDT",
                    "side": side,
                    "quantity": 1,
                    "price": price,
                    "source": "strategy",
                }
            )

        snapshot, _ = portfolio_service.load_portfolio_snapshot()

        self.assertEqual(snapshot["summary"]["open_swing_count"], 1)
        self.assertEqual(snapshot["summary"]["closed_swing_count"], 1)
        self.assertEqual(snapshot["summary"]["total_swing_count"], 2)
        self.assertEqual(snapshot["summary"]["open_swing_asset_count"], 1)
        self.assertEqual(snapshot["summary"]["realized_accumulated_cash"], 2)
        self.assertEqual(snapshot["summary"]["realized_bargain_cash_gain"], 2)

        ledger = portfolio_service.load_portfolio_bargain_ledger()
        self.assertEqual(ledger["open_count"], 1)
        self.assertEqual(ledger["closed_count"], 1)
        self.assertEqual(ledger["total_count"], 2)
        self.assertEqual(ledger["entry_count"], 2)
        self.assertEqual(portfolio_service.load_portfolio_bargain_ledger(search="#closed-eth")["entry_count"], 1)
        self.assertEqual(portfolio_service.load_portfolio_bargain_ledger(search="ETH",entry_filter="open")["entry_count"], 0)
        self.assertEqual(
            {entry["swing"]["asset_symbol"] for entry in ledger["entries"]},
            {"BTC", "ETH"},
        )
        open_ledger = portfolio_service.load_portfolio_bargain_ledger(entry_filter="open")
        closed_ledger = portfolio_service.load_portfolio_bargain_ledger(entry_filter="closed")
        close_profit_pct = (
            portfolio_service.load_treasury_strategy_config().progression.close_profit_pct
        )
        self.assertEqual([entry["swing"]["swing_id"] for entry in open_ledger["entries"]], ["open-btc-swing"])
        self.assertEqual([entry["swing"]["swing_id"] for entry in closed_ledger["entries"]], ["closed-eth-swing"])
        self.assertEqual(open_ledger["entries"][0]["swing"]["current_market_price"], 100)
        self.assertEqual(
            open_ledger["entries"][0]["swing"]["take_profit_price"],
            90 * (1 + close_profit_pct / 100),
        )
        self.assertEqual(
            open_ledger["entries"][0]["swing"]["take_profit_pct"],
            close_profit_pct,
        )
        self.assertIsNone(closed_ledger["entries"][0]["swing"]["take_profit_price"])
        self.assertEqual(
            [entry["swing"]["swing_id"] for entry in ledger["entries"]],
            ["closed-eth-swing", "open-btc-swing"],
        )
        pnl_ascending = portfolio_service.load_portfolio_bargain_ledger(
            sort_by="pnl",
            sort_direction="asc",
        )
        self.assertEqual(pnl_ascending["sort"], "pnl")
        self.assertEqual(pnl_ascending["direction"], "asc")
        self.assertEqual(
            [entry["swing"]["swing_id"] for entry in pnl_ascending["entries"]],
            ["closed-eth-swing", "open-btc-swing"],
        )

    def test_portfolio_cash_gain_counts_only_settled_usdt_regardless_of_holdings(self):
        for swing_id, quote, buyback_price in (
            ("usdt-loss", "USDT", 103),
            ("usdc-profit", "USDC", 90),
            ("usdt-open", "USDT", None),
        ):
            create_spot_swing({
                "swing_id": swing_id, "asset_symbol": "BTC", "quote_symbol": quote,
                "origin_side": "sell", "trading_objective": "accumulate_asset",
            })
            append_spot_swing_execution({
                "execution_id": f"{swing_id}-sell", "swing_id": swing_id,
                "symbol": f"BTC{quote}", "side": "sell", "quantity": 1, "price": 100,
            })
            if buyback_price is not None:
                append_spot_swing_execution({
                    "execution_id": f"{swing_id}-buy", "swing_id": swing_id,
                    "symbol": f"BTC{quote}", "side": "buy", "quantity": 1, "price": buyback_price,
                    "fee_asset": quote, "fee_amount": 0.5,
                })

        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        summary = snapshot["summary"]

        self.assertEqual(snapshot["holdings"], [])
        self.assertEqual(summary["closed_swing_count"], 2)
        self.assertEqual(summary["open_swing_count"], 1)
        self.assertAlmostEqual(summary["realized_bargain_cash_gain"], -3.5)
        self.assertAlmostEqual(summary["realized_accumulated_cash"], -3.5)
        self.assertAlmostEqual(summary["bargains_total_gain"], -3.5)
        self.assertAlmostEqual(summary["asset_market_and_open_gain"], 0)

    def test_bargain_count_day_changes_tracks_open_closed_and_total(self):
        now_ms = int(datetime(2026, 9, 30, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
        _, day_start_ms = portfolio_service._portfolio_day_boundary(now_ms)
        swings = [
            {"swing_id": "new-open", "opened_at_ms": now_ms - 1_000, "closed_at_ms": None},
            {
                "swing_id": "old-recent-close-one",
                "opened_at_ms": day_start_ms - 1_000,
                "closed_at_ms": now_ms - 2_000,
            },
            {
                "swing_id": "old-recent-close-two",
                "opened_at_ms": day_start_ms - 2_000,
                "closed_at_ms": now_ms - 3_000,
            },
            {
                "swing_id": "old-close",
                "opened_at_ms": day_start_ms - 3_000,
                "closed_at_ms": day_start_ms - 1_000,
            },
        ]
        economics_by_swing = {
            "new-open": {"status": "open"},
            "old-recent-close-one": {"status": "closed"},
            "old-recent-close-two": {"status": "closed"},
            "old-close": {"status": "closed"},
        }

        changes = portfolio_service._bargain_count_day_changes(
            swings,
            economics_by_swing,
            now_ms=now_ms,
        )

        self.assertEqual(changes["open_swing_count_day_change"], -1)
        self.assertEqual(changes["closed_swing_count_day_change"], 2)
        self.assertEqual(changes["total_swing_count_day_change"], 1)

    def test_manual_bargain_close_preview_preserves_swing_linkage(self):
        self.add("BTC", 1, 90, "binance")
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {
                "target_quantity": 0.75,
                "minimum_holding_pct": 100,
                "trading_objective": "accumulate_cash",
            },
        )
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 100, "locked": 0},
                ],
            }
        )
        create_spot_swing(
            {
                "swing_id": "manual-close-btc",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "buy",
                "trading_objective": "accumulate_cash",
                "source": "strategy",
            }
        )
        append_spot_swing_execution(
            {
                "execution_id": "manual-close-btc-open",
                "swing_id": "manual-close-btc",
                "symbol": "BTCUSDT",
                "side": "buy",
                "quantity": 0.25,
                "price": 90,
                "source": "strategy",
            }
        )

        preview = portfolio_service.create_bargain_close_preview("manual-close-btc")

        self.assertEqual(preview["side"], "sell")
        self.assertEqual(preview["requested_quantity"], 0.25)
        self.assertEqual(preview["source"], "manual")
        self.assertEqual(preview["swing_id"], "manual-close-btc")
        self.assertEqual(preview["reason"]["action_type"], "close")
        self.assertEqual(preview["reason"]["close_reason"], "manual")

    def test_manual_bargain_close_preview_rejects_unfilled_bargain(self):
        create_spot_swing(
            {
                "swing_id": "unfilled-btc",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "buy",
                "trading_objective": "accumulate_cash",
                "source": "strategy",
            }
        )

        with self.assertRaisesRegex(ValueError, "no executed opening quantity"):
            portfolio_service.create_bargain_close_preview("unfilled-btc")

    def test_snapshot_backfills_quote_spend_for_existing_manual_bargain_close(self):
        self.add("USDT", 341.31, 1, "binance")
        append_portfolio_transaction(
            {
                "transaction_id": "manual-near-close",
                "account_key": "manual_spot",
                "executed_at": "2026-09-25 10:36:42",
                "tx_type": "buy",
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "quantity": 70,
                "price": 4.5074285714,
                "source": "binance_manual",
                "status": "settled",
                "custody_location": "binance",
                "swing_id": "manual-near-bargain",
                "executed_quote_quantity": 315.52,
            }
        )

        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        repeated_snapshot, _ = portfolio_service.load_portfolio_snapshot()

        self.assertAlmostEqual(snapshot["summary"]["dry_powder"], 25.79, places=8)
        self.assertAlmostEqual(repeated_snapshot["summary"]["dry_powder"], 25.79, places=8)
        quote_legs = [
            item for item in list_portfolio_transactions()
            if item.get("base_transaction_id") == "manual-near-close"
            and item.get("spot_quote_leg")
        ]
        self.assertEqual(len(quote_legs), 1)
        self.assertEqual(quote_legs[0]["tx_type"], "sell")
        self.assertEqual(quote_legs[0]["quantity"], 315.52)

    def test_snapshot_backfills_quote_spend_for_existing_standalone_manual_buy(self):
        self.add("USDT", 100, 1, "binance")
        append_portfolio_transaction(
            {
                "transaction_id": "manual-wct-buy",
                "account_key": "manual_spot",
                "executed_at": "2026-10-07 19:03:39",
                "tx_type": "buy",
                "asset_symbol": "WCT",
                "quote_symbol": "USDT",
                "quantity": 926.1,
                "price": 0.04050689,
                "source": "binance_manual",
                "status": "settled",
                "custody_location": "binance",
                "executed_quote_quantity": 37.513403829,
                "commissions": {"BNB": 0.00001},
            }
        )

        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        repeated_snapshot, _ = portfolio_service.load_portfolio_snapshot()

        quote_legs = [
            item for item in list_portfolio_transactions()
            if item.get("base_transaction_id") == "manual-wct-buy"
            and item.get("spot_quote_leg")
        ]
        self.assertEqual(len(quote_legs), 1)
        self.assertAlmostEqual(quote_legs[0]["quantity"], 37.513403829)
        self.assertAlmostEqual(snapshot["summary"]["dry_powder"], 62.486596171)
        self.assertAlmostEqual(snapshot["summary"]["invested_capital"], 100)
        self.assertEqual(repeated_snapshot["summary"], snapshot["summary"])

    def test_strategy_fill_preserves_owner_capital_and_tracks_committed_reserve(self):
        self.add("BTC", 1, 90, "binance")
        create_spot_swing(
            {
                "swing_id": "open-btc-sell",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_cash",
                "source": "strategy",
            }
        )
        append_spot_swing_execution(
            {
                "execution_id": "open-btc-sell-fill",
                "swing_id": "open-btc-sell",
                "symbol": "BTCUSDT",
                "side": "sell",
                "quantity": 0.25,
                "price": 100,
                "quote_quantity": 25,
                "source": "strategy",
            }
        )
        append_portfolio_transaction(
            {
                "transaction_id": "spot-order:open-btc-sell",
                "account_key": "manual_spot",
                "executed_at": "2026-09-24 17:00:00",
                "tx_type": "sell",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "quantity": 0.25,
                "price": 100,
                "source": "binance_strategy",
                "status": "settled",
                "custody_location": "binance",
                "swing_id": "open-btc-sell",
                "executed_quote_quantity": 25,
                "commissions": {},
            }
        )

        snapshot, _ = portfolio_service.load_portfolio_snapshot()

        self.assertEqual(snapshot["summary"]["invested_capital"], 90)
        self.assertEqual(snapshot["summary"]["total_value"], 100)
        self.assertEqual(snapshot["summary"]["unrealized_pnl"], 10)
        self.assertEqual(snapshot["summary"]["dry_powder"], 25)
        self.assertEqual(snapshot["summary"]["vault_reserve_committed"], 25)
        self.assertEqual(snapshot["summary"]["vault_reserve_commitments_by_asset"], [
            {"asset_symbol": "BTC", "reserved_quote": 25},
        ])
        self.assertEqual(snapshot["summary"]["vault_reserve_commitment_shortfall"], 0)
        self.assertEqual(snapshot["summary"]["vault_reserve_available"], 0)
        self.assertEqual(snapshot["summary"]["assets_at_market"], 75)
        self.assertEqual(snapshot["summary"]["asset_total_gain"], 10)
        self.assertEqual(snapshot["summary"]["holdings_pnl"], 10)
        self.assertEqual(snapshot["summary"]["realized_bargain_cash_gain"], 0)
        self.assertEqual(snapshot["summary"]["hodl_gain"], 10)
        self.assertEqual(snapshot["summary"]["strategy_vs_hodl"], 0)
        self.assertEqual(snapshot["timeline"][-1]["strategy_vs_hodl"], 0)
        btc = next(item for item in snapshot["holdings"] if item["asset_symbol"] == "BTC")
        self.assertEqual(btc["initial_capital"], 90)
        self.assertEqual(btc["effective_entry_cost"], 90)
        self.assertEqual(btc["market_gain"], 10)
        self.assertEqual(btc["accumulated_cash_gain"], 0)
        self.assertEqual(btc["open_bargain_count"], 1)
        self.assertEqual(btc["open_bargain_pnl"], 0)
        self.assertEqual(btc["total_gain"], 10)
        ledger = portfolio_service.load_portfolio_asset_ledger("BTC")
        self.assertEqual([entry["entry_type"] for entry in ledger["entries"]], ["swing", "transaction"])

        append_spot_swing_execution(
            {
                "execution_id": "close-btc-buy-fill",
                "swing_id": "open-btc-sell",
                "symbol": "BTCUSDT",
                "side": "buy",
                "quantity": 0.25,
                "price": 90,
                "quote_quantity": 22.5,
                "source": "strategy",
            }
        )
        append_portfolio_transaction(
            {
                "transaction_id": "spot-order:close-btc-buy",
                "account_key": "manual_spot",
                "executed_at": "2026-09-24 17:30:00",
                "tx_type": "buy",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "quantity": 0.25,
                "price": 90,
                "source": "binance_strategy",
                "status": "settled",
                "custody_location": "binance",
                "swing_id": "open-btc-sell",
                "executed_quote_quantity": 22.5,
                "commissions": {},
            }
        )

        closed, _ = portfolio_service.load_portfolio_snapshot()
        replayed, _ = portfolio_service.load_portfolio_snapshot()

        self.assertEqual(closed["summary"]["invested_capital"], 90)
        self.assertEqual(closed["summary"]["total_value"], 102.5)
        self.assertEqual(closed["summary"]["unrealized_pnl"], 12.5)
        self.assertEqual(closed["summary"]["dry_powder"], 2.5)
        self.assertEqual(closed["summary"]["vault_reserve_committed"], 0)
        self.assertEqual(closed["summary"]["vault_reserve_commitments_by_asset"], [])
        self.assertEqual(closed["summary"]["vault_reserve_available"], 2.5)
        self.assertEqual(closed["summary"]["assets_at_market"], 100)
        self.assertEqual(closed["summary"]["asset_total_gain"], 12.5)
        self.assertEqual(closed["summary"]["asset_market_and_open_gain"], 10)
        self.assertEqual(closed["summary"]["bargains_total_gain"], 2.5)
        self.assertEqual(closed["summary"]["holdings_pnl"], 10)
        self.assertEqual(closed["summary"]["hodl_component_gain"], 10)
        self.assertEqual(closed["summary"]["open_bargain_pnl"], 0)
        self.assertEqual(closed["summary"]["reserve_deployment_pnl"], 0)
        self.assertEqual(closed["summary"]["closed_bargain_asset_mark"], 0)
        self.assertEqual(closed["summary"]["realized_bargain_cash_gain"], 2.5)
        self.assertEqual(closed["summary"]["other_treasury_gain"], 0)
        self.assertEqual(closed["summary"]["hodl_gain"], 10)
        self.assertEqual(closed["summary"]["strategy_vs_hodl"], 2.5)
        self.assertEqual(closed["timeline"][-1]["strategy_vs_hodl"], 2.5)
        self.assertEqual(replayed["timeline"][-1]["strategy_vs_hodl"], 2.5)
        closed_btc = next(item for item in closed["holdings"] if item["asset_symbol"] == "BTC")
        self.assertEqual(closed_btc["initial_capital"], 90)
        self.assertEqual(closed_btc["settled_quantity"], 1)
        self.assertEqual(closed_btc["accumulated_cash_gain"], 2.5)
        self.assertEqual(closed_btc["effective_entry_cost"], 87.5)
        self.assertEqual(closed_btc["market_gain"], 10)
        self.assertEqual(closed_btc["floating_gain"], 12.5)
        self.assertEqual(closed_btc["open_bargain_count"], 0)
        self.assertEqual(closed_btc["open_bargain_pnl"], 0)
        self.assertEqual(closed_btc["total_gain"], 12.5)
        cash_ledger = portfolio_service.load_portfolio_asset_ledger("USDT")
        self.assertEqual(cash_ledger["entry_count"], 1)
        self.assertEqual(cash_ledger["entries"][0]["entry_type"], "cash")
        self.assertEqual(cash_ledger["entries"][0]["cash_event"]["amount_quote"], 2.5)
        self.assertEqual(replayed["summary"], closed["summary"])
        self.assertEqual(
            len([item for item in list_portfolio_transactions() if item.get("spot_quote_leg")]),
            2,
        )

        append_portfolio_transaction({
            "transaction_id": "spot-order:manual-btc-loss",
            "account_key": "manual_spot",
            "tx_type": "sell",
            "asset_symbol": "BTC",
            "quote_symbol": "USDT",
            "quantity": 0.5,
            "price": 80,
            "source": "binance_manual",
            "status": "settled",
            "custody_location": "binance",
        })
        after_manual_sell, _ = portfolio_service.load_portfolio_snapshot()

        self.assertAlmostEqual(after_manual_sell["summary"]["realized_manual_gain"], -5.0)
        self.assertAlmostEqual(after_manual_sell["summary"]["holdings_pnl"], 5.0)
        self.assertAlmostEqual(after_manual_sell["summary"]["bargains_total_gain"], 2.5)
        self.assertAlmostEqual(after_manual_sell["summary"]["strategy_vs_hodl"], 2.5)
        self.assertAlmostEqual(after_manual_sell["timeline"][-1]["strategy_vs_hodl"], 2.5)
        remaining_btc = next(item for item in after_manual_sell["holdings"] if item["asset_symbol"] == "BTC")
        self.assertAlmostEqual(remaining_btc["effective_entry_cost"], 87.5)

        append_portfolio_transaction({
            "transaction_id": "spot-order:manual-btc-reduce-stack",
            "account_key": "manual_spot",
            "tx_type": "sell",
            "asset_symbol": "BTC",
            "quote_symbol": "USDT",
            "quantity": 0.475,
            "price": 100,
            "source": "binance_manual",
            "status": "settled",
            "custody_location": "binance",
        })
        after_reducing_stack, _ = portfolio_service.load_portfolio_snapshot()
        btc = next(item for item in after_reducing_stack["holdings"] if item["asset_symbol"] == "BTC")
        self.assertAlmostEqual(btc["quantity"], 0.025)
        self.assertAlmostEqual(btc["initial_capital"], 2.25)
        self.assertAlmostEqual(btc["accumulated_cash_gain"], 2.5)
        self.assertAlmostEqual(btc["effective_entry_cost"], 87.5)
        self.assertAlmostEqual(btc["market_gain"], 0.25)
        self.assertAlmostEqual(btc["manual_realized_gain"], -0.25)
        self.assertAlmostEqual(btc["total_gain"], 2.5)
        self.assertAlmostEqual(after_reducing_stack["summary"]["total_gain"], 2.5)

    def test_open_bargain_pnl_is_added_once_to_asset_total_gain(self):
        self.add("BTC", 1, 90, "binance")
        create_spot_swing(
            {
                "swing_id": "open-btc-above-market",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_cash",
                "source": "strategy",
            }
        )
        append_spot_swing_execution(
            {
                "execution_id": "open-btc-above-market-sell",
                "swing_id": "open-btc-above-market",
                "symbol": "BTCUSDT",
                "side": "sell",
                "quantity": 0.25,
                "price": 120,
                "quote_quantity": 30,
                "source": "strategy",
            }
        )
        append_portfolio_transaction(
            {
                "transaction_id": "spot-order:open-btc-above-market",
                "account_key": "manual_spot",
                "executed_at": "2026-09-24 17:00:00",
                "tx_type": "sell",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "quantity": 0.25,
                "price": 120,
                "source": "binance_strategy",
                "status": "settled",
                "custody_location": "binance",
                "swing_id": "open-btc-above-market",
                "executed_quote_quantity": 30,
                "commissions": {},
            }
        )

        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        btc = next(item for item in snapshot["holdings"] if item["asset_symbol"] == "BTC")

        self.assertEqual(btc["market_gain"], 10)
        self.assertEqual(btc["accumulated_cash_gain"], 0)
        self.assertEqual(btc["open_bargain_count"], 1)
        self.assertEqual(btc["open_bargain_pnl"], 5)
        self.assertEqual(btc["total_gain"], 15)
        self.assertEqual(snapshot["summary"]["total_gain"], 15)
        self.assertEqual(snapshot["summary"]["bargains_total_gain"], 5)
        self.assertEqual(snapshot["summary"]["hodl_component_gain"], 10)

    def test_asset_total_gain_uses_all_confirmed_near_cash_flows_once(self):
        common = {
            "asset_symbol": "NEAR", "quote_symbol": "USDT", "custody_location": "binance",
            "account_key": "manual_spot",
        }
        trades = [
            ("initial", "deposit", 500, 1.997, "manual", None),
            ("bargain-sell", "sell", 100, 3.0, "binance_strategy", "closed-near"),
            ("bargain-buy", "buy", 100, 2.5, "binance_strategy", "closed-near"),
            ("manual-sell", "sell", 300, 2.5, "binance_manual", None),
            ("open-sell", "sell", 100, 2.8, "binance_strategy", "open-near"),
        ]
        with patch.object(portfolio_service, "_fetch_market_price", side_effect=lambda asset, _: (
            2.5 if asset == "NEAR" else 1.0, None, None,
        )):
            for index, (tx_id, kind, quantity, price, source, swing_id) in enumerate(trades):
                append_portfolio_transaction({
                    **common, "transaction_id": tx_id, "executed_at": f"2026-09-24 18:00:0{index}",
                    "tx_type": kind, "quantity": quantity, "price": price, "source": source, "swing_id": swing_id,
                })
                if index >= 3:
                    snapshot, _ = portfolio_service.load_portfolio_snapshot()
                    near = next(item for item in snapshot["holdings"] if item["asset_symbol"] == "NEAR")
                    self.assertAlmostEqual(near["total_gain"], 301.5 if index == 3 else 331.5)
                    self.assertAlmostEqual(snapshot["summary"]["total_gain"], near["total_gain"])

    def test_asset_cash_flow_survives_empty_custody_and_keeps_base_fees_in_stack(self):
        common = {"asset_symbol": "BTC", "quote_symbol": "USDT", "status": "settled"}
        holdings, _ = portfolio_service._derive_holdings([
            {**common, "tx_type": "deposit", "quantity": 1, "price": 90, "custody_location": "binance"},
            {
                **common, "tx_type": "sell", "quantity": 1, "price": 110, "executed_quote_quantity": 110,
                "commissions": {"USDT": 1}, "custody_location": "binance",
            },
            {
                **common, "tx_type": "buy", "quantity": 0.99, "price": 100, "executed_quote_quantity": 100,
                "fee_amount": 0.01, "fee_asset": "BTC", "custody_location": "cold_storage",
            },
            {
                **common, "tx_type": "buy", "quantity": 1, "price": 1, "status": "voided",
                "custody_location": "cold_storage",
            },
        ])
        self.assertAlmostEqual(holdings[0]["total_gain"], 18)

    def test_standalone_manual_sell_reports_realized_gain_separately_from_bargains(self):
        self.add("BTC", 1, 90, "binance")
        append_portfolio_transaction(
            {
                "transaction_id": "spot-order:manual-btc-sell",
                "account_key": "manual_spot",
                "tx_type": "sell",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "quantity": 0.5,
                "price": 100,
                "source": "binance_manual",
                "status": "settled",
                "custody_location": "binance",
                "executed_quote_quantity": 50,
                "fee_amount": 0.05,
                "fee_asset": "USDT",
                "commissions": {"USDT": 0.05},
            }
        )

        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        btc = next(item for item in snapshot["holdings"] if item["asset_symbol"] == "BTC")
        summary = snapshot["summary"]

        self.assertAlmostEqual(btc["quantity"], 0.5)
        self.assertAlmostEqual(btc["initial_quantity"], 0.5)
        self.assertAlmostEqual(btc["initial_capital"], 45)
        self.assertAlmostEqual(btc["performance_capital"], 90)
        self.assertAlmostEqual(btc["market_gain"], 5)
        self.assertAlmostEqual(btc["manual_realized_gain"], 4.95)
        self.assertAlmostEqual(btc["accumulated_cash_gain"], 0)
        self.assertAlmostEqual(btc["total_gain"], 9.95)
        self.assertAlmostEqual(btc["total_gain_pct"], 9.95 / 90 * 100)
        self.assertAlmostEqual(summary["total_value"], 99.95)
        self.assertAlmostEqual(summary["total_gain"], 9.95)
        self.assertAlmostEqual(summary["asset_total_gain"], 9.95)
        self.assertAlmostEqual(summary["asset_market_and_open_gain"], 5)
        self.assertAlmostEqual(summary["bargains_total_gain"], 0)
        self.assertAlmostEqual(summary["hodl_component_gain"], 5)
        self.assertAlmostEqual(summary["realized_bargain_cash_gain"], 0)
        self.assertAlmostEqual(summary["realized_manual_gain"], 4.95)
        self.assertAlmostEqual(summary["other_treasury_gain"], 0)
        self.assertAlmostEqual(summary["strategy_vs_hodl"], 0)
        self.assertAlmostEqual(snapshot["timeline"][-1]["strategy_vs_hodl"], 0)

    def test_average_cost_stays_on_sell_and_updates_on_bargain_buyback(self):
        trade = {
            "account_key": "manual_spot",
            "asset_symbol": "BTC",
            "quote_symbol": "USDT",
            "custody_location": "binance",
            "status": "settled",
        }
        transactions = [
            {**trade, "tx_type": "buy", "quantity": 1, "price": 90, "source": "manual"},
            {**trade, "tx_type": "sell", "quantity": 0.5, "price": 110, "source": "binance_manual"},
            {
                **trade, "tx_type": "sell", "quantity": 0.25, "price": 100,
                "source": "binance_strategy", "swing_id": "btc-bargain",
            },
            {
                **trade, "tx_type": "buy", "quantity": 0.25, "price": 80,
                "source": "binance_strategy", "swing_id": "btc-bargain",
                "fee_asset": "USDT", "fee_amount": 0.02,
            },
        ]
        expected = [(1, 90), (0.5, 90), (0.25, 90), (0.5, 85.04)]
        for count, (quantity, average_cost) in enumerate(expected, start=1):
            with self.subTest(transaction_count=count):
                holdings, _ = portfolio_service._derive_holdings(transactions[:count])
                self.assertAlmostEqual(holdings[0]["quantity"], quantity)
                self.assertAlmostEqual(holdings[0]["average_cost"], average_cost)

    def test_accumulated_asset_and_cash_reduce_effective_entry_cost(self):
        self.add("ETH", 1, 10, "binance")
        create_spot_swing(
            {
                "swing_id": "closed-eth-asset",
                "asset_symbol": "ETH",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_asset",
                "source": "strategy",
            }
        )
        for execution_id, side, quantity, price in (
            ("eth-asset-sell", "sell", 0.5, 20),
            ("eth-asset-buy", "buy", 0.55, 18),
        ):
            append_spot_swing_execution(
                {
                    "execution_id": execution_id,
                    "swing_id": "closed-eth-asset",
                    "symbol": "ETHUSDT",
                    "side": side,
                    "quantity": quantity,
                    "price": price,
                    "quote_quantity": quantity * price,
                    "source": "strategy",
                }
            )
            append_portfolio_transaction(
                {
                    "transaction_id": f"spot-order:{execution_id}",
                    "account_key": "manual_spot",
                    "executed_at": "2026-09-24 18:00:00",
                    "tx_type": side,
                    "asset_symbol": "ETH",
                    "quote_symbol": "USDT",
                    "quantity": quantity,
                    "price": price,
                    "source": "binance_strategy",
                    "status": "settled",
                    "custody_location": "binance",
                    "swing_id": "closed-eth-asset",
                    "executed_quote_quantity": quantity * price,
                    "commissions": {},
                }
            )

        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        eth = next(item for item in snapshot["holdings"] if item["asset_symbol"] == "ETH")

        self.assertAlmostEqual(eth["initial_quantity"], 1)
        self.assertAlmostEqual(eth["initial_capital"], 10)
        self.assertAlmostEqual(eth["accumulated_asset_quantity"], 0.05)
        self.assertAlmostEqual(eth["closed_bargain_asset_mark"], 1)
        self.assertAlmostEqual(eth["accumulated_cash_gain"], 0.1)
        self.assertAlmostEqual(eth["manual_entry_cost"], 10)
        self.assertAlmostEqual(eth["target_holdings_gain"], 10)
        self.assertAlmostEqual(eth["bargains_total_gain"], 1.1)
        self.assertAlmostEqual(eth["settled_quantity"], 1.05)
        self.assertAlmostEqual(eth["effective_entry_cost"], 9.9 / 1.05)
        self.assertAlmostEqual(eth["market_gain"], 11)
        self.assertAlmostEqual(eth["floating_gain"], 11.1)
        self.assertAlmostEqual(eth["total_gain"], 11.1)
        self.assertAlmostEqual(snapshot["summary"]["total_gain"], 11.1)
        self.assertAlmostEqual(snapshot["summary"]["asset_total_gain"], 11.1)
        self.assertAlmostEqual(snapshot["summary"]["bargains_total_gain"], 1.1)
        self.assertAlmostEqual(snapshot["summary"]["holdings_pnl"], 10)
        self.assertAlmostEqual(snapshot["summary"]["hodl_component_gain"], 10)
        self.assertAlmostEqual(snapshot["summary"]["realized_bargain_cash_gain"], 0.1)
        self.assertAlmostEqual(snapshot["summary"]["realized_accumulated_cash"], 0.1)
        self.assertAlmostEqual(snapshot["summary"]["hodl_gain"], 10)
        self.assertAlmostEqual(snapshot["summary"]["strategy_vs_hodl"], 1.1)

    def test_manual_target_still_has_market_gain_when_stack_is_out_in_a_bargain(self):
        self.add("BTC", 1, 90, "binance")
        swing_id = "full-stack-btc"
        create_spot_swing({
            "swing_id": swing_id, "asset_symbol": "BTC", "quote_symbol": "USDT",
            "origin_side": "sell", "trading_objective": "accumulate_cash", "source": "strategy",
        })
        append_spot_swing_execution({
            "execution_id": "full-stack-sell", "swing_id": swing_id, "symbol": "BTCUSDT",
            "side": "sell", "quantity": 1, "price": 105, "quote_quantity": 105, "source": "strategy",
        })
        append_portfolio_transaction({
            "transaction_id": "spot-order:full-stack-sell", "account_key": "manual_spot",
            "tx_type": "sell", "asset_symbol": "BTC", "quote_symbol": "USDT",
            "quantity": 1, "price": 105, "source": "binance_strategy", "swing_id": swing_id,
            "custody_location": "binance",
        })

        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        self.assertEqual([holding["asset_symbol"] for holding in snapshot["holdings"]], ["USDT"])
        self.assertEqual(snapshot["summary"]["open_swing_count"], 1)
        self.assertEqual(snapshot["summary"]["holdings_pnl"], 10)

    def test_effective_cost_replays_policy_target_before_later_manual_buy(self):
        self.add("BTC", 1, 90, "binance")
        result, _ = portfolio_service.update_portfolio_asset_policy(
            "BTC", {"target_quantity": 0.75, "minimum_holding_pct": 50},
        )
        after_policy = datetime.fromtimestamp((result["policy"]["updated_at_ms"] + 1_000) / 1_000, tz=timezone.utc)
        append_portfolio_transaction({
            "transaction_id": "manual-btc-after-policy", "account_key": "manual_spot",
            "executed_at": after_policy.isoformat(), "tx_type": "buy", "asset_symbol": "BTC",
            "quote_symbol": "USDT", "quantity": 0.25, "price": 110,
            "source": "binance_manual", "custody_location": "binance",
        })

        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        btc = next(item for item in snapshot["holdings"] if item["asset_symbol"] == "BTC")
        self.assertAlmostEqual(btc["effective_entry_cost"], 95)
        self.assertAlmostEqual(btc["manual_entry_cost"], 94)

    def test_closed_bargain_asset_mark_uses_signed_net_asset_change(self):
        holdings = [
            {
                "asset_symbol": "ETH",
                "quote_symbol": "USDT",
                "is_dry_powder": False,
                "market_price": 20.0,
            }
        ]
        swings = [
            {
                "swing_id": "asset-gain",
                "asset_symbol": "ETH",
                "quote_symbol": "USDT",
                "trading_objective": "accumulate_asset",
            },
            {
                "swing_id": "asset-shortfall",
                "asset_symbol": "ETH",
                "quote_symbol": "USDT",
                "trading_objective": "accumulate_cash",
            },
        ]
        economics = {
            "asset-gain": {
                "status": "closed",
                "realized_cash_gain_quote": 0.0,
                "realized_net_asset_change": 0.05,
            },
            "asset-shortfall": {
                "status": "closed",
                "realized_cash_gain_quote": 0.0,
                "realized_net_asset_change": -0.08,
            },
        }

        portfolio_service._attach_asset_performance(
            holdings,
            owner_positions={
                ("ETH", "USDT"): {
                    "quantity": 1.0,
                    "basis": 10.0,
                    "manual_realized_gain": 0.0,
                    "manual_realized_cost_basis": 0.0,
                }
            },
            swings=swings,
            economics_by_swing=economics,
        )

        self.assertAlmostEqual(holdings[0]["accumulated_asset_quantity"], -0.03)
        self.assertAlmostEqual(holdings[0]["closed_bargain_asset_mark"], -0.6)
        summary = portfolio_service._summary_from_holdings(
            holdings,
            invested_capital=10.0,
            realized_bargain_cash_gain=0.0,
            open_swings=[],
            economics_by_swing={},
        )
        self.assertAlmostEqual(summary["closed_bargain_asset_mark"], -0.6)

    def test_committed_cash_breakdown_aggregates_net_reserves_and_keeps_shortfall_separate(self):
        fills = [
            ("btc-partial", "BTC", "sell", "open", 100, 40, {"USDT": 2, "BNB": 1}),
            ("btc-second", "BTC", "sell", "open", 12, 0, {}),
            ("eth-open", "ETH", "sell", "open", 30, 0, {}),
            ("eth-no-cash", "ETH", "sell", "open", 8, 9, {}),
            ("eth-closed", "ETH", "sell", "closed", 45, 0, {}),
            ("buy-origin", "XRP", "buy", "open", 50, 0, {}),
        ]
        swings = [
            {"swing_id": ref, "asset_symbol": asset, "quote_symbol": "USDT", "origin_side": side, "status": status}
            for ref, asset, side, status, *_ in fills
        ]
        economics = {
            ref: {"opening_quote_quantity": sold, "closing_quote_quantity": bought, "fees_by_asset": fees}
            for ref, _, _, _, sold, bought, fees in fills
        }
        cash = {"asset_symbol": "USDT", "quote_symbol": "USDT", "is_dry_powder": True, "market_value": 75}
        summary = portfolio_service._summary_from_holdings(
            [cash],
            invested_capital=75,
            realized_bargain_cash_gain=0,
            open_swings=swings,
            economics_by_swing=economics,
        )

        self.assertEqual(summary["vault_reserve_commitments_by_asset"], [
            {"asset_symbol": "BTC", "reserved_quote": 70},
            {"asset_symbol": "ETH", "reserved_quote": 30},
        ])
        self.assertEqual(summary["vault_reserve_committed"], 75)
        self.assertEqual(summary["vault_reserve_available"], 0)
        self.assertEqual(summary["vault_reserve_commitment_shortfall"], 25)

    def test_reserve_deployment_counts_only_its_pnl_in_asset_gain(self):
        holdings = [
            {
                "asset_symbol": "ETH",
                "quote_symbol": "USDT",
                "is_dry_powder": False,
                "market_price": 20.0,
            }
        ]

        portfolio_service._attach_asset_performance(
            holdings,
            owner_positions={
                ("ETH", "USDT"): {
                    "quantity": 1.0,
                    "basis": 10.0,
                    "manual_realized_gain": 0.0,
                    "manual_realized_cost_basis": 0.0,
                }
            },
            swings=[],
            economics_by_swing={},
            accumulations=[
                {
                    "asset_symbol": "ETH",
                    "quote_symbol": "USDT",
                    "applied_gain_quantity": 0.5,
                    "deployed_quote_quantity": 5.0,
                }
            ],
        )

        eth = holdings[0]
        self.assertAlmostEqual(eth["settled_quantity"], 1.5)
        self.assertAlmostEqual(eth["reserve_deployment_pnl"], 5.0)
        self.assertAlmostEqual(eth["market_gain"], 15.0)
        self.assertAlmostEqual(eth["target_holdings_gain"], 10.0)
        self.assertAlmostEqual(eth["bargains_total_gain"], 5.0)
        eth["market_value"] = eth["settled_quantity"] * eth["market_price"]
        summary = portfolio_service._summary_from_holdings(
            holdings,
            invested_capital=15.0,
            realized_bargain_cash_gain=0.0,
            open_swings=[],
            economics_by_swing={},
        )
        self.assertAlmostEqual(summary["bargains_total_gain"], 5.0)
        self.assertAlmostEqual(summary["hodl_component_gain"], 10.0)
        self.assertAlmostEqual(
            summary["hodl_component_gain"]
            + summary["bargains_total_gain"]
            + summary["realized_manual_gain"],
            summary["total_gain"],
        )

    def test_void_and_restore_recalculate_holdings_without_deleting_ledger_entry(self):
        btc = self.add("BTC", 1, 90)
        self.add("ETH", 1, 10)

        result, _ = portfolio_service.set_portfolio_transaction_status(btc["transaction_id"], "voided")
        self.assertEqual(result["transaction"]["status"], "voided")
        self.assertEqual([holding["asset_symbol"] for holding in result["portfolio"]["holdings"]], ["ETH"])
        self.assertEqual(result["portfolio"]["transaction_count"], 2)

        restored, _ = portfolio_service.set_portfolio_transaction_status(btc["transaction_id"], "settled")
        self.assertEqual(restored["transaction"]["status"], "settled")
        self.assertEqual([holding["asset_symbol"] for holding in restored["portfolio"]["holdings"]], ["BTC", "ETH"])

    def test_unknown_transaction_cannot_be_voided(self):
        with self.assertRaisesRegex(LookupError, "not found"):
            portfolio_service.set_portfolio_transaction_status("missing", "voided")

    def test_reduce_cannot_exceed_current_stack(self):
        self.add("BTC", 1, 90)
        with self.assertRaisesRegex(ValueError, "below zero"):
            portfolio_service.create_portfolio_transaction(
                {
                    "tx_type": "sell",
                    "asset_symbol": "BTC",
                    "quantity": 1.1,
                    "price": 100,
                    "quote_symbol": "USDT",
                }
            )
        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        self.assertEqual(snapshot["transaction_count"], 1)
        self.assertEqual(snapshot["holdings"][0]["quantity"], 1)

    def test_void_cannot_make_stack_negative(self):
        buy = self.add("BTC", 1, 90)
        portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "withdraw",
                "asset_symbol": "BTC",
                "quantity": 1,
                "quote_symbol": "USDT",
            }
        )
        with self.assertRaisesRegex(ValueError, "below zero"):
            portfolio_service.set_portfolio_transaction_status(buy["transaction_id"], "voided")
        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        self.assertEqual(snapshot["transactions"][-1]["status"], "settled")

    def test_ledger_returns_five_latest_transactions_with_pagination(self):
        transaction_ids = [self.add("BTC", 1, 90)["transaction_id"] for _ in range(7)]

        first_page, _ = portfolio_service.load_portfolio_snapshot()
        second_page, _ = portfolio_service.load_portfolio_snapshot(transaction_offset=5)

        self.assertEqual(first_page["transaction_count"], 7)
        self.assertEqual(first_page["transaction_limit"], 5)
        self.assertEqual(first_page["transaction_offset"], 0)
        self.assertEqual(
            [transaction["transaction_id"] for transaction in first_page["transactions"]],
            list(reversed(transaction_ids))[:5],
        )
        self.assertEqual(second_page["transaction_offset"], 5)
        self.assertEqual(
            [transaction["transaction_id"] for transaction in second_page["transactions"]],
            list(reversed(transaction_ids))[5:],
        )

    def test_asset_ledger_combines_transactions_and_independent_swings(self):
        portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "buy",
                "asset_symbol": "BTC",
                "quantity": 1,
                "price": 90,
                "quote_symbol": "USDT",
                "executed_at": "1970-01-01 00:00:01",
            }
        )
        create_spot_swing(
            {
                "swing_id": "closed-swing",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "buy",
                "trading_objective": "accumulate_cash",
                "source": "strategy",
                "opened_at_ms": 2_000,
            }
        )
        append_spot_swing_execution(
            {
                "execution_id": "closed-buy",
                "swing_id": "closed-swing",
                "symbol": "BTCUSDT",
                "side": "buy",
                "quantity": 1,
                "price": 80,
                "source": "strategy",
                "executed_at_ms": 2_100,
            }
        )
        append_spot_swing_execution(
            {
                "execution_id": "closed-sell",
                "swing_id": "closed-swing",
                "symbol": "BTCUSDT",
                "side": "sell",
                "quantity": 1,
                "price": 100,
                "source": "strategy",
                "executed_at_ms": 2_200,
            }
        )
        create_spot_swing(
            {
                "swing_id": "open-swing",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_asset",
                "strategy_reason": {
                    "action_type": "open",
                    "signal_level": 1,
                    "rolling_change_pct": 2.03,
                    "level_allocation_pct": 10,
                },
                "source": "strategy",
                "opened_at_ms": 3_000,
            }
        )
        append_spot_swing_execution(
            {
                "execution_id": "open-sell",
                "swing_id": "open-swing",
                "symbol": "BTCUSDT",
                "side": "sell",
                "quantity": 0.25,
                "price": 110,
                "fee_amount": 0.01,
                "fee_asset": "BNB",
                "source": "strategy",
                "executed_at_ms": 3_100,
            }
        )

        with patch.object(portfolio_service.time, "time", return_value=10.0):
            ledger = portfolio_service.load_portfolio_asset_ledger("BTC")
            bargain_ledger = portfolio_service.load_portfolio_bargain_ledger()

        self.assertEqual(ledger["entry_count"], 3)
        self.assertEqual(
            [entry["entry_type"] for entry in ledger["entries"]],
            ["swing", "swing", "transaction"],
        )
        open_swing = ledger["entries"][0]["swing"]
        self.assertEqual(open_swing["swing_id"], "open-swing")
        self.assertEqual(open_swing["economics"]["status"], "open")
        self.assertEqual(open_swing["economics"]["remaining_quantity"], 0.25)
        self.assertEqual(open_swing["economics"]["unrealized_pnl_quote"], 2.5)
        self.assertAlmostEqual(open_swing["economics"]["unrealized_pnl_pct"], 9.0909090909)
        self.assertEqual(open_swing["current_market_price"], 100)
        close_profit_pct = (
            portfolio_service.load_treasury_strategy_config().progression.close_profit_pct
        )
        self.assertEqual(
            open_swing["take_profit_price"],
            110 * (1 - close_profit_pct / 100),
        )
        self.assertEqual(open_swing["economics"]["unpriced_fees_by_asset"], {"BNB": 0.01})
        self.assertEqual(
            open_swing["opening_message"],
            "I sold 0.25 BTC at $110 on Binance Spot. L1 rise +2.03%; I put the 10% campaign stake to work.",
        )
        closed_swing = ledger["entries"][1]["swing"]
        self.assertEqual(closed_swing["economics"]["realized_pnl_quote"], 20)
        self.assertEqual(len(closed_swing["executions"]), 2)
        self.assertEqual(ledger["sort"], "date")
        self.assertEqual(ledger["direction"], "desc")
        asset_swings = {
            entry["swing"]["swing_id"]: entry
            for entry in ledger["entries"]
            if entry["entry_type"] == "swing"
        }
        bargain_swings = {
            entry["swing"]["swing_id"]: entry
            for entry in bargain_ledger["entries"]
        }
        self.assertEqual(bargain_swings, asset_swings)

        open_ledger = portfolio_service.load_portfolio_asset_ledger("BTC", entry_filter="open")
        closed_ledger = portfolio_service.load_portfolio_asset_ledger("BTC", entry_filter="closed")
        self.assertEqual([entry["swing"]["swing_id"] for entry in open_ledger["entries"]], ["open-swing"])
        self.assertEqual([entry["swing"]["swing_id"] for entry in closed_ledger["entries"]], ["closed-swing"])

        pnl_ascending = portfolio_service.load_portfolio_asset_ledger(
            "BTC",
            sort_by="pnl",
            sort_direction="asc",
        )
        self.assertEqual(pnl_ascending["sort"], "pnl")
        self.assertEqual(pnl_ascending["direction"], "asc")
        self.assertEqual(
            [entry["entry_type"] for entry in pnl_ascending["entries"]],
            ["transaction", "swing", "swing"],
        )
        self.assertEqual(pnl_ascending["entries"][1]["swing"]["swing_id"], "open-swing")
        self.assertEqual(pnl_ascending["entries"][2]["swing"]["swing_id"], "closed-swing")

        with self.assertRaisesRegex(ValueError, "sort must be date or pnl"):
            portfolio_service.load_portfolio_asset_ledger("BTC", sort_by="profit")
        with self.assertRaisesRegex(ValueError, "direction must be asc or desc"):
            portfolio_service.load_portfolio_asset_ledger("BTC", sort_direction="sideways")

    def test_asset_ledger_is_filtered_and_paginated(self):
        btc_ids = [self.add("BTC", 1, 90)["transaction_id"] for _ in range(7)]
        self.add("ETH", 1, 10)

        first_page = portfolio_service.load_portfolio_asset_transactions("btc")
        second_page = portfolio_service.load_portfolio_asset_transactions("BTC", transaction_offset=5)

        self.assertEqual(first_page["asset_symbol"], "BTC")
        self.assertEqual(first_page["transaction_count"], 7)
        self.assertEqual(first_page["transaction_limit"], 5)
        self.assertEqual(
            [transaction["transaction_id"] for transaction in first_page["transactions"]],
            list(reversed(btc_ids))[:5],
        )
        self.assertEqual(
            [transaction["transaction_id"] for transaction in second_page["transactions"]],
            list(reversed(btc_ids))[5:],
        )

    def test_timeline_keeps_one_latest_valuation_per_day(self):
        self.add("BTC", 1, 90)
        self.add("ETH", 1, 10)

        snapshot, _ = portfolio_service.load_portfolio_snapshot()

        self.assertEqual(len(snapshot["timeline"]), 1)
        point = snapshot["timeline"][0]
        self.assertEqual(point["total_value"], 120.0)
        self.assertEqual(point["invested_capital"], 100.0)
        self.assertEqual(point["unrealized_pnl"], 20.0)
        self.assertEqual(
            [holding["asset_symbol"] for holding in point["holdings"]],
            ["BTC", "ETH"],
        )
        self.assertEqual(point["open_bargain_count"], 0)
        self.assertEqual(point["closed_bargain_count"], 0)
        self.assertEqual(point["total_bargain_count"], 0)
        self.assertEqual(snapshot["bargain_flow"]["recent"]["buckets"], [])

    def test_timeline_only_shows_hodl_history_that_excludes_manual_pnl(self):
        for day, fields in (
            (1, {}),
            (2, {"strategy_vs_hodl": 10.0}),
            (3, {"strategy_vs_hodl": 4.0, "strategy_vs_hodl_excludes_manual": True}),
        ):
            earlier = datetime(2025, 1, day, tzinfo=timezone.utc)
            upsert_portfolio_daily_snapshot({
                "snapshot_date": earlier.date().isoformat(),
                "captured_at_ms": int(earlier.timestamp() * 1000),
                "total_value": 120.0,
                "invested_capital": 100.0,
                "unrealized_pnl": 20.0,
                **fields,
            })
        self.add("BTC", 1, 90)

        snapshot, _ = portfolio_service.load_portfolio_snapshot()

        timeline = snapshot["timeline"]
        self.assertEqual(timeline[1]["total_value"], 120.0)
        self.assertEqual(timeline[1]["total_gain"], 20.0)
        self.assertEqual([point["strategy_vs_hodl"] for point in timeline], [None, None, 4.0, 0.0])

    def test_timeline_replays_legacy_marks_without_manual_pnl_or_future_trades(self):
        def at(day, hour=12):
            return datetime(2025, 1, day, hour, tzinfo=timezone.utc)

        orders = [
            ("initial-btc", "buy", "manual", 1.0, 90.0, at(1, 8), at(1, 8)),
            ("manual-sale", "sell", "binance_manual", 0.5, 100.0, at(2, 8), at(2, 8)),
            ("strategy-sale", "sell", "binance_strategy", 0.25, 120.0, at(2, 9), at(2, 9)),
            ("backdated-sale", "sell", "binance_strategy", 0.1, 110.0, at(2, 7), at(3, 8)),
        ]
        for reference, side, source, quantity, price, executed_at, _ in orders:
            append_portfolio_transaction({
                "transaction_id": reference,
                "executed_at": executed_at.isoformat(),
                "tx_type": side,
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "quantity": quantity,
                "price": price,
                "source": source,
                "custody_location": "binance",
            })
        portfolio_service.load_portfolio_snapshot()  # Materialize quote legs for the fixture.
        with closing(sqlite3.connect(Path(self.tmp.name) / "runtime.sqlite3")) as connection, connection:
            for reference, *_, recorded_at in orders:
                recorded_ms = int(recorded_at.timestamp() * 1000)
                connection.execute(
                    "UPDATE portfolio_transactions SET created_at_ms = ?, updated_at_ms = ? "
                    "WHERE transaction_id IN (?, ?)",
                    (recorded_ms, recorded_ms, reference, f"{reference}:quote"),
                )

        for day, btc_mark, cash_mark in [(1, 100, 0), (2, 25, 80), (3, 15, 91), (4, 15, 92)]:
            holdings = [{"asset_symbol": "BTC", "market_value": btc_mark}]
            if cash_mark:
                holdings.append({"asset_symbol": "USDT", "market_value": cash_mark})
            upsert_portfolio_daily_snapshot({
                "snapshot_date": at(day).date().isoformat(),
                "captured_at_ms": int(at(day).timestamp() * 1000),
                "total_value": btc_mark + cash_mark,
                "invested_capital": 90.0,
                "unrealized_pnl": btc_mark + cash_mark - 90.0,
                "strategy_vs_hodl": 999.0,  # Legacy value with no manual exclusion.
                "holdings": holdings,
            })

        snapshot, _ = portfolio_service.load_portfolio_snapshot()

        timeline = snapshot["timeline"]
        self.assertEqual(len(timeline), 5)
        for point, expected in zip(timeline[:3], [0.0, 5.0, 6.0]):
            self.assertAlmostEqual(point["strategy_vs_hodl"], expected)
        self.assertIsNone(timeline[3]["strategy_vs_hodl"])  # Cash mark does not match the ledger.
        self.assertAlmostEqual(timeline[-1]["strategy_vs_hodl"], 6.0)

    def test_bargain_timeline_reconstructs_daily_lifecycle_counts(self):
        def at(day: int, hour: int = 12) -> int:
            return int(datetime(2026, 1, day, hour, tzinfo=timezone.utc).timestamp() * 1000)

        timeline = [
            {"snapshot_date": "2026-01-01", "captured_at_ms": at(1)},
            {"snapshot_date": "2026-01-02", "captured_at_ms": at(2)},
            {"snapshot_date": "2026-01-03", "captured_at_ms": at(3)},
        ]
        swings = [
            {"swing_id": "still-open", "opened_at_ms": at(1, 8), "closed_at_ms": None},
            {"swing_id": "closed-next-day", "opened_at_ms": at(1, 10), "closed_at_ms": at(2, 9)},
            {"swing_id": "same-day", "opened_at_ms": at(3, 7), "closed_at_ms": at(3, 11)},
        ]

        result = portfolio_service._attach_bargain_timeline_counts(
            timeline,
            swings,
            now_ms=at(3, 15),
        )

        self.assertEqual(
            [
                (
                    point["open_bargain_count"],
                    point["closed_bargain_count"],
                    point["total_bargain_count"],
                )
                for point in result
            ],
            [(2, 0, 2), (1, 1, 2), (1, 2, 3)],
        )

    def test_bargain_flow_keeps_inactive_days_and_carries_in_open_positions(self):
        def at(day: int, hour: int = 0) -> int:
            return int(datetime(2026, 1, day, hour, tzinfo=timezone.utc).timestamp() * 1000)

        swings = [
            {"opened_at_ms": at(1), "closed_at_ms": at(5)},
            {"opened_at_ms": at(1), "closed_at_ms": at(2)},
            {"opened_at_ms": at(7), "closed_at_ms": at(7, 23)},
            {"opened_at_ms": at(10, 11), "closed_at_ms": at(10, 13)},
            {"opened_at_ms": at(10, 13), "closed_at_ms": None},
        ]
        flow = portfolio_service._bargain_flow(swings, now_ms=at(10, 12))

        def counts(period):
            return [(p["opened_count"], p["closed_count"], p["active_count"]) for p in period["buckets"]]

        recent = flow["recent"]
        self.assertEqual(recent["bucket_days"], 1)
        self.assertEqual(recent["buckets"][0]["start_date"], "2026-01-04")
        self.assertEqual(counts(recent), [(0, 0, 1), (0, 1, 0), (0, 0, 0), (1, 1, 0), (0, 0, 0), (0, 0, 0), (1, 0, 1)])
        history = flow["history"]
        self.assertEqual(history["bucket_days"], 7)
        self.assertEqual(counts(history), [(2, 1, 1), (2, 2, 1)])
        self.assertEqual(
            [(bucket["start_date"], bucket["end_date"]) for bucket in history["buckets"]],
            [("2025-12-29", "2026-01-04"), ("2026-01-05", "2026-01-10")],
        )

    def test_bargain_flow_switches_weeks_at_monday_midnight_utc(self):
        monday = int(datetime(2026, 1, 5, tzinfo=timezone.utc).timestamp() * 1000)
        flow = portfolio_service._bargain_flow(
            [{"opened_at_ms": monday - 1, "closed_at_ms": monday}], now_ms=monday,
        )

        self.assertEqual(flow["history"]["buckets"], [
            {
                "start_date": "2025-12-29", "end_date": "2026-01-04",
                "opened_count": 1, "closed_count": 0, "active_count": 1,
            },
            {
                "start_date": "2026-01-05", "end_date": "2026-01-05",
                "opened_count": 0, "closed_count": 1, "active_count": 0,
            },
        ])

    def test_bargain_flow_keeps_all_calendar_weeks_for_long_history(self):
        opened = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
        closed = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
        flow = portfolio_service._bargain_flow(
            [{"opened_at_ms": opened, "closed_at_ms": closed}], now_ms=closed,
        )

        history = flow["history"]
        self.assertEqual(history["bucket_days"], 7)
        self.assertEqual(len(history["buckets"]), 53)
        self.assertEqual(history["buckets"][0]["start_date"], "2024-12-30")
        self.assertEqual(history["buckets"][0]["opened_count"], 1)
        self.assertEqual(history["buckets"][0]["active_count"], 1)
        self.assertEqual(history["buckets"][1]["opened_count"], 0)
        self.assertEqual(history["buckets"][1]["closed_count"], 0)
        self.assertEqual(history["buckets"][1]["active_count"], 1)
        self.assertEqual(history["buckets"][-1]["start_date"], "2025-12-29")
        self.assertEqual(history["buckets"][-1]["closed_count"], 1)
        self.assertEqual(history["buckets"][-1]["active_count"], 0)

    def test_timeline_skips_incomplete_market_valuation(self):
        self.prices.stop()
        with patch.object(
            portfolio_service,
            "_fetch_market_price",
            return_value=(None, "price unavailable", None),
        ):
            self.add("SOL", 1, 10)
            snapshot, warnings = portfolio_service.load_portfolio_snapshot()

        self.assertEqual(snapshot["timeline"], [])
        self.assertIsNone(snapshot["summary"]["holdings_pnl"])
        self.assertTrue(any("Timeline was not updated" in warning for warning in warnings))

    def test_existing_entries_default_to_unassigned_custody(self):
        self.add("BTC", 1, 90)

        snapshot, _ = portfolio_service.load_portfolio_snapshot()

        holding = snapshot["holdings"][0]
        self.assertEqual(holding["quantity"], 1)
        self.assertEqual(holding["unassigned_quantity"], 1)
        self.assertEqual(holding["binance_quantity"], 0)
        self.assertEqual(snapshot["transactions"][0]["custody_location"], "unassigned")

    def test_custody_transfer_preserves_total_quantity_and_cost_basis(self):
        self.add("BTC", 2, 90)
        before, _ = portfolio_service.load_portfolio_snapshot()

        result, _ = portfolio_service.create_custody_transfer(
            {
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "quantity": 0.75,
                "source_custody": "unassigned",
                "destination_custody": "binance",
            }
        )

        before_holding = before["holdings"][0]
        holding = result["portfolio"]["holdings"][0]
        self.assertEqual(holding["quantity"], before_holding["quantity"])
        self.assertEqual(holding["invested_capital"], before_holding["invested_capital"])
        self.assertEqual(holding["total_gain"], before_holding["total_gain"])
        self.assertEqual(holding["binance_quantity"], 0.75)
        self.assertEqual(holding["unassigned_quantity"], 1.25)
        self.assertEqual(result["transaction"]["tx_type"], "custody_transfer")

    def test_non_stable_deposit_requires_entry_cost(self):
        with self.assertRaisesRegex(ValueError, "Entry cost is required"):
            portfolio_service.create_portfolio_transaction(
                {
                    "tx_type": "deposit",
                    "asset_symbol": "BTC",
                    "quantity": 0.5,
                    "quote_symbol": "USDT",
                    "custody_location": "binance",
                }
            )

    def test_deposit_and_withdraw_cross_treasury_boundary_without_mutating_target(self):
        self.add("BTC", 1, 90, "binance")
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {"target_quantity": 1, "minimum_holding_pct": 75},
        )

        deposited, _ = portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "deposit",
                "asset_symbol": "BTC",
                "quantity": 0.5,
                "price": 80,
                "quote_symbol": "USDT",
                "custody_location": "cold_storage",
            }
        )
        deposited_holding = deposited["portfolio"]["holdings"][0]
        self.assertEqual(deposited_holding["quantity"], 1.5)
        self.assertEqual(deposited_holding["invested_capital"], 130)
        self.assertEqual(deposited_holding["total_gain"], 20)
        self.assertEqual(deposited_holding["cold_storage_quantity"], 0.5)
        self.assertEqual(deposited_holding["target_quantity"], 1)
        self.assertEqual(deposited_holding["minimum_holding_pct"], 75)

        withdrawn, _ = portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "withdraw",
                "asset_symbol": "BTC",
                "quantity": 0.25,
                "quote_symbol": "USDT",
                "custody_location": "cold_storage",
            }
        )
        withdrawn_holding = withdrawn["portfolio"]["holdings"][0]
        self.assertEqual(withdrawn_holding["quantity"], 1.25)
        self.assertEqual(withdrawn_holding["invested_capital"], 110)
        self.assertEqual(withdrawn_holding["total_gain"], 15)
        self.assertEqual(withdrawn_holding["cold_storage_quantity"], 0.25)
        self.assertEqual(withdrawn_holding["target_quantity"], 1)
        self.assertEqual(withdrawn_holding["minimum_holding_pct"], 75)

    def test_stable_deposit_without_price_uses_par_cost_basis(self):
        result, _ = portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "deposit",
                "asset_symbol": "USDT",
                "quantity": 50,
                "quote_symbol": "USDT",
                "custody_location": "binance",
            }
        )

        holding = result["portfolio"]["holdings"][0]
        self.assertEqual(holding["quantity"], 50)
        self.assertEqual(holding["invested_capital"], 50)
        self.assertEqual(holding["binance_quantity"], 50)

    def test_policy_stays_dormant_after_full_release_and_returns_with_asset(self):
        self.add("BTC", 1, 90, "binance")
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {"target_quantity": 1, "minimum_holding_pct": 60},
        )
        released, _ = portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "withdraw",
                "asset_symbol": "BTC",
                "quantity": 1,
                "quote_symbol": "USDT",
                "custody_location": "binance",
            }
        )
        self.assertEqual(released["portfolio"]["holdings"], [])

        returned, _ = portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "deposit",
                "asset_symbol": "BTC",
                "quantity": 0.5,
                "price": 80,
                "quote_symbol": "USDT",
                "custody_location": "cold_storage",
            }
        )
        holding = returned["portfolio"]["holdings"][0]
        self.assertEqual(holding["target_quantity"], 1)
        self.assertEqual(holding["minimum_holding_pct"], 60)
        self.assertEqual(holding["cold_storage_quantity"], 0.5)

    def test_custody_transfer_cannot_exceed_source_location(self):
        portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "buy",
                "asset_symbol": "BTC",
                "quantity": 1,
                "price": 90,
                "quote_symbol": "USDT",
                "custody_location": "binance",
            }
        )

        with self.assertRaisesRegex(ValueError, "binance below zero"):
            portfolio_service.create_custody_transfer(
                {
                    "asset_symbol": "BTC",
                    "quantity": 1.1,
                    "source_custody": "binance",
                    "destination_custody": "cold_storage",
                }
            )

    def test_custody_transfer_can_be_voided_and_restored(self):
        self.add("BTC", 1, 90)
        created, _ = portfolio_service.create_custody_transfer(
            {
                "asset_symbol": "BTC",
                "quantity": 1,
                "source_custody": "unassigned",
                "destination_custody": "cold_storage",
            }
        )
        transaction_id = created["transaction"]["transaction_id"]

        voided, _ = portfolio_service.set_portfolio_transaction_status(transaction_id, "voided")
        self.assertEqual(voided["portfolio"]["holdings"][0]["unassigned_quantity"], 1)
        restored, _ = portfolio_service.set_portfolio_transaction_status(transaction_id, "settled")
        self.assertEqual(restored["portfolio"]["holdings"][0]["cold_storage_quantity"], 1)

    def test_schema_migrates_old_portfolio_rows_to_unassigned(self):
        database_path = Path(self.tmp.name) / "runtime.sqlite3"
        with closing(sqlite3.connect(database_path)) as connection:
            connection.executescript(
                """
                CREATE TABLE portfolio_accounts (
                    account_key TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    account_type TEXT NOT NULL DEFAULT 'spot',
                    base_currency TEXT NOT NULL DEFAULT 'USDT',
                    archived INTEGER NOT NULL DEFAULT 0,
                    created_at_ms INTEGER NOT NULL,
                    updated_at_ms INTEGER NOT NULL
                );
                CREATE TABLE portfolio_transactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    transaction_id TEXT NOT NULL UNIQUE,
                    account_key TEXT NOT NULL,
                    executed_at_ms INTEGER NOT NULL,
                    executed_at_text TEXT NOT NULL,
                    tx_type TEXT NOT NULL,
                    asset_symbol TEXT NOT NULL,
                    quote_symbol TEXT NOT NULL DEFAULT 'USDT',
                    quantity REAL NOT NULL,
                    price REAL,
                    fee_amount REAL,
                    fee_asset TEXT,
                    source TEXT NOT NULL DEFAULT 'manual',
                    status TEXT NOT NULL DEFAULT 'settled',
                    note TEXT,
                    external_order_id TEXT,
                    payload_json TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL,
                    updated_at_ms INTEGER NOT NULL
                );
                INSERT INTO portfolio_accounts VALUES ('manual_spot', 'Manual Spot', 'spot', 'USDT', 0, 1, 1);
                INSERT INTO portfolio_transactions (
                    transaction_id, account_key, executed_at_ms, executed_at_text, tx_type,
                    asset_symbol, quote_symbol, quantity, price, source, status, payload_json,
                    created_at_ms, updated_at_ms
                ) VALUES ('legacy', 'manual_spot', 1, '2026-01-01 00:00:00', 'buy',
                    'BTC', 'USDT', 1, 90, 'manual', 'settled', '{}', 1, 1);
                """
            )

        snapshot, _ = portfolio_service.load_portfolio_snapshot()

        self.assertEqual(snapshot["holdings"][0]["unassigned_quantity"], 1)
        self.assertEqual(snapshot["transactions"][0]["custody_location"], "unassigned")
        self.assertEqual(snapshot["holdings"][0]["target_quantity"], 1)
        self.assertEqual(snapshot["holdings"][0]["minimum_holding_pct"], 100)

    def test_existing_holding_initializes_safe_policy_once(self):
        self.add("BTC", 1, 90)
        initial, _ = portfolio_service.load_portfolio_snapshot()

        self.add("BTC", 0.5, 80)
        portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "sell",
                "asset_symbol": "BTC",
                "quantity": 0.25,
                "price": 100,
                "quote_symbol": "USDT",
            }
        )
        updated, _ = portfolio_service.load_portfolio_snapshot()

        self.assertEqual(initial["holdings"][0]["target_quantity"], 1)
        self.assertEqual(initial["holdings"][0]["minimum_holding_pct"], 100)
        self.assertEqual(initial["holdings"][0]["trading_objective"], "accumulate_cash")
        self.assertEqual(updated["holdings"][0]["quantity"], 1.25)
        self.assertEqual(updated["holdings"][0]["target_quantity"], 1)

    def test_strategy_sellable_uses_market_lots_without_changing_raw_inventory(self):
        self.add("IO", 7676.9, 0.14, "binance")
        portfolio_service.update_portfolio_asset_policy("IO", {
            "target_quantity": 9596.12, "minimum_holding_pct": 80, "trading_objective": "accumulate_asset",
        })
        save_exchange_account_snapshot({
            "captured_at_ms": int(time.time() * 1000), "can_trade": True,
            "balances": [{"asset_symbol": "IO", "free": 7676.9, "locked": 0}],
        })
        signal = {
            "asset_symbol": "IO", "quote_symbol": "USDT", "status": "ok",
            "evaluated_at_ms": int(time.time() * 1000), "current_price": 0.0675,
            "minimum_holding_pct": 80, "trading_objective": "accumulate_asset",
            "market_rules": {"status": "TRADING", "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "0.01"},
                {"filterType": "NOTIONAL", "minNotional": "5"},
            ]},
        }
        with patch.object(portfolio_service, "list_spot_signal_snapshots", return_value=[signal]):
            snapshot, _ = portfolio_service.load_portfolio_snapshot()
        holding = snapshot["holdings"][0]
        self.assertAlmostEqual(holding["immediately_sellable_quantity"], 0.004)
        self.assertEqual(holding["strategy_sellable_quantity"], 0)
        self.assertEqual(holding["sale_block"], "sale_minimum")
        config = portfolio_service.load_treasury_strategy_config()
        holding.update(immediately_sellable_quantity=1, custody_sellable_quantity=1, market_price=0.0675)
        self.assertEqual(portfolio_service._strategy_sellable(holding, signal, config), (0, "sale_minimum"))
        holding.update(immediately_sellable_quantity=130, custody_sellable_quantity=123.456)
        self.assertEqual(portfolio_service._strategy_sellable(holding, signal, config), (123.45, None))
        self.assertEqual(portfolio_service._strategy_sellable(holding, None, config), (None, "rules_pending"))
        holding["exchange_can_trade"] = False
        self.assertEqual(portfolio_service._strategy_sellable(holding, signal, config), (0, "trading_unavailable"))
        holding["sellable_inventory_is_exchange_verified"] = False
        self.assertEqual(portfolio_service._strategy_sellable(holding, signal, config), (None, "balance_unverified"))

    def test_sellable_requires_a_viable_campaign_round_trip_not_a_viable_first_level(self):
        config = replace(
            portfolio_service.load_treasury_strategy_config(),
            signal=SpotSignalConfig(base_tranches_pct=(10, 20, 30, 40)),
            progression=ProgressiveSwingConfig(close_profit_pct=5),
        )
        signal = {"market_rules": {"status": "TRADING", "filters": [
            {"filterType": "LOT_SIZE", "stepSize": "0.01"},
            {"filterType": "MIN_NOTIONAL", "minNotional": "5"},
        ]}}
        holding = {
            "spot_trading_state": "unlocked", "sellable_inventory_is_exchange_verified": True,
            "exchange_can_trade": True, "market_price": 1, "trading_objective": "accumulate_cash",
            "target_quantity": 48, "minimum_holding_pct": 50,
        }
        # Reference = 24. Up to 6 is full deploy; above 6 only half is budgeted.
        for raw, expected in [
            (5.25, 0),  # SELL clears the minimum, but the goal BUY would not.
            (5.27, 5.27),  # Only combined levels can open.
            (6, 6),
            (6.01, 0),
            (10.53, 0),  # Half rounds down to 5.26 before the buyback check.
            (10.54, 10.54),
        ]:
            with self.subTest(raw=raw):
                holding.update(immediately_sellable_quantity=raw, custody_sellable_quantity=raw)
                self.assertEqual(
                    portfolio_service._strategy_sellable(holding, signal, config),
                    (expected, None if expected else "sale_minimum"),
                )
        holding.update(trading_objective="accumulate_asset", immediately_sellable_quantity=5.25,
                       custody_sellable_quantity=5.25)
        self.assertEqual(portfolio_service._strategy_sellable(holding, signal, config), (5.25, None))

    def test_spot_mode_locks_assets_without_mutating_stored_policy(self):
        self.add("BTC", 1, 90, "binance")
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {"target_quantity": 1, "minimum_holding_pct": 75},
        )
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [{"asset_symbol": "BTC", "free": 1, "locked": 0}],
            }
        )

        with patch.dict(os.environ, {"SCROOGE_SPOT_EXECUTION_ENABLED": "0"}):
            read_only, _ = portfolio_service.load_portfolio_snapshot()

        locked = read_only["holdings"][0]
        self.assertEqual(locked["spot_trading_state"], "locked")
        self.assertEqual(locked["spot_trading_state_reason"], "execution_disabled")
        self.assertEqual(locked["immediately_sellable_quantity"], 0)
        self.assertEqual(locked["minimum_holding_pct"], 75)

        enabled, _ = portfolio_service.load_portfolio_snapshot()
        unlocked = enabled["holdings"][0]
        self.assertEqual(unlocked["spot_trading_state"], "unlocked")
        self.assertEqual(unlocked["spot_trading_state_reason"], "policy_allows_trading")
        self.assertEqual(unlocked["minimum_holding_pct"], 75)

    def test_spot_order_preview_is_unavailable_in_read_only_mode(self):
        with patch.dict(os.environ, {"SCROOGE_SPOT_EXECUTION_ENABLED": "0"}):
            with self.assertRaisesRegex(ValueError, "safety switch"):
                portfolio_service.create_spot_order_preview(
                    {"asset_symbol": "BTC", "side": "buy", "quantity": 0.25}
                )

    def test_enabled_spot_mode_keeps_fully_protected_asset_locked(self):
        self.add("BTC", 1, 90)

        snapshot, _ = portfolio_service.load_portfolio_snapshot()

        holding = snapshot["holdings"][0]
        self.assertEqual(holding["minimum_holding_pct"], 100)
        self.assertEqual(holding["spot_trading_state"], "locked")
        self.assertEqual(holding["spot_trading_state_reason"], "fully_protected")

    def test_asset_policy_can_be_updated_without_changing_holding(self):
        self.add("BTC", 1, 90)

        result, _ = portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {
                "quote_symbol": "USDT",
                "target_quantity": 0.8,
                "minimum_holding_pct": 75,
            },
        )

        holding = result["portfolio"]["holdings"][0]
        self.assertEqual(result["policy"]["target_quantity"], 0.8)
        self.assertEqual(result["policy"]["minimum_holding_pct"], 75)
        self.assertEqual(holding["quantity"], 1)
        self.assertEqual(holding["target_quantity"], 0.8)
        self.assertEqual(holding["minimum_holding_pct"], 75)

    def test_asset_policy_objective_updates_existing_open_bargains(self):
        self.add("BTC", 1, 90)
        create_spot_swing(
            {
                "swing_id": "policy-objective-btc",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_cash",
                "source": "strategy",
            }
        )
        append_spot_swing_execution(
            {
                "execution_id": "policy-objective-btc-sell",
                "swing_id": "policy-objective-btc",
                "symbol": "BTCUSDT",
                "side": "sell",
                "quantity": 0.25,
                "price": 100,
                "source": "strategy",
            }
        )

        result, _ = portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {
                "target_quantity": 1,
                "minimum_holding_pct": 75,
                "trading_objective": "accumulate_asset",
            },
        )

        self.assertEqual(result["policy"]["trading_objective"], "accumulate_asset")
        self.assertEqual(
            load_spot_swing("policy-objective-btc")["trading_objective"],
            "accumulate_asset",
        )
        bargain = portfolio_service.load_portfolio_bargain_ledger()["entries"][0]["swing"]
        self.assertEqual(bargain["trading_objective"], "accumulate_asset")

    def test_asset_policy_validates_target_and_minimum_holding(self):
        self.add("BTC", 1, 90)

        with self.assertRaisesRegex(ValueError, "greater than zero"):
            portfolio_service.update_portfolio_asset_policy(
                "BTC",
                {"target_quantity": 0, "minimum_holding_pct": 100},
            )
        with self.assertRaisesRegex(ValueError, "between 0% and 100%"):
            portfolio_service.update_portfolio_asset_policy(
                "BTC",
                {"target_quantity": 1, "minimum_holding_pct": 101},
            )

    def test_unknown_asset_policy_cannot_be_created(self):
        with self.assertRaisesRegex(LookupError, "not found"):
            portfolio_service.update_portfolio_asset_policy(
                "BTC",
                {"target_quantity": 1, "minimum_holding_pct": 100},
            )

    def test_sellable_inventory_respects_policy_and_binance_balance(self):
        self.add("BTC", 300, 90, "binance")
        self.add("BTC", 800, 90, "cold_storage")

        result, _ = portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {"target_quantity": 1000, "minimum_holding_pct": 80},
        )

        holding = result["portfolio"]["holdings"][0]
        self.assertEqual(holding["quantity"], 1100)
        self.assertEqual(holding["protected_floor_quantity"], 800)
        self.assertEqual(holding["amount_above_protected_floor"], 300)
        self.assertEqual(holding["policy_sellable_quantity"], 300)
        self.assertEqual(holding["immediately_sellable_quantity"], 0)
        self.assertFalse(holding["sellable_inventory_is_exchange_verified"])
        self.assertEqual(holding["target_delta_quantity"], 100)

    def test_policy_and_custody_sellable_inventory_are_reported_separately(self):
        self.add("BTC", 100, 90, "binance")
        self.add("BTC", 1000, 90, "cold_storage")

        result, _ = portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {"target_quantity": 1000, "minimum_holding_pct": 80},
        )

        holding = result["portfolio"]["holdings"][0]
        self.assertEqual(holding["amount_above_protected_floor"], 300)
        self.assertEqual(holding["policy_sellable_quantity"], 300)
        self.assertEqual(holding["custody_sellable_quantity"], 100)
        self.assertEqual(holding["immediately_sellable_quantity"], 0)

    def test_holding_below_protected_floor_has_no_sellable_inventory(self):
        self.add("BTC", 700, 90, "binance")

        result, _ = portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {"target_quantity": 1000, "minimum_holding_pct": 80},
        )

        holding = result["portfolio"]["holdings"][0]
        self.assertEqual(holding["protected_floor_quantity"], 800)
        self.assertEqual(holding["amount_below_protected_floor"], 100)
        self.assertEqual(holding["amount_above_protected_floor"], 0)
        self.assertEqual(holding["immediately_sellable_quantity"], 0)

    def test_custody_move_changes_liquidity_but_not_policy_surplus(self):
        self.add("BTC", 1000, 90)
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {"target_quantity": 1000, "minimum_holding_pct": 80},
        )
        before, _ = portfolio_service.load_portfolio_snapshot()

        moved, _ = portfolio_service.create_custody_transfer(
            {
                "asset_symbol": "BTC",
                "quantity": 150,
                "source_custody": "unassigned",
                "destination_custody": "binance",
            }
        )

        before_holding = before["holdings"][0]
        holding = moved["portfolio"]["holdings"][0]
        self.assertEqual(before_holding["amount_above_protected_floor"], 200)
        self.assertEqual(before_holding["immediately_sellable_quantity"], 0)
        self.assertEqual(holding["amount_above_protected_floor"], 200)
        self.assertEqual(holding["policy_sellable_quantity"], 200)
        self.assertEqual(holding["custody_sellable_quantity"], 150)
        self.assertEqual(holding["immediately_sellable_quantity"], 0)

    def test_live_cold_storage_limits_campaign_to_binance_custody(self):
        self.add("BTC", 300, 90, "binance")
        self.add("BTC", 700, 90, "cold_storage")
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {"target_quantity": 1000, "minimum_holding_pct": 20},
        )
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [{"asset_symbol": "BTC", "free": 250, "locked": 50}],
            }
        )

        snapshot, _ = portfolio_service.load_portfolio_snapshot()

        holding = snapshot["holdings"][0]
        campaign = initialize_sell_campaign_capacity(
            {"active_side": "sell", "campaign_id": "mixed-custody"},
            holding,
        )
        self.assertEqual(holding["protected_floor_quantity"], 200)
        self.assertEqual(holding["policy_sellable_quantity"], 800)
        self.assertEqual(holding["custody_sellable_quantity"], 300)
        self.assertEqual(holding["immediately_sellable_quantity"], 250)
        self.assertEqual(campaign["campaign_capacity_quantity"], 150)

    def test_fresh_exchange_snapshot_caps_immediate_inventory_by_free_balance(self):
        self.add("BTC", 300, 90, "binance")
        self.add("BTC", 800, 90, "cold_storage")
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {"target_quantity": 1000, "minimum_holding_pct": 80},
        )
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 220, "locked": 80},
                    {"asset_symbol": "USDT", "free": 125, "locked": 5},
                ],
            }
        )

        snapshot, _ = portfolio_service.load_portfolio_snapshot()

        holding = snapshot["holdings"][0]
        self.assertEqual(holding["policy_sellable_quantity"], 300)
        self.assertEqual(holding["custody_sellable_quantity"], 300)
        self.assertEqual(holding["exchange_binance_free_quantity"], 220)
        self.assertEqual(holding["exchange_binance_locked_quantity"], 80)
        self.assertEqual(holding["immediately_sellable_quantity"], 220)
        self.assertEqual(holding["binance_custody_variance"], 0)
        self.assertTrue(holding["sellable_inventory_is_exchange_verified"])
        self.assertEqual(snapshot["exchange"]["usdt_free"], 125)
        self.assertEqual(snapshot["summary"]["binance_spot_usdt_free"], 125)

    def test_exchange_balance_is_visibility_only_and_not_double_counted(self):
        self.add("BTC", 1, 90, "binance")
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 500, "locked": 0},
                ],
            }
        )

        snapshot, _ = portfolio_service.load_portfolio_snapshot()

        self.assertEqual(snapshot["summary"]["total_value"], 100)
        self.assertEqual(snapshot["summary"]["dry_powder"], 0)
        self.assertEqual(snapshot["exchange"]["usdt_free"], 500)

    def test_stale_or_failed_exchange_snapshot_is_not_immediately_sellable(self):
        self.add("BTC", 2, 90, "binance")
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {"target_quantity": 1, "minimum_holding_pct": 0},
        )
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int((time.time() - portfolio_service.SPOT_BALANCE_STALE_AFTER_SECONDS - 1) * 1000),
                "can_trade": True,
                "balances": [{"asset_symbol": "BTC", "free": 2, "locked": 0}],
            }
        )

        stale, _ = portfolio_service.load_portfolio_snapshot()
        stale_holding = stale["holdings"][0]
        self.assertTrue(stale["exchange"]["is_stale"])
        self.assertEqual(stale_holding["immediately_sellable_quantity"], 0)
        self.assertFalse(stale_holding["sellable_inventory_is_exchange_verified"])

        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [{"asset_symbol": "BTC", "free": 2, "locked": 0}],
            }
        )
        mark_exchange_account_snapshot_error("temporary failure")
        failed, _ = portfolio_service.load_portfolio_snapshot()
        failed_holding = failed["holdings"][0]
        self.assertEqual(failed["exchange"]["status"], "error")
        self.assertEqual(failed_holding["exchange_binance_free_quantity"], 2)
        self.assertEqual(failed_holding["immediately_sellable_quantity"], 0)
        self.assertFalse(failed_holding["sellable_inventory_is_exchange_verified"])

    def test_manual_spot_sell_preview_uses_binance_free_and_projects_target(self):
        self.add("BTC", 1, 90, "binance")
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {"target_quantity": 1, "minimum_holding_pct": 50},
        )
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 100, "locked": 0},
                ],
            }
        )

        preview = portfolio_service.create_spot_order_preview(
            {"asset_symbol": "BTC", "side": "sell", "quantity": 0.25}
        )

        self.assertEqual(preview["status"], "previewed")
        self.assertEqual(preview["side"], "sell")
        self.assertEqual(preview["estimated_quote_value"], 25)
        self.assertEqual(preview["protected_floor_quantity"], 0.5)
        self.assertEqual(preview["projected_holding_quantity"], 0.75)
        self.assertEqual(len(preview["client_order_id"]), 35)

        beyond_policy = portfolio_service.create_spot_order_preview(
            {"asset_symbol": "BTC", "side": "sell", "quantity": 0.6}
        )
        self.assertEqual(beyond_policy["available_asset_quantity"], 1)
        self.assertEqual(beyond_policy["request"]["projected_target_quantity"], 0.4)

        with self.assertRaisesRegex(ValueError, "Binance Free balance"):
            portfolio_service.create_spot_order_preview(
                {"asset_symbol": "BTC", "side": "sell", "quantity": 1.1}
            )

        create_spot_swing(
            {
                "swing_id": "strategy-floor-guard",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_cash",
                "planned_quantity": 0.6,
                "source": "strategy",
            }
        )
        with self.assertRaisesRegex(ValueError, "immediately sellable"):
            portfolio_service.create_strategy_spot_order_intent(
                {
                    "asset_symbol": "BTC",
                    "side": "sell",
                    "quantity": 0.6,
                    "swing_id": "strategy-floor-guard",
                    "reason": {"action_type": "open", "signal_level": 1},
                }
            )

    def test_spot_buy_preview_requires_available_usdt(self):
        self.add("BTC", 1, 90, "binance")
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 20, "locked": 0},
                ],
            }
        )

        with self.assertRaisesRegex(ValueError, "only \\$20.00 USDT"):
            portfolio_service.create_spot_order_preview(
                {"asset_symbol": "BTC", "side": "buy", "quantity": 0.25}
            )

    def test_treasury_intake_previews_buy_without_creating_empty_holding(self):
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [{"asset_symbol": "USDT", "free": 100, "locked": 0}],
            }
        )

        with self.assertRaisesRegex(LookupError, "Treasury asset was not found"):
            portfolio_service.create_spot_order_preview(
                {"asset_symbol": "ETH", "side": "buy", "quantity": 2}
            )

        preview = portfolio_service.create_spot_order_preview(
            {
                "asset_symbol": "ETH",
                "side": "buy",
                "quantity": 2,
                "treasury_intake": True,
            }
        )

        self.assertEqual(preview["estimated_quote_value"], 40)
        self.assertEqual(preview["projected_holding_quantity"], 2)
        self.assertTrue(preview["request"]["treasury_intake"])
        self.assertEqual(preview["request"]["initial_target_quantity"], 2)
        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        self.assertEqual(snapshot["holdings"], [])

    def test_dry_powder_does_not_receive_asset_policy(self):
        self.add("USDT", 500, 1, "binance")

        snapshot, _ = portfolio_service.load_portfolio_snapshot()

        holding = snapshot["holdings"][0]
        self.assertIsNone(holding["target_quantity"])
        self.assertEqual(holding["immediately_sellable_quantity"], 0)
        with self.assertRaisesRegex(ValueError, "Dry Powder"):
            portfolio_service.update_portfolio_asset_policy(
                "USDT",
                {"target_quantity": 500, "minimum_holding_pct": 100},
            )

    def test_cash_policy_projects_accrued_retention_without_retroactive_reserve_lock(self):
        self.add("USDT", 100, 1, "binance")

        result, _ = portfolio_service.update_portfolio_cash_policy(
            {"free_cash_retention_pct": 25}
        )

        summary = result["portfolio"]["summary"]
        self.assertEqual(result["policy"]["free_cash_retention_pct"], 25)
        self.assertEqual(summary["vault_reserve_available"], 100)
        self.assertEqual(summary["vault_reserve_retained"], 0)
        self.assertEqual(summary["vault_reserve_spendable"], 100)

        create_spot_swing(
            {
                "swing_id": "retained-profit",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_cash",
                "planned_quantity": 2,
                "source": "strategy",
                "opened_at_ms": 1_000,
            }
        )
        for execution_id, side, price, timestamp, reason in (
            ("retained-open", "sell", 100, 2_000, {}),
            (
                "retained-close",
                "buy",
                50,
                3_000,
                {"action_type": "close", "close_reason": "profit_target"},
            ),
        ):
            append_spot_swing_execution(
                {
                    "execution_id": execution_id,
                    "swing_id": "retained-profit",
                    "venue": "binance",
                    "symbol": "BTCUSDT",
                    "side": side,
                    "quantity": 2,
                    "price": price,
                    "quote_quantity": 2 * price,
                    "source": "strategy",
                    "reason": reason,
                    "executed_at_ms": timestamp,
                }
            )
        apply_spot_swing_cash_retention("retained-profit")

        snapshot, _ = portfolio_service.load_portfolio_snapshot()
        self.assertEqual(snapshot["summary"]["vault_reserve_retained"], 25)
        self.assertEqual(snapshot["summary"]["vault_reserve_spendable"], 75)

        self.add("BTC", 1, 90, "binance")
        create_spot_swing(
            {
                "swing_id": "protected-loss-close",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_asset",
                "source": "strategy",
            }
        )
        append_spot_swing_execution(
            {
                "execution_id": "protected-loss-open",
                "swing_id": "protected-loss-close",
                "symbol": "BTCUSDT",
                "side": "sell",
                "quantity": 0.9,
                "price": 10,
                "source": "strategy",
            }
        )
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 100, "locked": 0},
                ],
            }
        )
        with self.assertRaisesRegex(ValueError, "committed proceeds"):
            portfolio_service.create_bargain_close_preview("protected-loss-close", use_protected_cash=True)
        close_preview = portfolio_service.create_bargain_close_preview("protected-loss-close")
        self.assertEqual(close_preview["available_quote_quantity"], 9)
        self.assertLess(close_preview["requested_quantity"], .9)
        self.assertGreater(close_preview["request"]["projected_gap"], 0)
        self.assertAlmostEqual(close_preview["request"]["estimated_spendable"], 0)
        self.assertAlmostEqual(close_preview["request"]["estimated_protected_cash_required"], 0)

        released, _ = portfolio_service.release_portfolio_retained_cash({"quantity": 10})
        self.assertEqual(released["portfolio"]["summary"]["vault_reserve_retained"], 15)
        self.assertEqual(released["portfolio"]["summary"]["vault_reserve_spendable"], 76)

        retained, _ = portfolio_service.transfer_portfolio_retained_cash(
            {"direction": "to_retained", "quantity": 20}
        )
        self.assertEqual(retained["portfolio"]["summary"]["vault_reserve_retained"], 35)
        self.assertEqual(retained["portfolio"]["summary"]["vault_reserve_spendable"], 56)

    def test_office_transfer_changes_treasury_value_and_invested_capital_together(self):
        self.add("USDT", 100, 1, "binance")

        withdrawn, _ = portfolio_service.record_confirmed_office_transfer(
            transfer_ref="to-office-1",
            direction="to_office",
            quantity=30,
            external_transfer_id="101",
        )
        outgoing_summary = withdrawn["portfolio"]["summary"]
        self.assertEqual(outgoing_summary["total_value"], 70)
        self.assertEqual(outgoing_summary["invested_capital"], 70)
        self.assertEqual(outgoing_summary["total_gain"], 0)
        self.assertEqual(outgoing_summary["other_treasury_gain"], 0)

        deposited, _ = portfolio_service.record_confirmed_office_transfer(
            transfer_ref="from-office-1",
            direction="from_office",
            quantity=10,
            external_transfer_id="102",
        )
        incoming_summary = deposited["portfolio"]["summary"]
        self.assertEqual(incoming_summary["total_value"], 80)
        self.assertEqual(incoming_summary["invested_capital"], 80)
        self.assertEqual(incoming_summary["total_gain"], 0)
        self.assertEqual(incoming_summary["other_treasury_gain"], 0)

        ledger = portfolio_service.load_portfolio_asset_ledger("USDT")
        deltas = [
            entry.get("free_cash_delta")
            for entry in ledger["entries"]
            if entry["entry_type"] == "transaction"
        ]
        self.assertCountEqual(deltas[:2], [10, -30])

    def test_office_transfer_reduces_capital_even_when_cash_was_strategy_generated(self):
        self.add("BTC", 1, 100, "binance")
        append_portfolio_transaction(
            {
                "transaction_id": "generated-usdt",
                "account_key": "manual_spot",
                "executed_at": "2026-09-28 12:00:00",
                "tx_type": "deposit",
                "asset_symbol": "USDT",
                "quote_symbol": "USDT",
                "quantity": 50,
                "price": 1,
                "source": "binance_strategy",
                "status": "settled",
                "custody_location": "binance",
                "capital_effect": "none",
            }
        )

        before_transfer, _ = portfolio_service.load_portfolio_snapshot()
        self.assertEqual(before_transfer["summary"]["other_treasury_gain"], 50)
        self.assertEqual(before_transfer["summary"]["hodl_component_gain"], 50)

        transferred, _ = portfolio_service.record_confirmed_office_transfer(
            transfer_ref="generated-to-office",
            direction="to_office",
            quantity=30,
            external_transfer_id="103",
        )

        summary = transferred["portfolio"]["summary"]
        self.assertEqual(summary["total_value"], 120)
        self.assertEqual(summary["invested_capital"], 70)
        self.assertEqual(summary["total_gain"], 50)
        self.assertEqual(summary["other_treasury_gain"], 50)
        self.assertEqual(
            summary["hodl_component_gain"]
            + summary["bargains_total_gain"]
            + summary["realized_manual_gain"],
            summary["total_gain"],
        )


if __name__ == "__main__":
    unittest.main()
