import os
import subprocess
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from core.tenancy import AccessDenied, SINGLE_OWNER, WorkspaceDirectory, WorkspaceScope, provision_workspace


@unittest.skipUnless(os.getenv("SCROOGE_TEST_PG_BIN"), "Set SCROOGE_TEST_PG_BIN for isolated PostgreSQL tests")
class PostgresCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import psycopg

        pg = Path(os.environ["SCROOGE_TEST_PG_BIN"]).resolve()
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        data = root / "data"
        subprocess.run(
            [pg / "initdb", "-D", data, "--locale=C", "-E", "UTF8", "-U", "postgres",
             "--auth-local=trust", "--auth-host=reject"], check=True, stdout=subprocess.DEVNULL,
        )
        ctl = [pg / "pg_ctl", "-D", data, "-w"]
        with (data / "postgresql.conf").open("a") as config:
            socket_dir = str(root).replace("'", "''")
            config.write(f"\nlisten_addresses = ''\nunix_socket_directories = '{socket_dir}'\nport = 5432\n")
        subprocess.run(
            [*ctl, "-l", root / "server.log", "start"],
            check=True, stdout=subprocess.DEVNULL,
        )
        cls.addClassCleanup(subprocess.run, [*ctl, "-m", "fast", "stop"], check=True,
                            stdout=subprocess.DEVNULL)
        cls.params = dict(host=str(root), hostaddr="", dbname="postgres", port=5432, autocommit=True)
        migrations = Path(__file__).resolve().parents[1] / "migrations"
        with psycopg.connect(user="postgres", **cls.params) as admin:
            for migration in sorted(migrations.glob("*.sql")):
                admin.execute(migration.read_text())
            admin.execute("CREATE ROLE directory_test LOGIN IN ROLE scrooge_directory")
            admin.execute("CREATE ROLE provision_test LOGIN IN ROLE scrooge_provision")
            admin.execute("CREATE ROLE preview_test LOGIN IN ROLE scrooge_preview")
            admin.execute("CREATE ROLE issuer_test LOGIN IN ROLE scrooge_session_issuer")

    def setUp(self):
        self.directory = WorkspaceDirectory(self.connect())
        self.provisioner = self.connect("provision_test")
        self.alice = provision_workspace(self.provisioner, str(uuid4()))
        self.bob = provision_workspace(self.provisioner, str(uuid4()))
        self.first = self.directory.create_account(self.alice)
        self.second = self.directory.create_account(self.bob)

    def connect(self, role="directory_test"):
        import psycopg

        db = psycopg.connect(user=role, **self.params)
        self.addCleanup(db.close)
        return db


class WorkspaceTests(PostgresCase):
    def test_persistent_separate_account_lists(self):
        third = self.directory.create_account(self.alice)
        reader = WorkspaceDirectory(self.connect())
        self.assertCountEqual(reader.list_accounts(self.alice), [self.first, third])
        self.assertEqual(reader.list_accounts(self.bob), [self.second])
        self.assertNotEqual(self.alice.workspace_id, self.bob.workspace_id)

    def test_workspace_substitution_and_legacy_fallback_denied(self):
        for scope in (WorkspaceScope(self.alice.user_id, self.bob.workspace_id), SINGLE_OWNER):
            with self.assertRaises(AccessDenied):
                self.directory.list_accounts(scope)
            with self.assertRaises(AccessDenied):
                self.directory.create_account(scope)
            with self.assertRaises(AccessDenied):
                self.directory.disable_workspace(scope)
            with self.assertRaises(AccessDenied):
                self.directory.require_account(scope, self.second.account_id)
        self.assertEqual(self.directory.list_accounts(self.bob), [self.second])

    def test_unknown_and_foreign_account_indistinguishable(self):
        for account_id in ("unknown", str(uuid4()), self.second.account_id):
            for operation in (self.directory.require_account, self.directory.revoke_account):
                with self.assertRaisesRegex(AccessDenied, "^Access denied$"):
                    operation(self.alice, account_id)
        self.assertEqual(self.directory.list_accounts(self.bob), [self.second])

    def test_worker_rechecks_revoked_account_and_disabled_workspace(self):
        worker = WorkspaceDirectory(self.connect())
        self.assertEqual(worker.require_account(self.alice, self.first.account_id), self.first)
        self.directory.revoke_account(self.alice, self.first.account_id)
        with self.assertRaises(AccessDenied):
            worker.require_account(self.alice, self.first.account_id)
        self.assertEqual(worker.list_accounts(self.alice), [])
        self.directory.disable_workspace(self.bob)
        with self.assertRaises(AccessDenied):
            worker.require_account(self.bob, self.second.account_id)
        with self.assertRaises(AccessDenied):
            worker.create_account(self.bob)

    def test_provisioning_requires_unique_nonlegacy_identity(self):
        from psycopg.errors import UniqueViolation

        for invalid in ("", " ", " alice", SINGLE_OWNER.user_id):
            with self.assertRaises(ValueError):
                provision_workspace(self.provisioner, invalid)
        with self.assertRaises(UniqueViolation):
            provision_workspace(self.provisioner, self.alice.user_id)

    def test_roles_have_separate_permissions(self):
        from psycopg.errors import InsufficientPrivilege

        with self.assertRaises(InsufficientPrivilege):
            provision_workspace(self.directory.db, str(uuid4()))
        with self.assertRaises(InsufficientPrivilege):
            self.provisioner.execute("SELECT * FROM tenancy.exchange_accounts")

    def test_rls_unfiltered_queries_and_connection_reuse(self):
        db = self.directory.db
        query = "SELECT account_id::text FROM tenancy.exchange_accounts"
        self.assertEqual(db.execute(query).fetchall(), [])
        for account in (self.first, self.second):
            with self.directory._transaction(account.owner):
                self.assertEqual(db.execute(query).fetchall(), [(account.account_id,)])
                self.assertEqual(db.execute("SELECT owner_id FROM tenancy.workspaces").fetchall(),
                                 [(account.owner.user_id,)])
            self.assertEqual(db.execute(query).fetchall(), [])
        with self.assertRaises(AccessDenied):
            self.directory.require_account(self.alice, self.second.account_id)
        self.assertEqual(db.execute(query).fetchall(), [])

    def test_rls_denies_foreign_writes(self):
        from psycopg.errors import InsufficientPrivilege

        db = self.directory.db
        with self.assertRaises(InsufficientPrivilege):
            with self.directory._transaction(self.alice):
                db.execute("INSERT INTO tenancy.exchange_accounts(account_id, workspace_id) VALUES (%s, %s)",
                           (uuid4(), self.bob.workspace_id))
        self.assertEqual(self.directory.list_accounts(self.bob), [self.second])

    def test_nested_context_cannot_change_owner(self):
        with self.directory._transaction(self.alice):
            with self.assertRaises(RuntimeError):
                self.directory.list_accounts(self.bob)

    def test_disabled_workspace_hides_slots_and_cannot_be_reactivated(self):
        db = self.directory.db
        self.directory.disable_workspace(self.alice)
        with db.transaction():
            db.execute("SELECT set_config('scrooge.owner', %s, true), "
                       "set_config('scrooge.workspace', %s, true)",
                       (self.alice.user_id, self.alice.workspace_id))
            self.assertEqual(db.execute("SELECT * FROM tenancy.exchange_accounts").fetchall(), [])
            self.assertEqual(db.execute("UPDATE tenancy.workspaces SET active = true").rowcount, 0)


class PreviewTests(PostgresCase):
    origin = "https://preview.test"

    def setUp(self):
        import psycopg
        from fastapi.testclient import TestClient
        from api.workspace_preview import COOKIE, create_preview_app, issue_session

        super().setUp()
        self.admin = self.connect("postgres")
        self.seed_books(self.first, 2, 5)
        self.seed_books(self.second, 7, 11)
        issuer = self.connect("issuer_test")
        self.token_a = issue_session(issuer, self.alice.user_id)
        self.token_b = issue_session(issuer, self.bob.user_id)
        self.role = "preview_test"
        app = create_preview_app(lambda: psycopg.connect(user=self.role, **self.params), origin=self.origin)
        self.a = self.enterContext(TestClient(app, base_url=self.origin))
        self.b = self.enterContext(TestClient(app, base_url=self.origin))
        for client, token in ((self.a, self.token_a), (self.b, self.token_b)):
            client.headers["origin"] = self.origin
            client.cookies.set(COOKIE, token)

    def seed_books(self, account, trades, bargains):
        # Deliberately reuse business IDs across tenants to expose incomplete joins.
        key = account.account_id
        self.admin.execute("INSERT INTO books.preferences VALUES (%s, %s, true)",
                           (account.owner.workspace_id, account == self.first))
        self.admin.execute("INSERT INTO books.futures_contracts VALUES (%s, 'BTCUSDT', 3, 3.8, 1.8)", (key,))
        self.admin.execute("""
            INSERT INTO books.futures_trades
            SELECT %s, 'trade-' || i, 'ASSET' || i || 'USDT', 'long', 0.02, 300, now(), NULL, NULL
            FROM generate_series(1, %s::int) i
        """, (key, trades))
        self.admin.execute("""
            INSERT INTO books.futures_trades VALUES
            (%s, 'past', 'BTCUSDT', 'short', 1, 50000, now() - interval '1 day', now(), %s)
        """, (key, trades))
        self.admin.execute("""
            INSERT INTO books.spot_policies VALUES (%s, 'BTC', %s, 80, 'accumulate_cash')
        """, (key, bargains))
        self.admin.execute("""
            INSERT INTO books.spot_swings
            SELECT %s, 's-' || i, 'BTC', 'sell', 4.75, 'open', now(), NULL
            FROM generate_series(1, %s::int) i
        """, (key, bargains + 1))
        self.admin.execute("""
            INSERT INTO books.portfolio_transactions VALUES
            (%s, 'initial', NULL, NULL, 'transfer', 'BTC', 'binance', 1.000000000000000001, now())
        """, (key,))
        self.admin.execute("""
            INSERT INTO books.portfolio_transactions
            SELECT %s, leg || i, 'fill-' || i, 's-' || i, leg, asset, 'binance', delta, now()
            FROM generate_series(1, %s::int) i
            CROSS JOIN (VALUES ('asset', 'BTC', -0.01), ('quote', 'USDT', 500)) legs(leg, asset, delta)
        """, (key, bargains))

    def test_books_are_scoped_and_holdings_are_derived_exactly(self):
        for client, own, other, trades, bargains, balance in (
            (self.a, self.first, self.second, 2, 5, "0.950000000000000001"),
            (self.b, self.second, self.first, 7, 11, "0.890000000000000001"),
        ):
            response = client.get(f"/api/accounts/{own.account_id}/books")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            office, treasury = data["office"], data["treasury"]
            self.assertEqual(len(office["positions"]), trades)
            self.assertEqual(office["contract"]["leverage"], 3)
            self.assertEqual(office["statistics"]["net_pnl_usdt"], str(trades))
            self.assertEqual(office["history"][0]["trade_id"], "past")
            self.assertEqual(len(treasury["bargains"]), bargains)
            self.assertEqual(treasury["bargains"][0]["initial_goal_pct"], "4.75")
            self.assertEqual(treasury["policies"][0]["target_quantity"], str(bargains))
            self.assertEqual(treasury["holdings"][0]["quantity"], balance)
            self.assertEqual(treasury["holdings"][1]["quantity"], str(500 * bargains))
            self.assertEqual(len(data["ledger"]), 1 + 2 * bargains)
            self.assertEqual(client.get("/api/preferences").json()["daily_report_enabled"], client == self.a)
            for key in (other.account_id, str(uuid4()), "invalid"):
                self.assertEqual(client.get(f"/api/accounts/{key}/books").status_code, 404)

    def test_same_owner_multiple_accounts_and_revoke(self):
        extra = self.directory.create_account(self.alice)
        url = f"/api/accounts/{extra.account_id}/books"
        data = self.a.get(url).json()
        self.assertEqual(data["ledger"], [])
        self.assertIsNone(data["office"]["contract"])
        self.assertEqual(data["treasury"]["holdings"], [])
        self.directory.revoke_account(self.alice, extra.account_id)
        self.assertEqual(self.a.get(url).status_code, 404)

    @staticmethod
    def strategy_settings():
        return {
            "office": {
                "symbol": "BTCUSDT", "strategy_mode": "realtime", "leverage": 3,
                "use_full_balance": True, "qty": None,
                "intervals": {"small": "5m", "medium": "1h", "big": "4h"},
                "indicator_inputs": {"rsi": "intrabar", "ema": "closed", "atr": "closed", "bb": "intrabar"},
                "params": {
                    "sl_mult": 3.8, "tp_mult": 1.8, "trail_atr_mult": 1.2,
                    "rsi_extreme_long": 20, "rsi_extreme_short": 80,
                    "rsi_long_open_threshold": 40, "rsi_long_tp_threshold": 60,
                    "rsi_long_close_threshold": 65, "rsi_short_open_threshold": 60,
                    "rsi_short_tp_threshold": 40, "rsi_short_close_threshold": 35,
                },
            },
            "treasury": {
                "signal_refresh_seconds": 60,
                "signal": {"levels_pct": [2,3,4,6], "base_tranches_pct": [10,20,30,40],
                           "accumulation_tranches_pct": [1,3,5,10]},
                "progression": {"close_profit_pct": 5, "campaign_capacity_pct": 50,
                                "full_deploy_threshold_pct": 25},
            },
        }

    def test_settings_history_matches_personal_contract_without_yaml_fallback(self):
        from unittest.mock import patch
        from api.services.config_service import office_contract, extract_treasury_rules
        from api.workspace_settings import save_settings, RevisionConflict

        key = self.first.account_id
        url = f"/api/accounts/{key}"
        data = self.strategy_settings()
        with patch("api.services.config_service.load_config", side_effect=AssertionError("Personal config read")):
            self.assertEqual(self.a.get(url+"/settings").status_code, 404)
            self.assertEqual(save_settings(self.admin,key,expected_revision=0,**data), 1)
            self.assertEqual(save_settings(self.admin,key,expected_revision=1,**data), 1)
            initial = self.a.get(url+"/settings").json()
            self.assertEqual(initial["office"], office_contract(data["office"]))
            self.assertEqual(initial["treasury"], extract_treasury_rules(data))
            self.assertNotIn("waiter_cleanup", initial["treasury"])
            self.assertNotIn("rsi_long_qty_threshold", initial["office"]["params"])
            data["office"]["params"]["sl_mult"] = 3.6
            data["treasury"]["signal_refresh_seconds"] = 90
            self.assertEqual(save_settings(self.admin,key,expected_revision=1,**data), 2)
            with self.assertRaises(RevisionConflict):
                save_settings(self.admin,key,expected_revision=1,**data)
            self.assertEqual(self.a.get(url+"/settings?revision=1").json(), initial)
            self.assertEqual(self.a.get(url+"/settings?revision=3").status_code, 404)
            current = self.a.get(url+"/settings").json()
            self.assertEqual(current["treasury"]["signal_refresh_seconds"], 90)
            books = self.a.get(url+"/books").json()
            self.assertEqual(books["settings_revision"], 2)
            self.assertEqual(books["office"]["contract"]["sl_mult"], "3.6")
            self.assertEqual(books["treasury"]["bargains"][0]["initial_goal_pct"], "4.75")

    def test_settings_entry_references_are_frozen_and_account_local(self):
        from api.workspace_settings import save_settings
        from psycopg.errors import CheckViolation, ForeignKeyViolation

        key = self.directory.create_account(self.alice).account_id
        data = self.strategy_settings()
        save_settings(self.admin,key,expected_revision=0,**data)
        trade = """
            INSERT INTO books.futures_trades
                (account_id,trade_id,symbol,side,quantity,entry_price,opened_at,leverage,settings_revision)
            VALUES (%s,'entry',%s,'long',0.01,50000,now(),3,1)
        """
        with self.assertRaises(CheckViolation):
            self.admin.execute(trade,(key,"ETHUSDT"))
        self.admin.execute(trade,(key,"BTCUSDT"))
        bargain = """
            INSERT INTO books.spot_swings
                (account_id,swing_id,asset,origin_side,initial_goal_pct,status,opened_at,settings_revision)
            VALUES (%s,'entry','BTC','sell',4.75,'open',now(),1)
        """
        with self.assertRaises(ForeignKeyViolation):
            self.admin.execute(bargain,(self.second.account_id,))
        self.admin.execute(bargain,(key,))
        self.admin.execute("""
            INSERT INTO books.portfolio_transactions VALUES
                (%s,'seed',NULL,NULL,'transfer','BTC','binance',1,now()),
                (%s,'sell','fill','entry','asset','BTC','binance',-0.01,now()),
                (%s,'cash','fill','entry','quote','USDT','binance',500,now())
        """, (key,key,key))
        data["treasury"]["signal_refresh_seconds"] = 120
        save_settings(self.admin,key,expected_revision=1,**data)
        with self.assertRaises(CheckViolation):
            self.admin.execute("UPDATE books.spot_swings SET settings_revision=2 WHERE account_id=%s",(key,))
        result = self.a.get(f"/api/accounts/{key}/books").json()
        self.assertEqual(result["settings_revision"], 2)
        self.assertEqual(result["office"]["positions"][0]["settings_revision"], 1)
        self.assertEqual(result["treasury"]["bargains"][0]["settings_revision"], 1)

    def test_settings_reject_runtime_fields_and_invalid_clauses(self):
        from api.workspace_settings import save_settings
        from psycopg.types.json import Jsonb

        key = self.first.account_id
        for path, value in (
            ("office.live", True), ("office.initial_balance", 100), ("office.api_key", "fixture"),
            ("office.use_full_balance", False), ("office.leverage", True),
            ("office.indicator_inputs.ema", "unknown"), ("office.params.sl_mult", float("nan")),
            ("office.params.rsi_long_qty_threshold", 45), ("office.params.rsi_extreme_short", 120),
            ("treasury.signal_refresh_seconds", 1), ("treasury.signal.password", "fixture"),
            ("treasury.waiter_cleanup", {}), ("treasury.progression.timeout", 10),
        ):
            data = self.strategy_settings()
            obj = data
            *parents, field = path.split(".")
            for parent in parents:
                obj = obj[parent]
            obj[field] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                save_settings(self.admin,key,expected_revision=0,**data)
        url = f"/api/accounts/{key}/settings"
        self.assertEqual(self.a.get(url).status_code, 404)
        data = self.strategy_settings()
        data["office"]["params"]["extra"] = "never-return-this"
        self.admin.execute("""
            INSERT INTO books.strategy_settings(account_id,revision,office,treasury) VALUES (%s,1,%s,%s)
        """, (key,Jsonb(data["office"]),Jsonb(data["treasury"])))
        for endpoint in ("settings","books"):
            response = self.a.get(f"/api/accounts/{key}/{endpoint}")
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json(), {"detail":"Workspace unavailable"})

    def test_settings_account_isolation_immutable_history_and_revocation(self):
        import hashlib
        from api.workspace_settings import save_settings, InvalidSettings
        from psycopg.errors import CheckViolation, InsufficientPrivilege

        extra = self.directory.create_account(self.alice)
        for account, client, seconds in ((self.first,self.a,60),(extra,self.a,90),(self.second,self.b,120)):
            data = self.strategy_settings()
            data["treasury"]["signal_refresh_seconds"] = seconds
            save_settings(self.admin,account.account_id,expected_revision=0,**data)
            url = f"/api/accounts/{account.account_id}/settings"
            self.assertEqual(client.get(url).json()["treasury"]["signal_refresh_seconds"], seconds)
            self.assertEqual(client.post(url,json=data).status_code, 405)
            other = self.b if client is self.a else self.a
            self.assertEqual(other.get(url+"?revision=1").status_code, 404)
        db = self.connect("preview_test")
        with db.transaction():
            db.execute("SELECT set_config('scrooge.session_digest', %s, true)",
                       (hashlib.sha256(self.token_a.encode()).hexdigest(),))
            self.assertCountEqual(db.execute("SELECT account_id::text FROM books.strategy_settings").fetchall(),
                                  [(self.first.account_id,), (extra.account_id,)])
            with self.assertRaises(InsufficientPrivilege), db.transaction():
                db.execute("DELETE FROM books.strategy_settings")
        with self.assertRaises(CheckViolation):
            self.admin.execute("UPDATE books.strategy_settings SET revision=2 WHERE account_id=%s",(extra.account_id,))
        self.directory.revoke_account(self.alice,extra.account_id)
        self.assertEqual(self.a.get(f"/api/accounts/{extra.account_id}/settings").status_code,404)
        with self.assertRaises(InvalidSettings):
            save_settings(self.admin,extra.account_id,expected_revision=1,**data)

    def test_settings_concurrent_writers_keep_both_documents_together(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from api.workspace_settings import save_settings, RevisionConflict

        key = self.first.account_id
        gate = Barrier(2)
        def submit(item):
            db, minutes = item
            data = self.strategy_settings()
            data["office"]["intervals"]["small"] = f"{minutes}m"
            data["treasury"]["signal_refresh_seconds"] = minutes * 60
            gate.wait(timeout=5)
            try:
                return save_settings(db,key,expected_revision=0,**data)
            except RevisionConflict:
                return None
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(submit, [(self.connect("postgres"),n) for n in (1,5)]))
        self.assertCountEqual(results, [1,None])
        saved = self.a.get(f"/api/accounts/{key}/settings").json()
        self.assertIn((saved["office"]["intervals"]["small"],saved["treasury"]["signal_refresh_seconds"]),
                      [("1m",60),("5m",300)])

    def test_cost_basis_matches_personal_bot_through_buy_sell_and_custody_move(self):
        from api.services.portfolio_service import _derive_buckets

        key = self.directory.create_account(self.alice).account_id
        with self.admin.transaction():
            self.admin.execute("""
                INSERT INTO books.portfolio_transactions
                (account_id,transaction_id,execution_id,leg,asset,custody,quantity_delta,executed_at,
                 entry_cost_usdt,destination_custody)
                SELECT %s, id, execution, leg, asset, 'binance', qty, now(), cost, destination
                FROM (VALUES
                    ('initial',NULL,'transfer','BTC',2,200,NULL),
                    ('cash',NULL,'transfer','USDT',500,NULL,NULL),
                    ('buy','e1','asset','BTC',2,NULL,NULL),
                    ('pay','e1','quote','USDT',-300,NULL,NULL),
                    ('fee','e1','fee','USDT',-2,NULL,NULL),
                    ('sell','e2','asset','BTC',-1,NULL,NULL),
                    ('receive','e2','quote','USDT',175,NULL,NULL),
                    ('move',NULL,'transfer','BTC',-1,NULL,'cold_storage')
                ) legs(id,execution,leg,asset,qty,cost,destination)
            """, (key,))
        legacy_rows = [
            {"tx_type": "deposit", "quantity": 2, "price": 100},
            {"tx_type": "buy", "quantity": 2, "price": 150, "fee_asset": "USDT", "fee_amount": 2},
            {"tx_type": "sell", "quantity": 1, "price": 175},
            {"tx_type": "custody_transfer", "quantity": 1, "source_custody": "binance",
             "destination_custody": "cold_storage"},
        ]
        legacy = _derive_buckets([dict(row, asset_symbol="BTC", custody_location="binance")
                                  for row in legacy_rows])
        treasury = self.a.get(f"/api/accounts/{key}/books?limit=1").json()["treasury"]
        self.assertEqual(len(treasury["holdings"]), 3)
        for row in treasury["holdings"]:
            if row["asset"] == "BTC":
                original = legacy["BTC", "USDT", row["custody"]]
                self.assertEqual(Decimal(row["cost_basis"]), Decimal(str(original["cost_basis"])))
                self.assertEqual(Decimal(row["quantity"]), Decimal(str(original["quantity"])))
                self.assertEqual(row["average_cost"], "125.5")
        self.assertEqual(treasury["vault_reserve"]["spendable"], "373")

    def test_partial_buyback_and_frozen_retention_match_personal_rules(self):
        from core.spot_swing import calculate_cash_retention, calculate_sell_origin_committed_quote
        from psycopg.errors import CheckViolation, UniqueViolation

        key = self.first.account_id
        def reserve():
            return self.a.get(f"/api/accounts/{key}/books").json()["treasury"]["vault_reserve"]

        self.admin.execute("INSERT INTO books.spot_cash_policies VALUES (%s, 25)", (key,))
        self.admin.execute("""
            INSERT INTO books.portfolio_transactions VALUES
            (%s, 'partial', 'p1', 's-1', 'asset', 'BTC', 'binance', 0.005, now()),
            (%s, 'pay', 'p1', 's-1', 'quote', 'USDT', 'binance', -200, now()),
            (%s, 'fee', 'p1', 's-1', 'fee', 'USDT', 'binance', -1, now())
        """, (key, key, key))
        self.admin.execute("""
            UPDATE books.spot_swings SET status='partially_closed' WHERE account_id=%s AND swing_id='s-1'
        """, (key,))
        remaining = calculate_sell_origin_committed_quote(
            {"origin_side": "sell"}, {"status": "partially_closed", "opening_quote_quantity": 500,
                                       "closing_quote_quantity": 200, "fees_by_asset": {"USDT": 1}})
        self.assertEqual(Decimal(reserve()["committed"]), 2000 + Decimal(str(remaining)))
        self.assertEqual(reserve()["spendable"], "0")
        settle = """
            INSERT INTO books.spot_cash_events
                (account_id, reference_id, kind, applied_at, swing_id, objective, realized_cash_usdt,
                 realized_pnl_usdt, retention_pct)
            VALUES (%s, %s, 'settlement', now(), 's-1', 'accumulate_cash', 99, 99, 25)
        """
        with self.assertRaises(CheckViolation):
            self.admin.execute(settle, (key, "early"))
        self.admin.execute("""
            INSERT INTO books.portfolio_transactions VALUES
            (%s, 'final', 'p2', 's-1', 'asset', 'BTC', 'binance', 0.005, now()),
            (%s, 'final-pay', 'p2', 's-1', 'quote', 'USDT', 'binance', -200, now())
        """, (key, key))
        self.admin.execute("""
            UPDATE books.spot_swings SET status='closed', closed_at=now() WHERE account_id=%s AND swing_id='s-1'
        """, (key,))
        self.admin.execute(settle, (key, "closed"))
        with self.assertRaises(UniqueViolation):
            self.admin.execute(settle, (key, "retry"))
        self.admin.execute("UPDATE books.spot_cash_policies SET retention_pct=80 WHERE account_id=%s", (key,))
        expected = calculate_cash_retention({"trading_objective": "accumulate_cash"},
                                            {"status": "closed", "realized_cash_gain_quote": 99,
                                             "realized_pnl_quote": 99}, retention_pct=25)
        self.assertEqual(reserve(), {
            "total": "2099", "committed": "2000", "available": "99", "retention_pct": "80",
            "accrued": str(expected["retained_quote"]), "retained": "24.75", "spendable": "74.25",
        })
        self.admin.execute("""
            INSERT INTO books.spot_cash_events(account_id,reference_id,kind,applied_at,manual_delta)
            VALUES (%s,'lock','manual_lock',now(),100), (%s,'use','release',now(),-5)
        """, (key, key))
        self.assertEqual(reserve()["retained"], "99")
        self.assertEqual(reserve()["spendable"], "0")
        other = self.b.get(f"/api/accounts/{self.second.account_id}/books").json()["treasury"]
        self.assertEqual(other["vault_reserve"]["retained"], "0")
        self.assertEqual(other["vault_reserve"]["retention_pct"], "40")

    def test_cash_events_are_isolated_and_only_profitable_cash_bargains_accrue(self):
        import hashlib
        from psycopg.errors import CheckViolation, InsufficientPrivilege

        for account in (self.first, self.second):
            key = account.account_id
            self.admin.execute("INSERT INTO books.spot_cash_policies(account_id) VALUES (%s)", (key,))
            self.admin.execute("""
                UPDATE books.spot_swings SET status='closed', closed_at=now()
                WHERE account_id=%s AND swing_id IN ('s-1','s-2','s-3')
            """, (key,))
            self.admin.execute("""
                INSERT INTO books.spot_cash_events
                    (account_id,reference_id,kind,applied_at,swing_id,objective,realized_cash_usdt,
                     realized_pnl_usdt,retention_pct)
                VALUES (%s,'one','settlement',now(),'s-1','accumulate_asset',10,10,40),
                       (%s,'two','settlement',now(),'s-2','accumulate_cash',10,-1,40),
                       (%s,'three','settlement',now(),'s-3','accumulate_cash',-1,10,40)
            """, (key, key, key))
        with self.assertRaises(CheckViolation):
            self.admin.execute("UPDATE books.spot_cash_events SET retention_pct=90 WHERE account_id=%s",
                               (self.first.account_id,))
        db = self.connect("preview_test")
        with db.transaction():
            db.execute("SELECT set_config('scrooge.session_digest', %s, true)",
                       (hashlib.sha256(self.token_a.encode()).hexdigest(),))
            self.assertEqual(db.execute("SELECT account_id::text FROM books.spot_cash_policies").fetchall(),
                             [(self.first.account_id,)])
            self.assertEqual(db.execute("SELECT count(*), sum(retained_delta) FROM books.spot_cash_events").fetchone(),
                             (3, 0))
        with self.assertRaises(InsufficientPrivilege):
            db.execute("DELETE FROM books.spot_cash_events")

    def test_unknown_deposit_basis_and_invalid_inventory(self):
        key = self.first.account_id
        url = f"/api/accounts/{key}/books"
        self.assertIsNone(self.a.get(url).json()["treasury"]["holdings"][0]["cost_basis"])
        self.admin.execute("""
            INSERT INTO books.portfolio_transactions VALUES
            (%s, 'overdraw', NULL, NULL, 'transfer', 'BTC', 'binance', -3, now())
        """, (key,))
        response = self.a.get(url)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "Workspace unavailable"})
        self.assertEqual(self.b.get(f"/api/accounts/{self.second.account_id}/books").status_code, 200)

    def target_account(self, owner, target=100):
        key = self.directory.create_account(owner).account_id
        self.admin.execute("""
            INSERT INTO books.spot_policies VALUES (%s, 'NEAR', %s, 80, 'accumulate_asset')
        """, (key, target))
        self.admin.execute("""
            INSERT INTO books.portfolio_transactions
                (account_id,transaction_id,leg,asset,custody,quantity_delta,executed_at,entry_cost_usdt)
            VALUES (%s,'seed','transfer','NEAR','binance',100,now(),200),
                   (%s,'fund','transfer','USDT','binance',100,now(),100)
        """, (key, key))
        self.admin.execute("""
            INSERT INTO books.spot_target_events
                (account_id,asset,event_id,applied_at,kind,previous_target,next_target,transaction_id)
            VALUES (%s,'NEAR','initial',now(),'manual',0,100,'seed')
        """, (key,))
        return key

    def target_bargain(self, key, name, bought, spent, previous, following):
        with self.admin.transaction():
            self.admin.execute("""
                INSERT INTO books.spot_swings VALUES
                (%s,%s,'NEAR','sell',5,'closed',now(),now())
            """, (key, name))
            self.admin.execute("""
                INSERT INTO books.portfolio_transactions
                    (account_id,transaction_id,execution_id,swing_id,leg,asset,custody,quantity_delta,executed_at)
                SELECT %s, %s::text || id, %s::text || fill, %s, leg, asset, 'binance', qty, now()
                FROM (VALUES ('a','sell','asset','NEAR',-10), ('b','sell','quote','USDT',100),
                             ('c','buy','asset','NEAR',%s::numeric), ('d','buy','quote','USDT',%s::numeric))
                    legs(id,fill,leg,asset,qty)
            """, (key, name, name, name, bought, -spent))
            self.admin.execute("""
                INSERT INTO books.spot_cash_events
                    (account_id,reference_id,kind,applied_at,swing_id,objective,realized_cash_usdt,
                     realized_pnl_usdt,retention_pct)
                VALUES (%s,%s,'settlement',now(),%s,'accumulate_asset',%s,%s,40)
            """, (key, name, name, 100 - spent, 100 - spent + (bought - 10) * spent / bought))
            self.admin.execute("""
                INSERT INTO books.spot_target_events
                    (account_id,asset,event_id,applied_at,kind,previous_target,next_target,
                     swing_id,strategy_sell,closing_price)
                VALUES (%s,'NEAR',%s,now(),'settlement',%s,%s,%s,true,%s)
            """, (key, name, previous, following, name, Decimal(spent) / bought))

    def test_target_recovery_precedes_growth_and_matches_personal_replay(self):
        from core.spot_buyback import inventory_settlement
        from core.spot_effective_cost import replay_treasury_target_costs

        key = self.target_account(self.alice, 101)
        self.target_bargain(key, "loss", 8, 96, 100, 100)
        self.target_bargain(key, "gain", 11, 99, 100, 100)
        self.admin.execute("""
            INSERT INTO books.portfolio_transactions VALUES
                (%s,'add','f',NULL,'asset','NEAR','binance',2,now()),
                (%s,'spend','f',NULL,'quote','USDT','binance',-20,now())
        """, (key, key))
        self.admin.execute("""
            INSERT INTO books.spot_target_events
                (account_id,asset,event_id,applied_at,kind,previous_target,next_target,transaction_id)
            VALUES (%s,'NEAR','step',now(),'accumulation',100,101,'add')
        """, (key,))
        policy = self.a.get(f"/api/accounts/{key}/books?limit=1").json()["treasury"]["policies"][0]
        gap, _, _ = inventory_settlement(0, -2)
        gap, trade, _ = inventory_settlement(gap, 1)
        gap, accumulation, growth = inventory_settlement(gap, 2)
        self.assertEqual(Decimal(policy["target_quantity"]), 100 + growth)
        self.assertEqual(policy["inventory_recovery"], {
            "gap": str(int(gap)), "trades": str(int(trade)), "accumulation": str(int(accumulation)),
        })
        inputs = (
            [dict(transaction_id="seed", asset_symbol="NEAR", tx_type="deposit", quantity=100,
                  price=2, executed_at_ms=1)],
            [dict(swing_id=name, asset_symbol="NEAR", trading_objective="accumulate_asset", closed_at_ms=i)
             for i, name in enumerate(("loss", "gain"), 2)],
            {"loss": dict(status="closed", realized_net_asset_change=-2, realized_cash_gain_quote=4,
                          weighted_closing_price=12),
             "gain": dict(status="closed", realized_net_asset_change=1, realized_cash_gain_quote=1,
                          weighted_closing_price=9)},
            [dict(asset_symbol="NEAR", applied_at_ms=4, previous_target_quantity=100,
                  next_target_quantity=101, deployed_quote_quantity=20)],
        )
        # The single-owner writer omits a ratchet when all acquired units repair
        # a gap. Its replay then treats that unit as growth until the next event.
        legacy = replay_treasury_target_costs(*inputs, {"manual": [], "policies": [], "swings": []})
        self.assertAlmostEqual(legacy["NEAR", "USDT"], (219 / 101 * 100 + 20) / 101)
        expected = replay_treasury_target_costs(*inputs, {
            "manual": [], "policies": [],
            "swings": [dict(swing_id="gain", previous_target_quantity=100, next_target_quantity=100)],
        })
        self.assertAlmostEqual(float(policy["effective_entry_cost"]), expected["NEAR", "USDT"])
        self.assertEqual(policy["effective_cost_basis"], "239")

    def test_only_surplus_asset_gain_changes_target_and_missing_history_is_unknown(self):
        key = self.target_account(self.alice, 103)
        self.target_bargain(key, "loss", 8, 96, 100, 100)
        self.target_bargain(key, "gain", 15, 90, 100, 103)
        policy = self.a.get(f"/api/accounts/{key}/books").json()["treasury"]["policies"][0]
        self.assertEqual(policy["inventory_recovery"], {"gap": "0", "trades": "2", "accumulation": "0"})
        self.assertEqual(policy["effective_cost_basis"], "210")
        self.admin.execute("""
            UPDATE books.spot_swings SET status='closed', closed_at=now()
            WHERE account_id=%s AND swing_id='s-1'
        """, (self.first.account_id,))
        self.admin.execute("""
            INSERT INTO books.spot_target_events
                (account_id,asset,event_id,applied_at,kind,previous_target,next_target)
            VALUES (%s,'BTC','edit',now(),'policy',0,5)
        """, (self.first.account_id,))
        unknown = self.a.get(f"/api/accounts/{self.first.account_id}/books").json()["treasury"]["policies"][0]
        self.assertIsNone(unknown["inventory_recovery"])
        self.assertIsNone(unknown["effective_entry_cost"])

    def test_target_policy_adjustment_and_manual_sell_preserve_unit_cost(self):
        key = self.target_account(self.alice, 70)
        self.admin.execute("""
            INSERT INTO books.portfolio_transactions VALUES
                (%s,'sell','f',NULL,'asset','NEAR','binance',-10,now()),
                (%s,'cash','f',NULL,'quote','USDT','binance',30,now())
        """, (key, key))
        self.admin.execute("""
            INSERT INTO books.spot_target_events
                (account_id,asset,event_id,applied_at,kind,previous_target,next_target,transaction_id)
            VALUES (%s,'NEAR','edit',now(),'policy',100,80,NULL),
                   (%s,'NEAR','sale',now(),'manual',80,70,'sell')
        """, (key, key))
        treasury = self.a.get(f"/api/accounts/{key}/books").json()["treasury"]
        self.assertEqual(treasury["policies"][0]["effective_entry_cost"], "2")
        self.assertEqual(treasury["policies"][0]["effective_cost_basis"], "140")
        self.assertEqual(treasury["holdings"][0]["cost_basis"], "180")

    def test_target_events_are_isolated_immutable_and_reject_double_counting(self):
        import hashlib
        from psycopg.errors import CheckViolation, UniqueViolation

        key = self.target_account(self.alice)
        other = self.target_account(self.bob)
        self.target_bargain(key, "loss", 8, 96, 100, 100)
        self.target_bargain(other, "loss", 10, 96, 100, 100)
        db = self.connect("preview_test")
        with db.transaction():
            db.execute("SELECT set_config('scrooge.session_digest', %s, true)",
                       (hashlib.sha256(self.token_a.encode()).hexdigest(),))
            self.assertEqual(db.execute("SELECT DISTINCT account_id::text FROM books.spot_target_events").fetchall(),
                             [(key,)])
        for client, account, expected_gap in ((self.a, key, "2"), (self.b, other, "0")):
            policy = client.get(f"/api/accounts/{account}/books").json()["treasury"]["policies"][0]
            self.assertEqual(policy["inventory_recovery"]["gap"], expected_gap)
        with self.assertRaises(UniqueViolation):
            self.admin.execute("""
                INSERT INTO books.spot_target_events
                    (account_id,asset,event_id,applied_at,kind,previous_target,next_target,transaction_id)
                VALUES (%s,'NEAR','duplicate',now(),'manual',100,200,'seed')
            """, (key,))
        with self.assertRaises(CheckViolation):
            self.admin.execute("DELETE FROM books.spot_target_events WHERE account_id=%s", (key,))
        self.target_bargain(key, "bad", 11, 99, 100, 101)
        self.assertEqual(self.a.get(f"/api/accounts/{key}/books").status_code, 503)
        self.assertEqual(self.b.get(f"/api/accounts/{other}/books").status_code, 200)

    def recovery_account(self, owner, *, short=False):
        from api.workspace_settings import save_settings
        from core.futures_recovery import remember_request

        account = self.directory.create_account(owner)
        key = account.account_id
        save_settings(self.admin,key,expected_revision=0,**self.strategy_settings())
        flat = self.position_snapshot("0",1,openOrders=[],openAlgoOrders=[],dualSidePosition=False,leverage=3)
        entry = dict(side="short" if short else "long",sl="52000.13" if short else "48000.13",
                     tp=47000 if short else 53000,liq_price=65000 if short else 35000)
        remember_request(self.admin,key,"position","open",snapshot=flat,quantity=".03",entry=entry)
        return account

    def entry_evidence(self, short=False):
        side = "SELL" if short else "BUY"
        order = dict(symbol="BTCUSDT",positionSide="BOTH",side=side,type="MARKET",reduceOnly=False,
                     clientOrderId="open",orderId=100,origQty=".03",executedQty=".03",status="FILLED")
        first = self.exit_fill(1,side=side,orderId=100,price="49998",realizedPnl="0")
        second = self.exit_fill(2,side=side,orderId=100,price="50001",realizedPnl="0",qty=".02",commission=".4")
        snapshot = self.position_snapshot("-.03" if short else ".03",21,
                                          liquidationPrice="65000" if short else "35000")
        return dict(order=order,window=[first,second],snapshot=snapshot)

    def test_pending_entry_restart_rejects_ambiguous_or_incomplete_evidence(self):
        from concurrent.futures import ThreadPoolExecutor
        from core.futures_recovery import recover_request, remember_request
        from core.futures_reconciliation import UnreconciledTrade

        key = self.recovery_account(self.alice).account_id
        url = f"/api/accounts/{key}/books"
        evidence = self.entry_evidence()
        order = evidence["order"]
        before = self.a.get(url).json()["office"]
        self.assertEqual(before["guard"]["issues"],["pending_entry"])
        self.assertFalse(before["guard"]["live_execution_enabled"])
        self.assertNotIn("client_id",before["guard"]["pending"])
        self.assertFalse(recover_request(self.admin,key,"open",order=dict(order,status="NEW",executedQty="0"),
                                         window=[],snapshot=self.position_snapshot("0",2)))
        before = self.a.get(url).json()["office"]
        with self.assertRaises(UnreconciledTrade):
            remember_request(self.admin,key,"other","retry",snapshot=evidence["snapshot"],quantity=".03",entry={})
        for invalid in (dict(order=dict(order,orderId=101)),dict(order=dict(order,clientOrderId="foreign")),
                        dict(window=evidence["window"][:1]),
                        dict(order=dict(order,side="SELL")),dict(snapshot=dict(evidence["snapshot"],positionAmt="0")),
                        dict(window=[evidence["window"][0]]*2),dict(order=dict(order,reduceOnly=True))):
            with self.assertRaises(UnreconciledTrade):
                recover_request(self.admin,key,"open",**dict(evidence,**invalid))
        self.assertEqual(self.a.get(url).json()["office"],before)
        def replay(db):
            return recover_request(db,key,"open",**evidence)
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(pool.map(replay,[self.connect("postgres"),self.connect("postgres")]),[True,False])
        office = self.a.get(url).json()["office"]
        position, = office["positions"]
        self.assertEqual((position["entry_price"],position["entry_fee_usdt"]),("50000","0.6"))
        self.assertEqual(position["management"]["sl"],"48000.13")
        self.assertEqual(office["guard"]["issues"],["position_open","stop_unconfirmed"])

    def test_partial_entry_watermark_and_external_close_guard(self):
        from core.futures_recovery import recover_request, remember_request
        from core.futures_reconciliation import UnreconciledTrade, reconcile_exits

        key = self.recovery_account(self.alice).account_id
        evidence = self.entry_evidence()
        first = evidence["window"][0]
        snapshot = self.position_snapshot(".01",11,entryPrice="49998")
        order = dict(evidence["order"],status="PARTIALLY_FILLED",executedQty=".01")
        self.assertFalse(recover_request(self.admin,key,"open",order=order,window=[first],snapshot=snapshot))
        flat = self.position_snapshot("0",40,openOrders=[],openAlgoOrders=[],dualSidePosition=False,leverage=3)
        with self.connect("postgres") as db:
            with self.assertRaises(UnreconciledTrade):
                recover_request(db,key,"open",order=dict(order,status="CANCELED",executedQty="0"),
                                window=[],snapshot=flat)
            self.assertTrue(recover_request(db,key,"open",order=dict(order,status="EXPIRED"),
                                            window=[first],snapshot=snapshot))
        reconcile_exits(self.admin,key,"position",[first,self.exit_fill(2)],snapshot=flat,reason="external_close")
        guard = self.a.get(f"/api/accounts/{key}/books").json()["office"]["guard"]
        self.assertEqual(guard["issues"],["external_exit_review"])
        with self.assertRaises(UnreconciledTrade):
            remember_request(self.admin,key,"second","retry",snapshot=flat,quantity=".01",
                             entry=dict(side="long",sl=48000,tp=53000,liq_price=35000))

    def test_zero_fill_rejection_and_revocation_do_not_create_position(self):
        from core.futures_recovery import recover_request
        from core.futures_reconciliation import UnreconciledTrade

        first = self.recovery_account(self.alice)
        second = self.recovery_account(self.bob)
        evidence = self.entry_evidence()
        evidence.update(order=dict(evidence["order"],status="REJECTED",executedQty="0"),window=[])
        with self.assertRaises(UnreconciledTrade):
            recover_request(self.admin,first.account_id,"open",**evidence)
        evidence["snapshot"]["positionAmt"] = "0"
        self.assertTrue(recover_request(self.admin,first.account_id,"open",**evidence))
        office = self.a.get(f"/api/accounts/{first.account_id}/books").json()["office"]
        self.assertEqual(office["positions"],[])
        self.assertEqual(office["guard"]["issues"],[])
        self.directory.revoke_account(self.bob,second.account_id)
        with self.assertRaises(UnreconciledTrade):
            recover_request(self.admin,second.account_id,"open",**evidence)
        self.assertEqual(self.b.get(f"/api/accounts/{second.account_id}/books").status_code,404)

    def test_emergency_stop_recovery_and_tenant_boundary(self):
        import hashlib
        from core.futures_recovery import recover_request, remember_stop, verify_stop
        from psycopg.errors import InsufficientPrivilege

        for owner,client,short,trigger in ((self.alice,self.a,False,"48000.2"),(self.bob,self.b,True,"52000")):
            key = self.recovery_account(owner,short=short).account_id
            if not short:
                alice_key = key
            evidence = self.entry_evidence(short)
            recover_request(self.admin,key,"open",**evidence)
            for result in (True,False):
                self.assertEqual(remember_stop(self.admin,key,"position",tick_size=".2",
                                               snapshot=evidence["snapshot"]),result)
            info = dict(clientAlgoId="sgposition",symbol="BTCUSDT",side="BUY" if short else "SELL",
                        positionSide="BOTH",orderType="STOP_MARKET",workingType="MARK_PRICE",
                        reduceOnly=True,triggerPrice=trigger,quantity=".03",algoStatus="NEW")
            url = f"/api/accounts/{key}/books"
            for i,bad in enumerate((None,dict(info,reduceOnly=False),dict(info,quantity=".02"),
                                    dict(info,triggerPrice="49000"),dict(info,clientAlgoId="foreign"),
                                    dict(info,workingType="CONTRACT_PRICE"))):
                self.assertFalse(verify_stop(self.admin,key,"position",info=bad,at_ms=1700000022000+i))
                self.assertIn("stop_unconfirmed",client.get(url).json()["office"]["guard"]["issues"])
            with self.connect("postgres") as db:
                self.assertTrue(verify_stop(db,key,"position",info=info,at_ms=1700000023000))
            guard = client.get(url).json()["office"]["guard"]
            self.assertEqual(guard["issues"],["position_open"])
            self.assertEqual(guard["stops"][0]["trigger_price"],trigger)
            self.assertFalse(verify_stop(self.admin,key,"position",info=None,at_ms=1700000024000))
            self.assertIn("stop_unconfirmed",client.get(url).json()["office"]["guard"]["issues"])
        db = self.connect("preview_test")
        with db.transaction():
            db.execute("SELECT set_config('scrooge.session_digest', %s, true)",
                       (hashlib.sha256(self.token_a.encode()).hexdigest(),))
            for table in ("futures_requests","futures_stops"):
                self.assertEqual(db.execute(f"SELECT account_id::text FROM books.{table}").fetchall(),[(alice_key,)])
                with self.assertRaises(InsufficientPrivilege),db.transaction():
                    db.execute(f"DELETE FROM books.{table}")

    def test_exit_recovery_partial_stop_cleanup_and_personal_economic_parity(self):
        from unittest.mock import patch
        from bot import futures
        from core.futures_recovery import recover_request, remember_request, remember_stop, verify_stop
        from core.futures_reconciliation import UnreconciledTrade, reconcile_exits

        key = self.recovery_account(self.alice).account_id
        evidence = self.entry_evidence()
        recover_request(self.admin,key,"open",**evidence)
        snapshot = evidence["snapshot"]
        remember_stop(self.admin,key,"position",tick_size=".2",snapshot=snapshot)
        stop = dict(clientAlgoId="sgposition",symbol="BTCUSDT",side="SELL",positionSide="BOTH",
                    orderType="STOP_MARKET",workingType="MARK_PRICE",reduceOnly=True,
                    triggerPrice="48000.2",quantity=".03",algoStatus="NEW")
        verify_stop(self.admin,key,"position",info=stop,at_ms=1700000022000)
        url = f"/api/accounts/{key}/books"
        window = [evidence["window"][-1]]
        for i,amount,remaining in ((3,".01",".02"),(4,".02","0")):
            ref = "close"+str(i)
            snapshot = dict(snapshot,time=1700000000000+i*10000-1000)
            remember_request(self.admin,key,"position",ref,quantity=snapshot["positionAmt"],
                             snapshot=snapshot,order_id=100+i)
            order = dict(evidence["order"],clientOrderId=ref,side="SELL",reduceOnly=True,orderId=100+i,
                         origQty=snapshot["positionAmt"],executedQty=amount,status="EXPIRED" if i==3 else "FILLED")
            window.append(self.exit_fill(i,qty=amount,price="51000" if i==3 else "49000",
                                         realizedPnl="10" if i==3 else "-20"))
            snapshot = self.position_snapshot(remaining,i*10+1)
            with self.assertRaises(UnreconciledTrade):
                reconcile_exits(self.admin,key,"position",window,snapshot=snapshot,reason="external_close")
            with self.assertRaises(UnreconciledTrade):
                recover_request(self.admin,key,ref,order=dict(order,reduceOnly=False),window=window,snapshot=snapshot)
            with self.connect("postgres") as db:
                self.assertTrue(recover_request(db,key,ref,order=order,window=window,snapshot=snapshot))
                self.assertFalse(recover_request(db,key,ref,order=order,window=window,snapshot=snapshot))
            if i==3:
                guard = self.a.get(url).json()["office"]["guard"]
                self.assertIn("stop_unconfirmed",guard["issues"])
                self.assertFalse(verify_stop(self.admin,key,"position",info=stop,at_ms=1700000032000))
                self.assertTrue(verify_stop(self.admin,key,"position",info=dict(stop,quantity=".02"),
                                            at_ms=1700000033000))
        result = self.a.get(url).json()["office"]
        self.assertIn("stop_cleanup_required",result["guard"]["issues"])
        self.assertFalse(verify_stop(self.admin,key,"position",info=stop,at_ms=1700000042000))
        self.assertTrue(verify_stop(self.admin,key,"position",info=dict(stop,algoStatus="CANCELED"),at_ms=1700000043000))
        self.assertEqual(self.a.get(url).json()["office"]["guard"]["issues"],[])
        trade, = result["history"]
        # Run the original settlement routine with its venue and persistence boundaries replaced.
        personal = dict(symbol="BTCUSDT",side="long",entry="50000",leverage=3,entry_fee_paid="0.6")
        with patch.object(futures,"_emergency_stop",return_value=None),patch.object(futures,"_commit") as commit, \
                patch.object(futures.trade,"_get_client") as client:
            client.return_value.futures_get_order.side_effect = [
                dict(symbol="BTCUSDT",orderId=r["orderId"],status="FILLED",executedQty=r["qty"],clientOrderId="test")
                for r in window[1:]]
            futures._settle({},personal,window[1:],None)
        original = commit.call_args.kwargs["history"]
        for field,legacy in (("quantity","size"),("exit_price","exit"),("entry_fee_usdt","entry_fee"),
                             ("exit_fee_usdt","exit_fee"),("realized_pnl_usdt","gross_pnl"),
                             ("net_pnl_usdt","net_pnl"),("margin_used","margin_used"),("roi_pct","roi_pct")):
            self.assertAlmostEqual(float(trade[field]),original[legacy])

    def futures_account(self, owner, side="long"):
        key = self.directory.create_account(owner).account_id
        self.admin.execute("""
            INSERT INTO books.futures_trades
                (account_id,trade_id,symbol,side,quantity,entry_price,opened_at,leverage,entry_fee_usdt,
                 entry_order_id,entry_last_fill)
            VALUES (%s,'position','BTCUSDT',%s,0.03,50000,to_timestamp(1700000000),3,0.6,100,0)
        """, (key, side))
        return key

    @staticmethod
    def opening_fill(side="BUY"):
        return dict(id=0,orderId=100,symbol="BTCUSDT",positionSide="BOTH",side=side,realizedPnl="0")

    @staticmethod
    def exit_fill(number=1, **changes):
        row = dict(id=number, orderId=100+number, symbol="BTCUSDT", positionSide="BOTH",
                   time=1700000000000+number*10000, side="SELL", qty="0.01", price="51000",
                   realizedPnl="10", commissionAsset="USDT", commission="0.2")
        return dict(row, **changes)

    @staticmethod
    def position_snapshot(size, at=15, **changes):
        return dict(dict(symbol="BTCUSDT", positionSide="BOTH", entryPrice="50000",
                         time=1700000000000+at*1000, positionAmt=size, markPrice="51500"), **changes)

    @staticmethod
    def management_decision(position):
        from types import SimpleNamespace
        from core.engine import build_position_metrics, resolve_management_decision

        tick = SimpleNamespace(price=float(position["mark_price"]), atr=200, rsi=50)
        config = SimpleNamespace(runtime_mode="backtest", trail_atr_mult=1.5,
                                 rsi_extreme_long=90, rsi_extreme_short=10,
                                 rsi_long_tp_threshold=60, rsi_short_tp_threshold=40,
                                 rsi_long_close_threshold=65, rsi_short_close_threshold=35)
        metrics = build_position_metrics(position,tick,leverage=position["leverage"],fee_rate=.0004)
        return resolve_management_decision(position,tick,config=config,metrics=metrics)

    def test_management_long_short_resume_preserves_trailing_and_exit_signal(self):
        from core.futures_management import initialize_management, restore_management, save_decision
        from core.futures_reconciliation import UnreconciledTrade

        for side, direction in (("long",1),("short",-1)):
            key = self.futures_account(self.alice,side)
            url = f"/api/accounts/{key}/books"
            initialize_management(self.admin,key,"position",sl=50000-direction*2000,
                                  tp=50000+direction*1000,liq_price=50000-direction*15000)
            anchor = self.opening_fill("BUY" if direction==1 else "SELL")
            window = [anchor]
            for at, move in ((2,500),(3,1500),(15,3000),(16,2000)):
                if at==15:
                    window.append(self.exit_fill(side="SELL" if direction==1 else "BUY"))
                size = Decimal("0.02" if at>=15 else "0.03")*direction
                snapshot = self.position_snapshot(str(size),at,markPrice=str(50000+direction*move))
                with self.connect("postgres") as db:
                    recovered = restore_management(db,key,"position",window,snapshot=snapshot,reason="external_close")
                    self.assertEqual(recovered["size"],abs(size))
                    if at==15:
                        self.assertTrue(recovered["trail_active"])
                        self.assertEqual(recovered["trail_price"],50000+direction*1200)
                    decision = self.management_decision(recovered)
                    save_decision(db,key,"position",restored=recovered,decision=decision)
            state = self.a.get(url).json()["office"]["positions"][0]["management"]
            self.assertEqual(state["revision"],5)
            self.assertEqual(state["trail_max" if direction==1 else "trail_min"],str(50000+direction*3000))
            self.assertEqual(state["tp"],str(50000+direction*2700))
            self.assertEqual(state["exit_signal"],"take_profit")
            pending = restore_management(self.admin,key,"position",window,
                snapshot=self.position_snapshot(str(size),17),reason="external_close")
            with self.assertRaises(UnreconciledTrade):
                save_decision(self.admin,key,"position",restored=pending,decision=None)
            window.append(self.exit_fill(2,side="SELL" if direction==1 else "BUY",qty=".02"))
            self.assertIsNone(restore_management(self.admin,key,"position",window,
                snapshot=self.position_snapshot("0",21),reason="take_profit"))
            office = self.a.get(url).json()["office"]
            self.assertEqual(office["positions"],[])
            self.assertEqual(office["history"][0]["management"],state)

    def test_management_rejects_stale_snapshots_and_parallel_decisions(self):
        from concurrent.futures import ThreadPoolExecutor
        from core.futures_management import initialize_management, restore_management, save_decision
        from core.futures_reconciliation import UnreconciledTrade
        from psycopg.errors import CheckViolation

        key = self.futures_account(self.alice)
        def resume(at, **kwargs):
            return restore_management(self.admin,key,"position",[self.opening_fill()],
                snapshot=self.position_snapshot(".03",at,**kwargs),reason="external_close")
        with self.assertRaises(UnreconciledTrade):
            resume(1)
        with self.assertRaises(CheckViolation):
            initialize_management(self.admin,key,"position",sl=51000,tp=53000,liq_price=35000)
        initialize_management(self.admin,key,"position",sl=48000,tp=51000,liq_price=35000)
        first = resume(2)
        current = resume(3)
        with self.assertRaises(UnreconciledTrade):
            save_decision(self.admin,key,"position",restored=first,decision=self.management_decision(first))
        with self.assertRaises(UnreconciledTrade):
            resume(4,markPrice=None)
        decision = self.management_decision(current)
        def post(db):
            try:
                save_decision(db,key,"position",restored=current,decision=decision)
                return True
            except UnreconciledTrade:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(pool.map(post,[self.connect("postgres"),self.connect("postgres")]),[True,False])
        with self.assertRaises(UnreconciledTrade):
            resume(3)
        restored = resume(5)
        self.assertEqual(restored["revision"],2)
        self.assertEqual(restored["trail_max"],51500)

    def test_management_isolation_and_stop_loss_does_not_create_fill(self):
        import hashlib
        from core.futures_management import initialize_management, restore_management, save_decision
        from core.futures_reconciliation import UnreconciledTrade
        from psycopg.errors import InsufficientPrivilege

        a,b = self.futures_account(self.alice),self.futures_account(self.bob)
        for key,sl in ((a,49000),(b,47000)):
            initialize_management(self.admin,key,"position",sl=sl,tp=52000,liq_price=35000)
        restored = restore_management(self.admin,a,"position",[self.opening_fill()],
            snapshot=self.position_snapshot(".03",1,markPrice="48000"),reason="external_close")
        decision = self.management_decision(restored)
        with self.assertRaises(UnreconciledTrade):
            save_decision(self.admin,b,"position",restored=restored,decision=decision)
        save_decision(self.admin,a,"position",restored=restored,decision=decision)
        for client,key,signal in ((self.a,a,"stop_loss"),(self.b,b,None)):
            office = client.get(f"/api/accounts/{key}/books").json()["office"]
            self.assertEqual(office["positions"][0]["management"]["exit_signal"],signal)
            self.assertEqual(office["positions"][0]["reductions"],[])
            self.assertEqual(office["history"],[])
        db = self.connect("preview_test")
        with db.transaction():
            db.execute("SELECT set_config('scrooge.session_digest', %s, true)",
                       (hashlib.sha256(self.token_a.encode()).hexdigest(),))
            self.assertEqual(db.execute("SELECT account_id::text FROM books.futures_management").fetchall(),[(a,)])
            with self.assertRaises(InsufficientPrivilege),db.transaction():
                db.execute("DELETE FROM books.futures_management")

    def test_futures_partial_then_full_close_with_fees_and_signed_funding(self):
        from api.services.state_service import _compute_live_unrealized_pnl
        from core.futures_reconciliation import reconcile_exits

        key = self.futures_account(self.alice)
        url = f"/api/accounts/{key}/books"
        self.assertIsNone(self.a.get(url).json()["office"]["positions"][0]["floating_pnl_usdt"])
        first = self.exit_fill()
        partial = self.position_snapshot("0.02")
        with self.a.websocket_connect("/ws/workspace") as ws:
            def open_count():
                return next(r["office"]["open_trades"] for r in ws.receive_json()["accounts"]
                            if r["account_id"] == key)
            self.assertEqual(open_count(), 1)
            for expected in (1, 0):
                self.assertEqual(reconcile_exits(self.admin, key, "position", [self.opening_fill(), first],
                                                snapshot=partial, reason="external_close"), expected)
            office = self.a.get(url).json()["office"]
            self.assertEqual(office["statistics"]["closed_trades"], 0)
            position, = office["positions"]
            self.assertEqual((position["initial_quantity"], position["quantity"]), ("0.03", "0.02"))
            self.assertEqual(position["realized_pnl_usdt"], "10")
            self.assertEqual(len(position["reductions"]), 1)
            self.assertEqual(Decimal(position["floating_pnl_usdt"]), _compute_live_unrealized_pnl(
                side="long", size=.02, entry=50000, mark_price=51500))
            self.assertEqual(position["margin_used"], "333.333333333333333333")
            ws.send_text("refresh")
            self.assertEqual(open_count(), 1)
            second = self.exit_fill(2, qty="0.02", price="49000", realizedPnl="-20", commission="0.4")
            for expected in (1, 0):
                self.assertEqual(reconcile_exits(self.admin, key, "position", [self.opening_fill(), first, second],
                                                snapshot=self.position_snapshot("0",25), reason="adl"), expected)
            ws.send_text("refresh")
            self.assertEqual(open_count(), 0)
        self.assertIsNone(self.a.get(url).json()["office"]["history"][0]["funding_usdt"])
        self.admin.execute("""
            INSERT INTO books.futures_funding VALUES
                (%s,'position','paid',to_timestamp(1700000005),-1.2),
                (%s,'position','earned',to_timestamp(1700000015),0.3)
        """, (key, key))
        office = self.a.get(url).json()["office"]
        trade, = office["history"]
        self.assertEqual(office["positions"], [])
        self.assertEqual([r["remaining"] for r in trade["reductions"]], ["0.02","0"])
        self.assertEqual((trade["exit_reason"], trade["exit_price"]), ("adl","49666.666666666666666667"))
        self.assertEqual((trade["realized_pnl_usdt"], trade["net_pnl_usdt"]), ("-10","-11.2"))
        self.assertEqual((trade["margin_used"], trade["roi_pct"]), ("500","-2.24"))
        self.assertEqual((trade["funding_usdt"], trade["net_with_funding_usdt"]), ("-0.9","-12.1"))
        self.assertEqual(office["statistics"]["net_pnl_usdt"], "-11.2")
        self.assertEqual(self.a.get(url+"?offset=1").json()["office"]["statistics"], office["statistics"])

    def test_futures_mismatched_evidence_and_stale_marks_leave_trade_untouched(self):
        from core.futures_reconciliation import reconcile_exits, UnreconciledTrade
        from psycopg.errors import CheckViolation

        key = self.futures_account(self.alice)
        url = f"/api/accounts/{key}/books"
        first = self.exit_fill()
        snapshot = self.position_snapshot("0.02")
        anchor = self.opening_fill()
        for window in ([], [first], [dict(anchor,orderId=300), first], [anchor] + [first]*999):
            with self.assertRaises(UnreconciledTrade):
                reconcile_exits(self.admin, key, "position", window, snapshot=snapshot, reason="external_close")
        for fill in (dict(first, side="BUY"), dict(first, symbol="ETHUSDT"), dict(first, positionSide="LONG"),
                     dict(first, commissionAsset="BNB"), dict(first, qty="0.04"), dict(first, price="NaN"),
                     dict(first, qty="0.0100000000000000001")):
            with self.assertRaises(UnreconciledTrade):
                reconcile_exits(self.admin, key, "position", [anchor, fill], snapshot=snapshot, reason="external_close")
        for size in ("0", "-0.02", "0.01"):
            with self.assertRaises(UnreconciledTrade):
                reconcile_exits(self.admin, key, "position", [anchor, first],
                                snapshot=self.position_snapshot(size), reason="external_close")
        with self.assertRaises(CheckViolation):
            reconcile_exits(self.admin, key, "position", [anchor, first, self.exit_fill(2,price="0")],
                            snapshot=self.position_snapshot("0.01",25), reason="external_close")
        self.assertEqual(self.a.get(url).json()["office"]["positions"][0]["reductions"], [])
        reconcile_exits(self.admin,key,"position",[anchor,first],snapshot=snapshot,reason="external_close")
        with self.assertRaises(UnreconciledTrade):
            reconcile_exits(self.admin,key,"position",[anchor,dict(first,realizedPnl="11")],
                            snapshot=snapshot,reason="external_close")
        with self.assertRaises(CheckViolation):
            reconcile_exits(self.admin,key,"position",[anchor,first],
                            snapshot=self.position_snapshot("0.02",14),reason="external_close")
        reconcile_exits(self.admin,key,"position",[anchor,first,self.exit_fill(2)],
                        snapshot=self.position_snapshot("0.01",25,markPrice=None),reason="external_close")
        self.assertIsNone(self.a.get(url).json()["office"]["positions"][0]["floating_pnl_usdt"])

    def test_futures_short_isolation_and_concurrent_replay(self):
        import hashlib
        from concurrent.futures import ThreadPoolExecutor
        from core.futures_reconciliation import reconcile_exits
        from psycopg.errors import CheckViolation, InsufficientPrivilege, UniqueViolation

        a = self.futures_account(self.alice, "short")
        b = self.futures_account(self.bob)
        def post(db):
            return reconcile_exits(db,a,"position",[self.opening_fill("SELL"),self.exit_fill(side="BUY",realizedPnl="-10")],
                                   snapshot=self.position_snapshot("-0.02"),reason="external_close")
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(pool.map(post,[self.connect("postgres"),self.connect("postgres")]), [1,0])
        reconcile_exits(self.admin,b,"position",[self.opening_fill(),self.exit_fill()],
                        snapshot=self.position_snapshot("0.02"),reason="external_close")
        for key, client, amount, pnl in ((a,self.a,"-0.5","-30"),(b,self.b,"0.7","30")):
            sql = "INSERT INTO books.futures_funding VALUES (%s,'position','same',to_timestamp(1700000001),%s)"
            self.admin.execute(sql, (key,amount))
            with self.assertRaises(UniqueViolation):
                self.admin.execute(sql, (key,amount))
            position, = client.get(f"/api/accounts/{key}/books").json()["office"]["positions"]
            self.assertEqual((position["funding_usdt"],position["floating_pnl_usdt"]), (amount,pnl))
        db = self.connect("preview_test")
        with db.transaction():
            db.execute("SELECT set_config('scrooge.session_digest', %s, true)",
                       (hashlib.sha256(self.token_a.encode()).hexdigest(),))
            for table in ("futures_exits","futures_marks","futures_funding"):
                self.assertEqual(db.execute(f"SELECT account_id::text FROM books.{table}").fetchall(), [(a,)])
                with self.assertRaises(InsufficientPrivilege), db.transaction():
                    db.execute(f"DELETE FROM books.{table}")
                with self.assertRaises(CheckViolation):
                    self.admin.execute(f"DELETE FROM books.{table} WHERE account_id=%s", (a,))
            self.assertEqual(db.execute("SELECT count(*) FROM books.futures_positions WHERE account_id=%s",
                                        (b,)).fetchone(), (0,))

    def test_history_pagination_does_not_truncate_totals(self):
        url = f"/api/accounts/{self.first.account_id}/books"
        full = self.a.get(url).json()
        page = self.a.get(url, params={"limit": 2, "offset": 1}).json()
        self.assertEqual(page["ledger"], full["ledger"][1:3])
        self.assertEqual(page["office"]["history"], [])
        self.assertEqual(page["office"]["statistics"], full["office"]["statistics"])
        self.assertEqual(page["treasury"]["holdings"], full["treasury"]["holdings"])
        self.assertEqual(self.a.get(url, params={"limit": 101}).status_code, 422)

    def test_confirmed_legs_are_unique_and_linked_to_same_account(self):
        from psycopg.errors import ForeignKeyViolation, UniqueViolation

        sql = """INSERT INTO books.portfolio_transactions VALUES
                 (%s, 'extra', %s, %s, 'asset', 'BTC', 'binance', -0.01, now())"""
        with self.assertRaises(UniqueViolation):
            self.admin.execute(sql, (self.first.account_id, 'fill-1', 's-1'))
        with self.assertRaises(ForeignKeyViolation):
            self.admin.execute(sql, (self.first.account_id, 'fill-9', 's-9'))

    def test_partial_or_inconsistent_fill_rolls_back_and_settlements_are_immutable(self):
        from psycopg.errors import CheckViolation

        key = self.first.account_id
        url = f"/api/accounts/{key}/books"
        before = self.a.get(url).json()
        for bad_quote in (None, -100):
            with self.assertRaises(CheckViolation), self.admin.transaction():
                self.admin.execute("""
                    INSERT INTO books.portfolio_transactions VALUES
                    (%s, 'sell', 'attempt', 's-6', 'asset', 'BTC', 'binance', -0.01, now())
                """, (key,))
                if bad_quote is not None:
                    self.admin.execute("""
                        INSERT INTO books.portfolio_transactions VALUES
                        (%s, 'cash', 'attempt', 's-6', 'quote', 'USDT', 'binance', %s, now())
                    """, (key, bad_quote))
        with self.assertRaises(CheckViolation):
            self.admin.execute("DELETE FROM books.portfolio_transactions WHERE account_id=%s", (key,))
        self.assertEqual(self.a.get(url).json(), before)

    def order_event(self, key, name, revision, status, db=None):
        (db or self.admin).execute("""
            INSERT INTO books.spot_order_events(account_id,intent_id,revision,status,occurred_at,asset)
            VALUES (%s,%s,%s,%s,clock_timestamp(),'BTC')
        """, (key, name, revision, status))

    def submitted_order(self, key, name, side="buy", swing="s-1", quantity="0.01", close=False, source="strategy"):
        self.admin.execute("""
            INSERT INTO books.spot_orders VALUES (%s,%s,%s,%s,'BTC',%s,%s,%s,%s,clock_timestamp())
        """, (key, name, "client-"+name, swing, side, source, quantity, close))
        for i, status in enumerate(("queueing","queued","processing","validated","submitted","uncertain"), 1):
            self.order_event(key, name, i, status)

    def confirm_order(self, key, name, fills, outcome="FILLED", quote=None, exchange_id=None):
        with self.admin.transaction():
            for trade, amount, spent, fee_asset, fee in fills:
                self.admin.execute("""
                    INSERT INTO books.spot_order_fills VALUES (%s,%s,'BTC',%s,%s,%s,%s,%s,clock_timestamp())
                """, (key, name, trade, amount, spent, fee_asset, fee))
            self.admin.execute("""
                INSERT INTO books.spot_order_events VALUES
                (%s,%s,7,'fill_confirmed',clock_timestamp(),'BTC',%s,%s,%s,%s)
            """, (key, name, exchange_id or name, outcome, sum(Decimal(f[1]) for f in fills),
                  quote if quote is not None else sum(Decimal(f[2]) for f in fills)))

    def test_standalone_spot_manual_and_accumulation_restart(self):
        from api.workspace_settings import save_settings
        from core.spot_settlement import account_confirmed_order
        from psycopg.errors import CheckViolation

        key = self.settlement_account(self.alice)
        other = self.settlement_account(self.alice)
        url = f"/api/accounts/{key}/books"
        save_settings(self.admin,key,expected_revision=0,**self.strategy_settings())
        with self.assertRaises(CheckViolation):
            self.submitted_order(key,"invalid",side="sell",swing=None)
        self.submitted_order(key,"manual",side="sell",swing=None,source="manual")
        self.confirm_order(key,"manual",[("s","0.01",500,"USDT",1)])
        self.assertTrue(account_confirmed_order(self.admin,key,"manual"))
        at = 1700000000000
        self.campaign_observation(key,90,at)
        self.submitted_order(key,"acc",swing=None)
        self.confirm_order(key,"acc",[("a","0.004",180,"BTC","0.00001"),("b","0.005",225,"USDT",1)],"EXPIRED")
        before = self.a.get(url).json()
        with self.assertRaises(ValueError):
            account_confirmed_order(self.admin,key,"acc",campaign_signal_at_ms=at+1)
        self.assertEqual(self.a.get(url).json(),before)
        for expected in (True,False):
            with self.connect("postgres") as db:
                self.assertEqual(account_confirmed_order(db,key,"acc",campaign_signal_at_ms=at),expected)
        treasury = self.a.get(url).json()["treasury"]
        self.assertEqual(treasury["bargains"],[])
        self.assertEqual(treasury["orders"][0]["status"],"partially_filled")
        self.assertEqual(treasury["policies"][0]["target_quantity"],"0.99899")
        self.assertEqual(treasury["campaigns"][0]["last_accumulation_opening_price"],"45000")
        self.assertEqual(treasury["campaigns"][0]["accumulation_highest_completed_level"],4)
        self.assertEqual(self.a.get(f"/api/accounts/{other}/books").json()["treasury"]["orders"],[])

    def test_order_uncertainty_partial_fill_recovery_and_final_close(self):
        from psycopg.errors import CheckViolation

        key = self.first.account_id
        url = f"/api/accounts/{key}/books"
        before = self.a.get(url).json()
        self.submitted_order(key, "partial")
        with self.assertRaises(CheckViolation):
            self.order_event(key, "partial", 7, "submitted")
        with self.assertRaises(CheckViolation):
            self.order_event(key, "partial", 7, "accounting_updated")
        self.confirm_order(key, "partial", [
            ("a", "0.002", 90, "USDT", 1), ("b", "0.003", 140, "BTC", "0.0001")
        ], "CANCELED")
        self.order_event(key, "partial", 8, "accounting_error")
        pending = self.a.get(url).json()
        self.assertIsNone(pending["treasury"]["vault_reserve"]["spendable"])
        self.assertEqual(pending["treasury"]["reconciliation"]["unsettled_orders"], 1)
        self.assertEqual(pending["ledger"], before["ledger"])
        self.assertEqual(pending["treasury"]["holdings"], before["treasury"]["holdings"])
        order = pending["treasury"]["orders"][0]
        self.assertEqual(order["status"], "accounting_error")
        self.assertEqual(order["executed_quantity"], "0.005")
        self.assertEqual(len(order["fills"]), 2)
        self.assertEqual([r["revision"] for r in order["events"]], list(range(1, 9)))
        self.assertNotIn("client_order_id", order)
        self.assertNotIn("exchange_order_id", order)
        self.order_event(key, "partial", 9, "accounting_updated")
        with self.assertRaises(CheckViolation):
            self.order_event(key, "partial", 10, "filled")
        self.order_event(key, "partial", 10, "partially_filled")
        with self.assertRaises(CheckViolation):
            self.order_event(key, "partial", 11, "accounting_updated")
        partial = self.a.get(url).json()
        self.assertEqual(len(partial["ledger"]), len(before["ledger"]) + 6)
        self.assertEqual(partial["treasury"]["bargains"][0]["status"], "partially_closed")
        self.assertEqual(partial["treasury"]["vault_reserve"]["committed"], "2269")
        self.submitted_order(key, "finish", quantity="0.0051")
        self.confirm_order(key, "finish", [("c", "0.0051", 240, None, 0)])
        self.order_event(key, "finish", 8, "accounting_updated")
        self.order_event(key, "finish", 9, "filled")
        result = self.a.get(url + "?limit=1").json()["treasury"]
        self.assertEqual([o["status"] for o in result["orders"]], ["filled"])
        self.assertEqual(result["history"][0]["swing_id"], "s-1")
        self.assertEqual(result["vault_reserve"]["available"], "29")
        self.assertIsNone(result["vault_reserve"]["spendable"])
        self.assertEqual(result["reconciliation"], {"unsettled_orders": 0, "missing_cash_settlements": 1})
        self.admin.execute("""
            INSERT INTO books.spot_cash_events
                (account_id,reference_id,kind,applied_at,swing_id,objective,realized_cash_usdt,
                 realized_pnl_usdt,retention_pct)
            VALUES (%s,'settle','settlement',now(),'s-1','accumulate_cash',29,29,40)
        """, (key,))
        page = self.a.get(url + "?limit=1&offset=1").json()["treasury"]
        self.assertEqual(page["vault_reserve"]["spendable"], "17.4")
        self.assertEqual(page["orders"][0]["status"], "partially_filled")
        self.assertEqual(len(page["orders"][0]["fills"]), 2)

    def test_order_reconciliation_rejects_conflicts_and_rolls_back_atomically(self):
        from psycopg.errors import CheckViolation, UniqueViolation

        key = self.first.account_id
        self.submitted_order(key, "one")
        fills = [("trade", "0.01", 470, None, 0)]
        with self.assertRaises(CheckViolation):
            self.confirm_order(key, "one", fills, quote=469)
        with self.assertRaises(CheckViolation):
            self.confirm_order(key, "one", fills, outcome="NEW")
        with self.assertRaises(CheckViolation):
            self.confirm_order(key, "one", [("trade", "0.02", 470, None, 0)])
        self.confirm_order(key, "one", fills)
        self.submitted_order(key, "two")
        with self.assertRaises(UniqueViolation):
            self.confirm_order(key, "two", fills)
        with self.assertRaises(UniqueViolation):
            self.confirm_order(key, "two", [("other", "0.01", 470, None, 0)], exchange_id="one")
        with self.assertRaises(CheckViolation):
            self.admin.execute("""
                INSERT INTO books.spot_order_fills VALUES (%s,'one','BTC','late',1,1,NULL,0,now())
            """, (key,))
        self.order_event(key, "two", 7, "rejected")
        with self.assertRaises(CheckViolation):
            self.order_event(key, "two", 8, "processing")
        url = f"/api/accounts/{key}/books"
        before = self.a.get(url).json()
        with self.assertRaises(CheckViolation), self.admin.transaction():
            self.order_event(key, "one", 8, "accounting_updated")
            self.order_event(key, "one", 9, "partially_filled")
        self.assertEqual(self.a.get(url).json(), before)

    def test_order_overdraft_rolls_back_and_terminal_close_records_shortfall(self):
        from psycopg.errors import CheckViolation

        key = self.first.account_id
        self.submitted_order(key, "short", quantity="0.008", close=True)
        self.confirm_order(key, "short", [("loss", "0.008", 480, None, 0)])
        self.order_event(key, "short", 8, "accounting_updated")
        self.order_event(key, "short", 9, "filled")
        url = f"/api/accounts/{key}/books"
        closed = self.a.get(url).json()["treasury"]
        self.assertEqual(closed["history"][0]["swing_id"], "s-1")
        self.assertEqual(closed["vault_reserve"]["available"], "20")
        self.assertIsNone(closed["vault_reserve"]["spendable"])
        with self.assertRaises(CheckViolation):
            self.admin.execute("""
                INSERT INTO books.spot_cash_events
                    (account_id,reference_id,kind,applied_at,swing_id,objective,realized_cash_usdt,
                     realized_pnl_usdt,retention_pct)
                VALUES (%s,'wrong','settlement',now(),'s-1','accumulate_cash',21,-100,40)
            """, (key,))
        self.submitted_order(key, "fee", swing="s-2")
        self.confirm_order(key, "fee", [("fee", "0.01", 450, "BNB", "0.001")])
        before = self.a.get(url).json()
        with self.assertRaises(CheckViolation):
            self.order_event(key, "fee", 8, "accounting_updated")
        self.assertEqual(self.a.get(url).json(), before)

    def test_order_isolation_and_concurrent_posting(self):
        import hashlib
        from concurrent.futures import ThreadPoolExecutor
        from psycopg.errors import CheckViolation, InsufficientPrivilege, UniqueViolation

        a, b = self.first.account_id, self.second.account_id
        for key, proceeds in ((a, 420), (b, 560)):
            self.submitted_order(key, "same", side="sell", swing="s-6")
            self.confirm_order(key, "same", [("same", "0.01", proceeds, None, 0)])
        def post(db):
            try:
                self.order_event(a, "same", 8, "accounting_updated", db)
                return True
            except (CheckViolation, UniqueViolation):
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(pool.map(post, [self.connect("postgres"), self.connect("postgres")]), [True, False])
        for client, key, proceeds, count in ((self.a, a, "420", 6), (self.b, b, "560", 11)):
            result = client.get(f"/api/accounts/{key}/books").json()
            self.assertEqual(len(result["treasury"]["bargains"]), count)
            self.assertEqual(len(result["ledger"]), 1 + 2 * count)
            self.assertEqual(result["treasury"]["orders"][0]["fills"][0]["quote"], proceeds)
        db = self.connect("preview_test")
        with db.transaction():
            db.execute("SELECT set_config('scrooge.session_digest', %s, true)",
                       (hashlib.sha256(self.token_a.encode()).hexdigest(),))
            for table in ("spot_orders","spot_order_events","spot_order_fills"):
                self.assertEqual(db.execute(f"SELECT DISTINCT account_id::text FROM books.{table}").fetchall(), [(a,)])
                with self.assertRaises(InsufficientPrivilege), db.transaction():
                    db.execute(f"DELETE FROM books.{table}")
                with self.assertRaises(CheckViolation):
                    self.admin.execute(f"DELETE FROM books.{table} WHERE account_id=%s", (a,))

    def settlement_account(self, owner):
        key = self.directory.create_account(owner).account_id
        self.admin.execute("""
            INSERT INTO books.spot_policies VALUES (%s,'BTC',1,80,'accumulate_cash')
        """, (key,))
        self.admin.execute("""
            INSERT INTO books.portfolio_transactions
                (account_id,transaction_id,leg,asset,custody,quantity_delta,executed_at,entry_cost_usdt)
            VALUES (%s,'seed','transfer','BTC','binance',1,now(),40000)
        """, (key,))
        self.admin.execute("""
            INSERT INTO books.spot_target_events
                (account_id,asset,event_id,applied_at,kind,previous_target,next_target,transaction_id)
            VALUES (%s,'BTC','initial',now(),'manual',0,1,'seed')
        """, (key,))
        return key

    def open_settlement(self, key, name, objective="accumulate_cash"):
        from core.spot_settlement import account_confirmed_order

        self.admin.execute("""
            INSERT INTO books.spot_swings VALUES (%s,%s,'BTC','sell',5,'open',now(),NULL)
        """, (key, name))
        self.admin.execute("""
            INSERT INTO books.spot_swing_terms VALUES (%s,%s,%s,'strategy')
        """, (key, name, objective))
        self.submitted_order(key, name+"-open", side="sell", swing=name)
        self.confirm_order(key, name+"-open", [(name+"-sell", "0.01", 500, "USDT", 1)])
        self.assertTrue(account_confirmed_order(self.admin, key, name+"-open"))

    def test_atomic_cash_close_uses_frozen_objective_and_retries_once(self):
        from core.spot_settlement import account_confirmed_order
        from core.spot_swing import calculate_swing_economics, calculate_cash_retention
        from psycopg.errors import CheckViolation

        key = self.settlement_account(self.alice)
        self.open_settlement(key, "cash")
        self.admin.execute("UPDATE books.spot_policies SET objective='accumulate_asset' WHERE account_id=%s", (key,))
        self.admin.execute("INSERT INTO books.spot_cash_policies VALUES (%s,25)", (key,))
        self.submitted_order(key, "close", swing="cash")
        self.confirm_order(key, "close", [("a","0.004",180,"USDT",1), ("b","0.006",270,None,0)])
        with self.assertRaises(CheckViolation):
            self.order_event(key, "close", 8, "accounting_updated")
        self.order_event(key, "close", 8, "accounting_error")
        self.assertTrue(account_confirmed_order(self.admin, key, "close"))
        self.admin.execute("UPDATE books.spot_cash_policies SET retention_pct=80 WHERE account_id=%s", (key,))
        self.assertFalse(account_confirmed_order(self.admin, key, "close"))
        treasury = self.a.get(f"/api/accounts/{key}/books").json()["treasury"]
        self.assertEqual(len(treasury["history"]), 1)
        result = treasury["history"][0]
        swing = dict(asset_symbol="BTC", origin_side="sell", trading_objective="accumulate_cash")
        expected = calculate_swing_economics(swing, [
            dict(side="sell", quantity=.01, quote_quantity=500, fee_asset="USDT", fee_amount=1),
            dict(side="buy", quantity=.004, quote_quantity=180, fee_asset="USDT", fee_amount=1),
            dict(side="buy", quantity=.006, quote_quantity=270),
        ])
        retention = calculate_cash_retention(swing, expected, retention_pct=25)
        self.assertAlmostEqual(float(result["realized_pnl_usdt"]), expected["realized_pnl_quote"])
        self.assertAlmostEqual(float(result["retained_delta"]), retention["retained_quote"])
        self.assertEqual((result["objective"], result["retention_pct"]), ("accumulate_cash","25"))
        self.assertEqual(treasury["vault_reserve"]["spendable"], "36")
        self.assertEqual(treasury["policies"][0]["effective_cost_basis"], "39952")
        self.assertEqual(treasury["orders"][0]["status"], "filled")

    def test_atomic_close_repairs_before_target_growth_with_decimal_precision(self):
        from core.spot_settlement import account_confirmed_order

        key = self.settlement_account(self.alice)
        self.open_settlement(key, "loss")
        self.submitted_order(key, "repair", swing="loss", quantity="0.008", close=True)
        self.confirm_order(key, "repair", [("repair","0.008",480,None,0)])
        self.assertTrue(account_confirmed_order(self.admin, key, "repair"))
        url = f"/api/accounts/{key}/books"
        first = self.a.get(url).json()["treasury"]
        self.assertEqual(first["history"][0]["realized_pnl_usdt"], "-101")
        self.assertEqual(first["history"][0]["realized_cash_usdt"], "19")
        self.assertEqual(first["history"][0]["retained_delta"], "0")
        self.assertEqual(first["policies"][0]["inventory_recovery"]["gap"], "0.002")
        self.open_settlement(key, "gain", "accumulate_asset")
        qty = "0.013000000000000001"
        self.submitted_order(key, "grow", swing="gain", quantity=qty)
        self.confirm_order(key, "grow", [("grow",qty,480,"BTC","0.0001")])
        self.assertTrue(account_confirmed_order(self.admin, key, "grow"))
        final = self.a.get(url).json()["treasury"]
        self.assertEqual(final["history"][0]["next_target"], "1.000900000000000001")
        self.assertEqual(final["policies"][0]["target_quantity"], "1.000900000000000001")
        self.assertEqual(final["policies"][0]["inventory_recovery"]["trades"], "0.002")
        self.assertEqual(final["vault_reserve"]["retained"], "0")

    def test_concurrent_final_buy_after_partial_close_posts_once(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from core.spot_settlement import account_confirmed_order

        key = self.settlement_account(self.alice)
        self.open_settlement(key, "multi")
        self.submitted_order(key, "first", swing="multi")
        self.confirm_order(key, "first", [("part","0.004",180,None,0)], "EXPIRED")
        self.assertTrue(account_confirmed_order(self.admin, key, "first"))
        url = f"/api/accounts/{key}/books"
        partial = self.a.get(url).json()["treasury"]
        self.assertEqual(partial["bargains"][0]["status"], "partially_closed")
        self.assertEqual(partial["history"], [])
        self.assertEqual(partial["vault_reserve"]["committed"], "319")
        self.submitted_order(key, "last", swing="multi", quantity="0.006")
        self.confirm_order(key, "last", [("final","0.006",270,None,0)])
        gate = Barrier(2)

        def post(db):
            gate.wait(timeout=5)
            return account_confirmed_order(db, key, "last")

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(post, [self.connect("postgres"), self.connect("postgres")]))
        self.assertCountEqual(results, [True, False])
        final = self.a.get(url).json()
        self.assertEqual(len(final["ledger"]), 8)
        self.assertEqual(final["treasury"]["vault_reserve"]["retained"], "19.6")
        self.assertEqual(final["treasury"]["policies"][0]["effective_cost_basis"], "39951")

    def test_settlement_failure_rolls_back_and_other_owner_can_close(self):
        import hashlib
        from core.spot_settlement import account_confirmed_order
        from core.spot_book_projection import InvalidLedger
        from psycopg.errors import CheckViolation

        a, b = self.settlement_account(self.alice), self.settlement_account(self.bob)
        for key in (a, b):
            self.open_settlement(key, "same")
            self.submitted_order(key, "close", swing="same")
            self.confirm_order(key, "close", [("close","0.01",450,None,0)])
        with self.assertRaises(CheckViolation):
            self.admin.execute("UPDATE books.spot_swing_terms SET source='manual' WHERE account_id=%s", (a,))
        self.admin.execute("UPDATE books.spot_policies SET target_quantity=2 WHERE account_id=%s", (a,))
        with self.assertRaises(InvalidLedger):
            account_confirmed_order(self.admin, a, "close")
        self.assertTrue(account_confirmed_order(self.admin, b, "close"))
        self.admin.execute("UPDATE books.spot_policies SET target_quantity=1 WHERE account_id=%s", (a,))
        unposted = self.a.get(f"/api/accounts/{a}/books").json()
        self.assertEqual(len(unposted["ledger"]), 4)
        self.assertEqual(unposted["treasury"]["history"], [])
        self.assertEqual(unposted["treasury"]["orders"][0]["status"], "fill_confirmed")
        db = self.connect("preview_test")
        with db.transaction():
            db.execute("SELECT set_config('scrooge.session_digest', %s, true)",
                       (hashlib.sha256(self.token_a.encode()).hexdigest(),))
            for table in ("spot_swing_terms","spot_target_replay"):
                self.assertEqual(db.execute(f"SELECT DISTINCT account_id::text FROM books.{table}").fetchall(), [(a,)])
        self.assertTrue(account_confirmed_order(self.admin, a, "close"))

    def campaign_observation(self, key, price, at, *, asset="BTC"):
        from core.spot_campaigns import observe_campaign
        with self.connect("postgres") as db:
            return observe_campaign(db, key, asset, current_price=price, reference_price=100,
                                    current_at_ms=at, reference_at_ms=at-86_400_000)

    def campaign_snapshot(self, key, client=None):
        response = (client or self.a).get(f"/api/accounts/{key}/books?limit=1")
        self.assertEqual(response.status_code, 200)
        campaign, = response.json()["treasury"]["campaigns"]
        return campaign

    def test_campaign_resume_preserves_frozen_capacity_and_completed_sales(self):
        from api.workspace_settings import save_settings
        from core.spot_campaigns import complete_level
        from core.spot_progression import initialize_sell_campaign_capacity, plan_opening_quantity

        key = self.settlement_account(self.alice)
        settings = self.strategy_settings()
        save_settings(self.admin,key,expected_revision=0,**settings)
        at = 1700000000000
        self.assertTrue(self.campaign_observation(key,103,at))
        initial = self.campaign_snapshot(key)
        self.assertEqual((initial["last_signal_side"], initial["last_signal_level"]), ("sell",2))
        expected = initialize_sell_campaign_capacity({"active_side":"sell"},
            {"target_quantity":1,"quantity":1,"minimum_holding_pct":80,"binance_quantity":1})
        self.assertAlmostEqual(float(initial["campaign_capacity_quantity"]),expected["campaign_capacity_quantity"])
        self.open_settlement(key,"sale")
        args = dict(intent_id="sale-open", signal_at_ms=at)
        self.assertTrue(complete_level(self.admin,key,"BTC",**args))
        self.assertFalse(complete_level(self.admin,key,"BTC",**args))
        settings["treasury"]["progression"]["campaign_capacity_pct"] = 80
        save_settings(self.admin,key,expected_revision=1,**settings)
        self.assertTrue(self.campaign_observation(key,100,at+1000))
        self.assertFalse(self.campaign_observation(key,90,at+1000))
        self.assertFalse(self.campaign_observation(key,90,at))
        state = self.campaign_snapshot(key)
        self.assertEqual(state["settings_revision"], 2)
        self.assertEqual(state["campaign_id"],initial["campaign_id"])
        self.assertEqual(state["campaign_capacity_pct"],"50")
        self.assertEqual(state["campaign_consumed_quantity"],"0.01")
        self.assertEqual((state["highest_completed_level"], state["last_opening_price"]), (2,"50000"))
        plan = plan_opening_quantity({"opportunity":"sell","base_tranche_pct":100}, {}, state)
        self.assertAlmostEqual(plan["quantity"],expected["campaign_capacity_quantity"]-.01)
        self.campaign_observation(key,90,at+2000)
        self.campaign_observation(key,105,at+3000)
        reset = self.campaign_snapshot(key)
        self.assertNotEqual(reset["campaign_id"],initial["campaign_id"])
        self.assertEqual(reset["campaign_consumed_quantity"],"0")
        self.assertEqual(reset["campaign_capacity_pct"],"80")
        self.assertFalse(complete_level(self.admin,key,"BTC",**args))

    def test_campaign_level_and_partial_sell_commit_together(self):
        from api.workspace_settings import save_settings
        from core.spot_settlement import account_confirmed_order

        key = self.settlement_account(self.alice)
        save_settings(self.admin,key,expected_revision=0,**self.strategy_settings())
        at = self.admin.execute("SELECT floor(extract(epoch FROM now())*1000)::bigint").fetchone()[0]
        self.campaign_observation(key,104,at)
        self.admin.execute("""
            INSERT INTO books.spot_swings
                (account_id,swing_id,asset,origin_side,initial_goal_pct,status,opened_at,settings_revision)
            VALUES (%s,'linked','BTC','sell',5,'open',now(),1)
        """,(key,))
        self.admin.execute("""
            INSERT INTO books.spot_swing_terms VALUES (%s,'linked','accumulate_cash','strategy')
        """,(key,))
        self.submitted_order(key,"partial",side="sell",swing="linked")
        self.confirm_order(key,"partial",[("part","0.006",300,"USDT",1)],"EXPIRED")
        url = f"/api/accounts/{key}/books"
        before = self.a.get(url).json()
        with self.assertRaises(ValueError):
            account_confirmed_order(self.admin,key,"partial",campaign_signal_at_ms=at-1)
        self.assertEqual(self.a.get(url).json(),before)
        for expected in (True,False):
            with self.connect("postgres") as db:
                self.assertEqual(account_confirmed_order(db,key,"partial",campaign_signal_at_ms=at),expected)
        after = self.a.get(url).json()["treasury"]
        self.assertEqual(after["orders"][0]["status"],"partially_filled")
        self.assertEqual(after["campaigns"][0]["campaign_consumed_quantity"],"0.006")
        self.assertEqual(after["campaigns"][0]["highest_completed_level"],3)
        self.assertEqual(after["vault_reserve"]["committed"],"299")

    def test_campaign_accumulation_rearm_survives_restart(self):
        from api.workspace_settings import save_settings
        from core.spot_campaigns import complete_level

        key = self.target_account(self.alice,101)
        save_settings(self.admin,key,expected_revision=0,**self.strategy_settings())
        at = self.admin.execute("SELECT floor(extract(epoch FROM now())*1000)::bigint").fetchone()[0]
        self.campaign_observation(key,90,at,asset="NEAR")
        self.admin.execute("""
            INSERT INTO books.portfolio_transactions VALUES
                (%s,'add','step',NULL,'asset','NEAR','binance',1,now()),
                (%s,'pay','step',NULL,'quote','USDT','binance',-90,now())
        """,(key,key))
        self.admin.execute("""
            INSERT INTO books.spot_target_events
                (account_id,asset,event_id,kind,previous_target,next_target,transaction_id,applied_at)
            VALUES (%s,'NEAR','gain','accumulation',100,101,'add',now())
        """,(key,))
        self.assertTrue(complete_level(self.admin,key,"NEAR",signal_at_ms=at,target_event_id="gain"))
        first = self.campaign_snapshot(key)
        self.assertEqual(first["accumulation_highest_completed_level"],4)
        self.assertEqual(first["highest_completed_level"],0)
        low = first["accumulation_last_executed_at_ms"] + 1000
        self.campaign_observation(key,85,low,asset="NEAR")
        started = low+1000
        self.campaign_observation(key,100,started,asset="NEAR")
        state = self.campaign_snapshot(key)
        self.assertEqual(state["accumulation_rearm_started_at_ms"],started)
        self.assertEqual(state["accumulation_local_low_price"],"85")
        self.campaign_observation(key,100,started+12*3600000-1,asset="NEAR")
        self.assertTrue(self.campaign_snapshot(key)["accumulation_active"])
        self.campaign_observation(key,100,started+12*3600000,asset="NEAR")
        reset = self.campaign_snapshot(key)
        self.assertFalse(reset["accumulation_active"])
        self.assertIsNone(reset["accumulation_cycle_id"])
        self.assertEqual(reset["accumulation_highest_completed_level"],0)
        self.assertEqual(reset["accumulation_last_executed_at_ms"],first["accumulation_last_executed_at_ms"])

    def test_campaign_isolation_parallel_retries_and_custody_limit(self):
        import hashlib
        from concurrent.futures import ThreadPoolExecutor
        from api.workspace_settings import save_settings
        from core.spot_campaigns import complete_level
        from psycopg.errors import InsufficientPrivilege

        a, b = self.settlement_account(self.alice), self.settlement_account(self.bob)
        self.admin.execute("""
            INSERT INTO books.portfolio_transactions
                (account_id,transaction_id,leg,asset,custody,quantity_delta,destination_custody,executed_at)
            VALUES (%s,'move','transfer','BTC','binance',-0.96,'cold_storage',now())
        """,(a,))
        at = 1700000000000
        for key in (a,b):
            save_settings(self.admin,key,expected_revision=0,**self.strategy_settings())
            self.campaign_observation(key,104,at)
        self.open_settlement(a,"sale")
        def post(db):
            return complete_level(db,a,"BTC",signal_at_ms=at,intent_id="sale-open")
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(pool.map(post,[self.connect("postgres"),self.connect("postgres")]),[True,False])
        with self.assertRaises(ValueError):
            complete_level(self.admin,b,"BTC",signal_at_ms=at,intent_id="sale-open")
        self.open_settlement(b,"sale")
        self.assertTrue(complete_level(self.admin,b,"BTC",signal_at_ms=at,intent_id="sale-open"))
        first = self.campaign_snapshot(a)
        second = self.campaign_snapshot(b,self.b)
        self.assertEqual(first["campaign_capacity_mode"],"full_deploy")
        self.assertEqual(first["campaign_capacity_quantity"],"0.04")
        self.assertEqual(second["campaign_capacity_mode"],"normal")
        db = self.connect("preview_test")
        with db.transaction():
            db.execute("SELECT set_config('scrooge.session_digest', %s, true)",
                       (hashlib.sha256(self.token_a.encode()).hexdigest(),))
            for table in ("spot_campaigns","spot_campaign_actions"):
                self.assertEqual(db.execute(f"SELECT account_id::text FROM books.{table}").fetchall(), [(a,)])
                with self.assertRaises(InsufficientPrivilege), db.transaction():
                    db.execute(f"DELETE FROM books.{table}")

    def sell_time(self, key):
        return self.admin.execute("""
            SELECT floor(extract(epoch FROM executed_at)*1000)::bigint
            FROM books.portfolio_transactions WHERE account_id=%s AND transaction_id='asset1'
        """, (key,)).fetchone()[0]

    def buyback(self, client, key, section="bargains"):
        rows = client.get(f"/api/accounts/{key}/books?limit=1").json()["treasury"][section]
        return next(row["buyback"] for row in rows if row["swing_id"] == "s-1")

    def test_static_adaptive_boundary_requires_contiguous_observations(self):
        from core.spot_buyback import DAY
        from core.spot_checkpoint import observe_sell
        from psycopg.errors import CheckViolation

        key = self.first.account_id
        opened = self.sell_time(key)
        first = (opened + 14 * DAY + 59999) // 60000 * 60000
        def observe(at, directions=None):
            return observe_sell(self.admin, key, "s-1", at_ms=at, price=Decimal(49000), directions=directions)

        self.assertTrue(observe(opened))
        self.assertFalse(observe(opened + 1))
        static = self.buyback(self.a, key)
        self.assertEqual((static["phase"], static["goal"], static["trigger"]), ("Static", "4.75", "47625"))
        self.assertFalse(observe(first, [1, None, 0]))
        with self.assertRaises(CheckViolation):
            observe(first + 60000, [0, 0, 0])
        self.assertEqual(self.buyback(self.a, key), static)
        self.assertTrue(observe(first, [0, 0, 0]))
        self.assertTrue(observe(first + 60000, [0, 0, 0]))
        self.assertFalse(observe(first, [1, 1, 1]))
        adaptive = self.buyback(self.a, key)
        self.assertEqual((adaptive["phase"], adaptive["goal"], adaptive["trigger"]), ("Adaptive", "3.75", "48125"))
        self.assertEqual(adaptive["next_at"], opened + 21 * DAY)
        self.assertEqual([p["goal"] for p in adaptive["goal_history"]], ["4.75", "3.75"])
        with self.assertRaises(CheckViolation):
            self.admin.execute("UPDATE books.spot_swings SET initial_goal_pct=7 WHERE account_id=%s", (key,))

    def test_negative_goal_preserves_profitable_gap_trigger_after_partial_close(self):
        from core.spot_buyback import DAY, market_reading
        from core.spot_checkpoint import observe_sell
        from psycopg.errors import CheckViolation

        key = self.first.account_id
        at = (self.sell_time(key) + 70 * DAY + 59999) // 60000 * 60000
        self.admin.execute("""
            INSERT INTO books.portfolio_transactions VALUES
                (%s,'buy','partial','s-1','asset','BTC','binance',0.001,now()),
                (%s,'spend','partial','s-1','quote','USDT','binance',-48,now())
        """, (key, key))
        self.admin.execute("""
            UPDATE books.spot_swings SET status='partially_closed' WHERE account_id=%s AND swing_id='s-1'
        """, (key,))
        market = market_reading(dict(adx=0, efficiency=0, rv20=4), dict(ema=0), at // DAY)
        self.assertTrue(observe_sell(self.admin, key, "s-1", at_ms=at, price=Decimal(47000),
                                     directions=market["directions"], rv=Decimal(4)))
        state = self.buyback(self.a, key)
        self.assertEqual((state["phase"], state["deduction"], state["next_step"]), ("Adaptive", 10, 2))
        self.assertEqual((state["goal"], state["trigger"], state["execution_trigger"]), ("-5.25","52625","47625"))
        with self.assertRaises(CheckViolation):
            self.admin.execute("DELETE FROM books.spot_goal_history WHERE account_id=%s", (key,))

    def test_buyback_resumes_armed_peak_and_preserves_closed_history(self):
        from core.spot_buyback import DAY, advance, record_goal
        from core.spot_checkpoint import observe_sell
        from psycopg.errors import CheckViolation

        key = self.first.account_id
        opened = self.sell_time(key)
        start = (opened + 42 * DAY + 59999) // 60000 * 60000
        expected = None
        for i, (price, directions, rv) in enumerate([
            (51000, [-1, 0, 0], 3), (50000, [0, 0, 0], 3), (53000, None, None), (51000, None, 4),
        ]):
            at = start + i * 60000
            market = dict(rv=rv, directions=directions, adjustment=-sum(directions or []))
            expected = record_goal(expected, advance(expected, opened, 50000, 4.75, market, at, price))
            # Reload state on a new connection on every tick.
            with self.connect("postgres") as writer:
                self.assertTrue(observe_sell(writer, key, "s-1", at_ms=at, price=Decimal(price),
                                             directions=directions, rv=Decimal(rv) if rv else None))
            state = self.buyback(self.a, key)
            for field in ("as_of", "phase", "adaptive_at", "peak_at", "armed_at", "next_step"):
                self.assertEqual(state[field], expected.get(field))
            for field in ("observed", "goal", "arm_goal", "arm_price", "peak", "pullback", "trigger"):
                if expected.get(field) is None:
                    self.assertIsNone(state[field])
                else:
                    self.assertAlmostEqual(float(state[field]), expected[field])
        self.assertEqual(state["trigger"], "50880")
        self.assertEqual(state["goal_history"][-1], {"at": start + 60000, "goal": "-0.25"})
        self.assertEqual(len(state["goal_history"]), 2)
        with self.assertRaises(CheckViolation):
            self.admin.execute("""
                UPDATE books.spot_swings SET status='closed',closed_at=now() WHERE account_id=%s AND swing_id='s-1'
            """, (key,))
        self.admin.execute("""
            UPDATE books.spot_swings SET status='closed',closed_at=now()+interval '43 days'
            WHERE account_id=%s AND swing_id='s-1'
        """, (key,))
        self.assertFalse(observe_sell(self.admin, key, "s-1", at_ms=at+60000, price=Decimal(55000)))
        self.assertEqual(self.buyback(self.a, key, "history"), state)
        with self.assertRaises(CheckViolation):
            self.admin.execute("""
                UPDATE books.spot_swings SET status='open',closed_at=NULL WHERE account_id=%s AND swing_id='s-1'
            """, (key,))

    def test_buyback_requires_fill_and_isolates_reused_bargain_ids(self):
        import hashlib
        from core.spot_checkpoint import observe_sell
        from psycopg.errors import InsufficientPrivilege

        a, b = self.first.account_id, self.second.account_id
        self.assertFalse(observe_sell(self.admin, a, "s-6", at_ms=self.sell_time(a), price=Decimal(1)))
        self.assertTrue(observe_sell(self.admin, a, "s-1", at_ms=self.sell_time(a), price=Decimal("49999.01")))
        self.assertIsNone(self.buyback(self.b, b))
        self.assertTrue(observe_sell(self.admin, b, "s-1", at_ms=self.sell_time(b), price=Decimal("50001.02")))
        self.assertEqual(self.buyback(self.a, a)["observed"], "49999.01")
        self.assertEqual(self.buyback(self.b, b)["observed"], "50001.02")
        db = self.connect("preview_test")
        with db.transaction():
            db.execute("SELECT set_config('scrooge.session_digest', %s, true)",
                       (hashlib.sha256(self.token_a.encode()).hexdigest(),))
            for table in ("spot_buybacks", "spot_goal_history"):
                self.assertEqual(db.execute(f"SELECT account_id::text FROM books.{table}").fetchall(), [(a,)])
                with self.assertRaises(InsufficientPrivilege), db.transaction():
                    db.execute(f"DELETE FROM books.{table}")

    def test_stream_tracks_materialized_swings_and_history(self):
        with self.a.websocket_connect("/ws/workspace") as ws:
            self.assertEqual(ws.receive_json()["accounts"][0]["treasury"]["open_bargains"], 5)
            self.admin.execute("""
                UPDATE books.spot_swings SET status='closed', closed_at=now()
                WHERE account_id=%s AND swing_id='s-1'
            """, (self.first.account_id,))
            ws.send_text("refresh")
            self.assertEqual(ws.receive_json()["accounts"][0]["treasury"]["open_bargains"], 4)
        history = self.a.get(f"/api/accounts/{self.first.account_id}/books").json()["treasury"]["history"]
        self.assertEqual([row["swing_id"] for row in history], ["s-1"])

    def test_two_clients_only_see_their_own_books(self):
        for client, own, other, trades, bargains in (
            (self.a, self.first, self.second, 2, 5), (self.b, self.second, self.first, 7, 11)
        ):
            response = client.get("/api/workspace", headers={"x-user-id": other.owner.user_id},
                                  params={"workspace_id": other.owner.workspace_id})
            expected = {"account_id": own.account_id, "office": {"open_trades": trades},
                        "treasury": {"open_bargains": bargains}}
            self.assertEqual(response.json(), {"workspace_id": own.owner.workspace_id, "accounts": [expected]})
            self.assertIn("no-store", response.headers["cache-control"])
            self.assertEqual(client.get(f"/api/accounts/{own.account_id}").json(), expected)
            foreign = client.get(f"/api/accounts/{other.account_id}")
            self.assertEqual(foreign.status_code, 404)
            self.assertEqual(foreign.json(), client.get(f"/api/accounts/{uuid4()}").json())
            self.assertEqual(client.post("/api/control/start").status_code, 404)

    def test_stream_refresh_revocation_logout_and_reconnect(self):
        from api.workspace_preview import COOKIE
        from starlette.websockets import WebSocketDisconnect

        with self.a.websocket_connect("/ws/workspace") as ws:
            self.assertEqual(ws.receive_json(), self.a.get("/api/workspace").json())
            self.directory.revoke_account(self.alice, self.first.account_id)
            ws.send_text("refresh")
            self.assertEqual(ws.receive_json()["accounts"], [])
            self.assertEqual(self.a.post("/api/auth/logout").status_code, 204)
            ws.send_text("refresh")
            with self.assertRaises(WebSocketDisconnect) as closed:
                ws.receive_json()
            self.assertEqual(closed.exception.code, 1008)
        self.a.cookies.clear()
        self.a.cookies.set(COOKIE, self.token_a)
        self.assertEqual(self.a.get("/api/workspace").status_code, 401)
        with self.assertRaises(WebSocketDisconnect), self.a.websocket_connect("/ws/workspace"):
            self.fail("Revoked session accepted")
        self.assertEqual(self.b.get("/api/workspace").status_code, 200)

    def test_concurrent_streams_disable_one_owner_only(self):
        from starlette.websockets import WebSocketDisconnect

        with self.a.websocket_connect("/ws/workspace") as a, self.b.websocket_connect("/ws/workspace") as b:
            self.assertEqual(a.receive_json()["workspace_id"], self.alice.workspace_id)
            expected = self.b.get("/api/workspace").json()
            self.assertEqual(b.receive_json(), expected)
            self.directory.disable_workspace(self.alice)
            a.send_text("refresh")
            b.send_text("refresh")
            with self.assertRaises(WebSocketDisconnect) as closed:
                a.receive_json()
            self.assertEqual(closed.exception.code, 1008)
            self.assertEqual(b.receive_json(), expected)
        with self.b.websocket_connect("/ws/workspace") as b:
            self.assertEqual(b.receive_json(), expected)

    def test_disabled_workspace_and_expired_session(self):
        self.directory.disable_workspace(self.alice)
        self.assertEqual(self.a.get("/api/workspace").status_code, 401)
        self.admin.execute("UPDATE tenancy.preview_sessions SET expires_at = now() WHERE owner_id = %s",
                           (self.bob.user_id,))
        self.assertEqual(self.b.get("/api/workspace").status_code, 401)

    def test_untrusted_origin_and_missing_cookie(self):
        from starlette.websockets import WebSocketDisconnect

        with self.assertRaises(WebSocketDisconnect), self.a.websocket_connect(
            "/ws/workspace", headers={"origin": "https://other.test"}
        ):
            self.fail("Foreign origin accepted")
        self.assertEqual(self.a.post("/api/auth/logout", headers={"origin": "https://other.test"}).status_code, 403)
        self.a.cookies.clear()
        self.assertEqual(self.a.get("/api/workspace", headers={"authorization": "Basic ignored"}).status_code, 401)

    def test_database_role_is_read_only_and_rls_filters_unscoped_queries(self):
        import hashlib
        from psycopg.errors import InsufficientPrivilege

        db = self.connect("preview_test")
        query = "SELECT DISTINCT account_id::text FROM books.portfolio_transactions"
        self.assertEqual(db.execute(query).fetchall(), [])
        with db.transaction():
            db.execute("SELECT set_config('scrooge.session_digest', %s, true)",
                       (hashlib.sha256(self.token_a.encode()).hexdigest(),))
            self.assertEqual(db.execute(query).fetchall(), [(self.first.account_id,)])
            for table in ("spot_swings", "materialized_swings", "spot_policies", "futures_trades", "futures_contracts"):
                self.assertEqual(db.execute(f"SELECT DISTINCT account_id::text FROM books.{table}").fetchall(),
                                 [(self.first.account_id,)])
            self.assertEqual(db.execute("SELECT workspace_id::text FROM books.preferences").fetchall(),
                             [(self.alice.workspace_id,)])
        self.assertEqual(db.execute(query).fetchall(), [])
        for sql in ("DELETE FROM books.portfolio_transactions", "UPDATE tenancy.exchange_accounts SET active=false",
                    "INSERT INTO tenancy.preview_sessions DEFAULT VALUES"):
            with self.assertRaises(InsufficientPrivilege):
                db.execute(sql)
        self.role = "postgres"
        self.assertEqual(self.a.get("/api/workspace").status_code, 503)
