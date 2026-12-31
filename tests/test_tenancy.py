import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from core.tenancy import AccessDenied, SINGLE_OWNER, WorkspaceDirectory, WorkspaceScope, provision_workspace


@unittest.skipUnless(os.getenv("SCROOGE_TEST_PG_BIN"), "Set SCROOGE_TEST_PG_BIN for isolated PostgreSQL tests")
class WorkspaceTests(unittest.TestCase):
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
        migration = Path(__file__).resolve().parents[1] / "migrations/001_workspace_directory.sql"
        with psycopg.connect(user="postgres", **cls.params) as admin:
            admin.execute(migration.read_text())
            admin.execute("CREATE ROLE directory_test LOGIN IN ROLE scrooge_directory")
            admin.execute("CREATE ROLE provision_test LOGIN IN ROLE scrooge_provision")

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
