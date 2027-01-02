import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from bot import control_channel
from bot.spot_strategy import ProgressiveSpotSwingExecutor
from core.runtime_db import bootstrap_runtime_db, ui_log_row_count
from core.spot_control import spot_entries
from pydantic import ValidationError

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "api"), *sys.path]), \
        patch.dict(sys.modules, {"redis": Mock()}):
    from routes import control


class SpotControlTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.sqlite3"
        bootstrap_runtime_db(self.path)
        self.strategy = ProgressiveSpotSwingExecutor(Mock(), logger=Mock(), db_path=self.path)

    def command(self, paused, revision, *, expired=False, enabled=True):
        client = Mock()
        client.lpop.side_effect = [json.dumps({
            "id": "test", "action": "spot_entries",
            "created_at": "2020-01-01T00:00:00+00:00" if expired else control_channel._now_iso(),
            "payload": {"paused": paused, "revision": revision},
        }), None]
        save = Mock()
        with patch.object(control_channel, "_update_status") as status, patch.object(control_channel, "emit_event"):
            state, restart = control_channel.process_pending_commands(
                client, {"trading_enabled": False}, save,
                set_spot_entries_fn=self.strategy.set_spot_entries if enabled else None,
            )
        self.assertFalse(restart)
        self.assertEqual(state, {"trading_enabled": False})
        save.assert_not_called()
        return status.call_args.args[2]

    def test_only_current_revision_changes_policy_and_writes_ledger_once(self):
        self.assertEqual(spot_entries(self.path), {"paused": False, "revision": 0})
        self.assertEqual(self.command(True, 0)["status"], "completed")
        self.assertEqual(self.command(True, 0)["status"], "failed")
        self.assertEqual(self.command(False, 1, expired=True)["status"], "failed")
        self.assertEqual(self.command(False, 1, enabled=False)["status"], "failed")
        self.assertEqual(spot_entries(self.path), {"paused": True, "revision": 1})
        self.assertEqual(self.command(False, 1)["result"]["revision"], 2)
        self.assertEqual(self.command(True, 0)["status"], "failed")
        self.assertEqual(spot_entries(self.path), {"paused": False, "revision": 2})
        self.assertEqual(ui_log_row_count(self.path), 2)

    def test_inflight_entry_and_failed_ledger_write_cannot_confirm_pause(self):
        with self.strategy._entry_lock:
            self.assertEqual(self.command(True, 0)["status"], "failed")
        with patch("core.spot_control.append_treasury_event", return_value=False):
            self.assertEqual(self.command(True, 0)["status"], "failed")
        self.assertEqual(spot_entries(self.path), {"paused": False, "revision": 0})
        self.assertEqual(ui_log_row_count(self.path), 0)

    def test_control_requires_explicit_confirmation_and_authenticated_delivery(self):
        body = {"revision": 0, "paused": True, "confirmation": "CONFIRM_SPOT_ENTRIES"}
        for bad in ({"confirmation": ""}, {"paused": "false"}, {"revision": -1}, {"revision": True}):
            with self.assertRaises(ValidationError):
                control.SpotEntriesRequest(**{**body, **bad})
        request = Mock()
        data = control.SpotEntriesRequest(**body)
        enqueue = self.enterContext(patch.object(control, "enqueue_control_command"))
        auth = self.enterContext(patch.object(control, "require_control_or_basic_auth", side_effect=PermissionError))
        with self.assertRaises(PermissionError):
            control.spot_entries(data, request, None)
        enqueue.assert_not_called()
        auth.side_effect = None
        with patch.object(control, "get_service_status", return_value=Mock(running=True)), \
                patch.object(control, "_requested_by", return_value="owner"):
            control.spot_entries(data, request, None)
        enqueue.assert_called_once_with(action="spot_entries", requested_by="owner",
                                        payload={"paused": True, "revision": 0})
