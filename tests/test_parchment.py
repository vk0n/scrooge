import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml
from fastapi import HTTPException

from bot import control_channel
from core.config_revision import config_revision

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "api"), *sys.path]):
    from routes import config
    from services import config_service


class ParchmentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "live.yaml"
        self.initial = yaml.safe_load((ROOT / "config/live.yaml").read_text())
        self.initial["extension"] = {"other": 1}
        self.initial["params"]["extra"] = 12
        self.path.write_text(yaml.safe_dump(self.initial))
        self.original = self.path.read_text()
        self.revision = config_revision(self.initial)
        self.enterContext(patch.object(config_service, "CONFIG_PATH", self.path))

    def draft(self, **kwargs):
        return config.DraftPayload(revision=self.revision, **kwargs)

    def test_roundtrip_is_a_noop(self):
        self.assertNotIn("_qty_threshold",config.get_raw_config()["raw_text"])
        self.assertNotIn("waiter_cleanup",config.get_treasury_rules()["raw_text"])
        for get, update in [(config.get_raw_config, config.update_raw_config),
                            (config.get_treasury_rules, config.update_treasury_rules)]:
            result = update(self.draft(raw_text=get()["raw_text"], preview=False))
            self.assertFalse(result["updated"])
            self.assertEqual(result["revision"], self.revision)
        self.assertEqual(self.path.read_text(), self.original)
        self.assertFalse(list(self.path.parent.glob("*.bak.*")))

    def test_scoped_office_save_and_conflict(self):
        old_rules = config.get_treasury_rules()["rules"]
        contract = config.get_raw_config()["editable"]
        self.assertNotIn("treasury", contract)
        contract["params"]["sl_mult"] = 3.25
        reviewed = config.update_raw_config(self.draft(values=contract, preview=True))
        self.assertEqual(self.path.read_text(), self.original)
        saved = config.update_raw_config(self.draft(raw_text=reviewed["raw_text"], preview=False))
        self.initial["params"]["sl_mult"] = 3.25
        self.assertEqual(config_service.load_config(), self.initial)
        self.assertEqual(saved["revision"], config_revision(self.initial))
        old_rules["progression"]["close_profit_pct"] = 6
        with self.assertRaises(HTTPException) as error:
            config.update_treasury_rules(self.draft(raw_text=yaml.safe_dump(old_rules), preview=False))
        self.assertEqual(error.exception.status_code, 409)
        self.assertEqual(config_service.load_config(), self.initial)

    def test_treasury_save_never_changes_office(self):
        rules = config.get_treasury_rules()["rules"]
        rules["progression"]["close_profit_pct"] = 6
        reviewed = config.update_treasury_rules(self.draft(values=rules, preview=True))
        saved = config.update_treasury_rules(self.draft(raw_text=reviewed["raw_text"], preview=False))
        self.assertEqual(saved["rules"], rules)
        self.initial["treasury"] = rules
        self.assertEqual(config_service.load_config(), self.initial)

    def test_invalid_and_cross_scope_drafts_do_not_write(self):
        office = config.get_raw_config()["raw_text"]
        treasury = config.get_treasury_rules()["raw_text"]
        for update, raw in [
            (config.update_raw_config, "invalid: ["),
            (config.update_raw_config, office + "symbol: ETHUSDT"),
            (config.update_raw_config, office + "treasury: {}"),
            (config.update_raw_config, office.replace("leverage: 3", "leverage: 126")),
            (config.update_raw_config, office.replace("qty: null", "qty: .inf")),
            (config.update_treasury_rules, treasury + "symbol: ETHUSDT"),
            (config.update_treasury_rules, treasury.replace("close_profit_pct: 5", "close_profit_pct: -5")),
        ]:
            with self.subTest(raw=raw), self.assertRaises(HTTPException) as error:
                update(self.draft(raw_text=raw, preview=False))
            self.assertEqual(error.exception.status_code, 422)
        self.assertEqual(self.path.read_text(), self.original)


class ReloadTests(unittest.TestCase):
    @patch.object(control_channel, "emit_event")
    @patch.object(control_channel, "_update_status")
    def test_only_runtime_can_confirm_a_reload(self, status, _event):
        for revision in ["loaded", None]:
            client = Mock()
            client.lpop.side_effect = [json.dumps({"id": "cmd", "action": "restart"}), None]
            pending = []
            _, restart = control_channel.process_pending_commands(client, {}, Mock(), pending_restarts=pending)
            self.assertTrue(restart)
            self.assertEqual(pending, ["cmd"])
            self.assertEqual(status.call_args.args[2]["status"], "processing")
            control_channel.report_config_reload(client, pending, revision)
            self.assertFalse(pending)
            final = status.call_args.args[2]
            self.assertEqual(final["status"], "completed" if revision else "failed")
            self.assertEqual(final["result"]["revision"], revision)

    @patch.object(control_channel, "emit_event")
    @patch.object(control_channel, "_update_status")
    def test_reload_preserves_futures_trading_state(self, status, _event):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                client = Mock()
                client.lpop.side_effect = [json.dumps({"id": "reload", "action": "restart"}), None]
                pending = []
                initial_state = {"trading_enabled": enabled}
                save = Mock()
                state, restart = control_channel.process_pending_commands(
                    client, dict(initial_state), save, pending_restarts=pending,
                )
                self.assertTrue(restart)
                self.assertEqual(state, initial_state)
                self.assertTrue(save.called)
                for call in save.call_args_list:
                    self.assertIs(call.args[0]["trading_enabled"], enabled)
                self.assertIs(status.call_args.args[2]["trading_status"]["trading_enabled"], enabled)
                control_channel.report_config_reload(client, pending, "loaded")
                self.assertEqual(status.call_args.args[2]["status"], "completed")
                self.assertEqual(state, initial_state)
