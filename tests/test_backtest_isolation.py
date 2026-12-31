import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]


class BacktestIsolationTests(unittest.TestCase):
    def test_compose_research_boundary(self):
        compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
        stand = yaml.safe_load((ROOT / "docker-compose.stand.yml").read_text())
        research = compose["services"]["backtest"]
        self.assertNotIn("depends_on", research)
        self.assertNotIn("env_file", research)
        self.assertEqual(research["networks"], ["research"])
        for name, service in compose["services"].items():
            if name != "backtest":
                self.assertNotIn("research", service.get("networks", []))
        self.assertEqual(set(research["environment"]), {
            "SCROOGE_RUNTIME_MODE", "SCROOGE_CONFIG_PATH", "SCROOGE_BACKTEST_ROOT",
            "SCROOGE_PUSH_ENABLED",
        })
        self.assertEqual(research["environment"]["SCROOGE_RUNTIME_MODE"], "backtest")
        self.assertEqual(research["environment"]["SCROOGE_PUSH_ENABLED"], "0")
        self.assertIn("scrooge_research:/runtime", research["volumes"])
        self.assertNotIn("scrooge_runtime:/runtime", research["volumes"])
        self.assertIn("./config/backtest.yaml:/runtime/config.backtest.yaml:ro", research["volumes"])
        self.assertEqual(stand["services"]["backtest"]["volumes"], ["./backtest_runtime:/runtime"])

    def run_isolated(self, config, script):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(PATH=os.environ["PATH"], HOME=tmp, PYTHONPATH=str(ROOT),
                       SCROOGE_CONFIG_PATH=str(config), SCROOGE_RUNTIME_MODE="backtest",
                       SCROOGE_DB_PATH=str(Path(tmp) / "test.sqlite3"),
                       BINANCE_API_KEY="dummy", BINANCE_API_SECRET="dummy")
            result = subprocess.run([sys.executable, "-B", "-c", script], cwd=tmp,
                                    env=env, text=True, capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_rejects_live_before_startup(self):
        self.run_isolated(ROOT / "config/live.yaml", """
from bot.runtime import load_config
try:
    load_config()
except ValueError as exc:
    assert 'live: false' in str(exc)
else:
    raise AssertionError('Live configuration accepted in research mode')
""")

    def test_replay_uses_anonymous_client_even_with_inherited_keys(self):
        self.run_isolated(ROOT / "config/backtest.yaml", """
import runpy
from unittest.mock import patch, ANY
with patch('core.binance_retry.create_binance_client') as client, \\
     patch('dotenv.load_dotenv') as dotenv, patch('backtest.runner.run_backtest') as replay:
    runpy.run_module('bot.runtime', run_name='__main__')
    client.assert_called_once_with(None, None, logger=ANY, ping=False)
    dotenv.assert_not_called()
    replay.assert_called_once()
""")
