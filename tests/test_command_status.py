import sys
import unittest
from unittest.mock import Mock, patch

with patch.dict(sys.modules, {"redis": Mock()}):
    from api.services import command_service


class CommandStatusTests(unittest.TestCase):
    @patch.object(command_service, "_client")
    def test_timeout_is_not_a_confirmed_failure(self, client):
        row = {"action": "close_position", "updated_at": "2001-01-01T00:00:00Z"}
        read = client.return_value.hgetall
        for status in ("pending", "processing"):
            read.return_value = {**row, "status": status}
            result = command_service.get_command_status("id")
            self.assertEqual(result["status"], "failed")
            self.assertTrue(result["confirmation_expired"])

        for status in ("completed", "failed"):
            read.return_value = {**row, "status": status, "message": "bot response"}
            self.assertEqual(command_service.get_command_status("id"), {**row, "status": status, "message": "bot response"})
