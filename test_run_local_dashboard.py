"""Offline launch-safety tests for the local Streamlit wrapper."""

import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_local_dashboard
from chat_interface import LOCAL_AI_ENABLEMENT_FLAG


TEST_API_KEY = "offline-local-launch-key"


class LocalDashboardLauncherTests(unittest.TestCase):
    @patch("run_local_dashboard.subprocess.run")
    @patch("run_local_dashboard.getpass")
    def test_key_is_passed_only_through_child_environment(self, getpass_mock, run_mock):
        getpass_mock.return_value = TEST_API_KEY
        run_mock.return_value = SimpleNamespace(returncode=0)

        result = run_local_dashboard.main()

        self.assertEqual(result, 0)
        command = run_mock.call_args.args[0]
        child_environment = run_mock.call_args.kwargs["env"]
        self.assertNotIn(TEST_API_KEY, command)
        self.assertIn("--server.address=127.0.0.1", command)
        self.assertEqual(child_environment["OPENAI_API_KEY"], TEST_API_KEY)
        self.assertEqual(child_environment[LOCAL_AI_ENABLEMENT_FLAG], "1")
        self.assertEqual(run_mock.call_args.kwargs["cwd"], run_local_dashboard.PROJECT_DIR)
        self.assertFalse(run_mock.call_args.kwargs["check"])

    @patch("run_local_dashboard.subprocess.run")
    @patch("run_local_dashboard.getpass", return_value="")
    def test_empty_key_does_not_start_streamlit(self, getpass_mock, run_mock):
        self.assertEqual(run_local_dashboard.main(), 1)
        run_mock.assert_not_called()

    @patch("run_local_dashboard.getpass")
    def test_importing_launcher_does_not_prompt(self, getpass_mock):
        importlib.reload(run_local_dashboard)
        getpass_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
