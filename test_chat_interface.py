"""Offline AppTest coverage for the V6B dashboard chat experience."""

from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from analytics_agent import AnalyticsAgentError
from chat_interface import (
    MESSAGES_KEY,
    SUGGESTED_QUESTIONS,
)


PROJECT_DIR = Path(__file__).resolve().parent
TEST_API_KEY = "offline-chat-test-key"
SAMPLE_RESULT = {
    "answer": (
        "## Executive Summary\nAdoption is measurable in the selected scope.\n\n"
        "## Supporting Metrics\nUse the dashboard metrics for detail."
    ),
    "completion_status": "completed",
    "model_name": "offline-model",
    "model_request_count": 2,
    "tools_executed": 1,
    "tool_calls_processed": 1,
    "total_input_tokens": 40,
    "total_output_tokens": 30,
    "total_tokens": 70,
    "token_usage_complete": True,
    "response_time_seconds": 0.4,
    "trace": [
        {
            "tool": "get_cost_analysis",
            "status": "executed",
            "parameters": {
                "start_date": "2025-01-01",
                "end_date": "2025-12-31",
                "departments": ["Biostatistics"],
                "therapeutic_areas": [],
                "agents": [],
                "execution_statuses": [],
            },
            "aggregate_results": {"tool_name": "get_cost_analysis"},
        }
    ],
}


class ChatInterfaceAppTests(unittest.TestCase):
    def run_app(self, ai_status="disabled", agent_result=None, agent_error=None):
        agent_patch = patch("chat_interface.run_analytics_agent")
        agent = agent_patch.start()
        if agent_error is not None:
            agent.side_effect = agent_error
        else:
            agent.return_value = agent_result or SAMPLE_RESULT
        self.addCleanup(agent_patch.stop)
        self.addCleanup(patch.stopall)

        patches = (
            patch("chat_interface._local_ai_status", return_value=ai_status),
            patch("chat_interface._runtime_api_key", return_value=TEST_API_KEY),
            patch("insight_ui._configured_api_key", return_value=None),
            patch("insight_ui.generate_executive_insights"),
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

        at = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=30).run()
        return at, agent

    def test_initial_load_is_offline_and_suggestions_are_two_column_and_disabled(self):
        at, agent = self.run_app()
        self.assertFalse(at.exception, [exc.message for exc in at.exception])
        agent.assert_not_called()
        self.assertEqual(
            [at.button(key=f"ask_ai_suggestion_{index}").label for index in range(6)],
            list(SUGGESTED_QUESTIONS),
        )
        self.assertTrue(at.button(key="ask_ai_suggestion_0").disabled)
        self.assertTrue(at.chat_input[0].disabled)
        self.assertIn(
            "AI Value Intelligence Assistant",
            [element.value for element in at.title],
        )
        self.assertTrue(
            any("Synthetic demonstration data" in item.value for item in at.markdown)
        )

    def test_suggestion_runs_once_and_stores_scoped_history_and_activity(self):
        at, agent = self.run_app(ai_status="enabled")
        self.assertFalse(at.exception, [exc.message for exc in at.exception])
        at.button(key="ask_ai_suggestion_0").click().run()

        self.assertFalse(at.exception, [exc.message for exc in at.exception])
        agent.assert_called_once()
        question, _api_key = agent.call_args.args
        self.assertEqual(question, SUGGESTED_QUESTIONS[0])
        self.assertEqual(agent.call_args.kwargs["dashboard_response_format"], True)
        scope = agent.call_args.kwargs["filter_scope"]
        self.assertEqual(scope["departments"], [])
        self.assertEqual(scope["execution_statuses"], [])

        history = at.session_state[MESSAGES_KEY]
        self.assertEqual([message["role"] for message in history], ["user", "assistant"])
        self.assertEqual(history[0]["filter_scope"], history[1]["filter_scope"])
        self.assertEqual(history[1]["activity"]["total_tokens"], 70)
        self.assertNotIn(TEST_API_KEY, repr(at.session_state.to_dict()))
        self.assertTrue(
            any(
                getattr(expander, "label", None) == "View Agent Activity"
                for expander in at.get("expander")
            )
        )

        at.run()
        self.assertEqual(agent.call_count, 1)

    def test_chat_input_and_filter_changes_do_not_replay_old_requests(self):
        at, agent = self.run_app(ai_status="enabled")
        self.assertFalse(at.exception, [exc.message for exc in at.exception])
        at.chat_input[0].set_value("Summarize adoption in this scope.").run()

        self.assertFalse(at.exception, [exc.message for exc in at.exception])
        agent.assert_called_once()
        original_scope = at.session_state[MESSAGES_KEY][0]["filter_scope"]
        at.multiselect(key="departments").set_value(["Biostatistics"]).run()
        self.assertFalse(at.exception, [exc.message for exc in at.exception])
        self.assertEqual(agent.call_count, 1)
        history = at.session_state[MESSAGES_KEY]
        self.assertEqual(history[0]["filter_scope"], original_scope)
        self.assertEqual(history[1]["filter_scope"], original_scope)

    def test_clear_conversation_clears_history_without_request(self):
        at, agent = self.run_app(ai_status="enabled")
        at.button(key="ask_ai_suggestion_1").click().run()
        self.assertEqual(agent.call_count, 1)

        at.button(key="ask_ai_clear_conversation").click().run()

        self.assertFalse(at.exception, [exc.message for exc in at.exception])
        self.assertEqual(at.session_state[MESSAGES_KEY], [])
        self.assertEqual(agent.call_count, 1)
        self.assertTrue(at.button(key="ask_ai_suggestion_0").disabled is False)

    def test_missing_key_and_api_failure_are_reported_without_crashing(self):
        at, agent = self.run_app(ai_status="missing_key")
        self.assertFalse(at.exception, [exc.message for exc in at.exception])
        agent.assert_not_called()
        self.assertTrue(
            any("runtime API key" in item.value for item in at.warning)
        )
        self.assertTrue(at.chat_input[0].disabled)

        at, agent = self.run_app(
            ai_status="enabled",
            agent_error=AnalyticsAgentError("OpenAI request failed safely."),
        )
        at.button(key="ask_ai_suggestion_0").click().run()
        self.assertFalse(at.exception, [exc.message for exc in at.exception])
        agent.assert_called_once()
        answer = at.session_state[MESSAGES_KEY][-1]["content"]
        self.assertIn("could not complete", answer)
        self.assertNotIn(TEST_API_KEY, answer)


if __name__ == "__main__":
    unittest.main()
