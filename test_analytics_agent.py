"""Offline tests for the V6A analytical tools, registry, and agent loop."""

import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from openai import AuthenticationError

import analytics_tools
from adoption_metrics import calculate_adoption_analytics, load_adoption_data
from analytics_agent import (
    ANALYTICS_AGENT_INSTRUCTIONS,
    AnalyticsAgentError,
    _apply_filter_scope,
    run_analytics_agent,
)
from context_builder import PROJECT_DIR
from adoption_metrics import load_adoption_data
from tool_registry import (
    TOOL_ALLOWLIST,
    TOOL_SCHEMAS,
    ToolRegistryError,
    execute_analytics_tool,
    validate_tool_arguments,
)


TEST_API_KEY = "offline-only-test-key"


def valid_arguments(**overrides):
    arguments = {
        "start_date": None,
        "end_date": None,
        "departments": [],
        "therapeutic_areas": [],
        "agents": [],
        "execution_statuses": [],
    }
    scenario = overrides.pop("scenario", False)
    if scenario:
        assumption_names = (
            (
                "hourly_cost_usd",
                "productivity_realization_percent",
                "additional_review_percent",
            )
            if scenario == "comparison"
            else (
                "hourly_cost_usd",
                "productivity_realization_percent",
                "additional_review_percent",
                "ai_cost_multiplier",
                "platform_cost_usd",
            )
        )
        arguments.update(
            {name: None for name in assumption_names}
        )
    arguments.update(overrides)
    return arguments


def function_call(name, call_id, arguments):
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(arguments),
    }


def response(*, output=None, text="", status="completed", input_tokens=10, output_tokens=5):
    return SimpleNamespace(
        id="offline-response",
        model="gpt-6-luna",
        status=status,
        output=output or [],
        output_text=text,
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        ),
    )


class AnalyticsToolTests(unittest.TestCase):
    def metric_value(self, result, name):
        return result["metrics"][name]["value"]

    def test_original_execution_baseline_matches_existing_dataset(self):
        result = execute_analytics_tool(
            "get_cost_analysis", valid_arguments()
        )
        self.assertEqual(self.metric_value(result, "total_executions"), 2000)
        self.assertEqual(self.metric_value(result, "successful_executions"), 1728)
        self.assertEqual(self.metric_value(result, "success_rate_percent"), 86.4)

    def test_adoption_counts_match_dashboard_calculation(self):
        source = load_adoption_data(PROJECT_DIR)
        dashboard = calculate_adoption_analytics(
            source,
            source.executions["Execution Date"].min().normalize(),
            source.executions["Execution Date"].max().normalize(),
        )["summary"]
        result = execute_analytics_tool("get_adoption_metrics", valid_arguments())
        self.assertEqual(
            self.metric_value(result, "adoption_metrics.registered_users"),
            dashboard["registered_users"],
        )
        self.assertEqual(
            self.metric_value(result, "adoption_metrics.workflow_adoption_percent"),
            dashboard["workflow_adoption_pct"],
        )

    def test_tool_schemas_are_strict_and_allowlist_is_exact(self):
        self.assertEqual(set(TOOL_ALLOWLIST), {item["name"] for item in TOOL_SCHEMAS})
        for schema in TOOL_SCHEMAS:
            self.assertIs(schema["strict"], True)
            self.assertIs(schema["parameters"]["additionalProperties"], False)
            self.assertEqual(
                set(schema["parameters"]["properties"]),
                set(schema["parameters"]["required"]),
            )
        self.assertEqual(len(TOOL_ALLOWLIST), 6)

    def test_unknown_tools_and_invalid_arguments_are_rejected(self):
        with self.assertRaisesRegex(ToolRegistryError, "Unknown analytics tool"):
            execute_analytics_tool("run_shell", "{}")
        with self.assertRaisesRegex(ToolRegistryError, "Unexpected tool arguments"):
            validate_tool_arguments(
                "get_cost_analysis",
                {**valid_arguments(), "file_path": "users.csv"},
            )
        with self.assertRaisesRegex(ToolRegistryError, "Unsupported value.*agents"):
            validate_tool_arguments(
                "get_cost_analysis",
                valid_arguments(agents=["not-a-real-agent"]),
            )
        with self.assertRaisesRegex(ToolRegistryError, "(?i)both"):
            validate_tool_arguments(
                "get_cost_analysis",
                valid_arguments(start_date="2026-01-01"),
            )
        with self.assertRaisesRegex(ToolRegistryError, "finite"):
            validate_tool_arguments(
                "get_business_value",
                valid_arguments(
                    scenario=True,
                    hourly_cost_usd=10**10000,
                ),
            )
        with self.assertRaisesRegex(ToolRegistryError, "date"):
            validate_tool_arguments(
                "get_cost_analysis",
                valid_arguments(start_date="9999-12-31", end_date="9999-12-31"),
            )

    def test_empty_dataset_returns_null_rates_without_division_errors(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            headers = {
                "users.csv": [
                    "User ID", "Department", "Therapeutic Area", "Registration Date",
                    "User Role", "Region", "Access Status",
                ],
                "login_events.csv": [
                    "Login ID", "User ID", "Login Timestamp",
                    "Session ID", "Session Duration Minutes", "Device Type",
                ],
                "usage_data.csv": [
                    "Execution ID", "Execution Date", "User ID", "Department",
                    "Therapeutic Area", "Agent Name", "Workflow Name",
                    "Execution Status", "Input Tokens", "Output Tokens",
                    "Execution Time in Seconds", "Estimated Manual Effort in Minutes",
                    "Human Review Time in Minutes", "AI Execution Cost in USD",
                    "User Satisfaction Rating",
                ],
            }
            for name, columns in headers.items():
                import pandas as pd

                pd.DataFrame(columns=columns).to_csv(root / name, index=False)
            with patch.object(analytics_tools, "PROJECT_DIR", root):
                result = analytics_tools.get_cost_analysis(**valid_arguments())
        self.assertEqual(self.metric_value(result, "total_executions"), 0)
        self.assertIsNone(self.metric_value(result, "success_rate_percent"))
        self.assertIsNone(self.metric_value(result, "cost_per_successful_execution_usd"))
        json.dumps(result, allow_nan=False)

    def test_compare_agents_does_not_allocate_platform_cost_or_report_agent_roi(self):
        result = execute_analytics_tool(
            "compare_ai_agents", valid_arguments(scenario="comparison")
        )
        self.assertIsNone(
            result["metrics"]["platform_operating_cost_allocation"]["value"]
        )
        rows = result["metrics"]["by_agent"]["value"]
        self.assertTrue(rows)
        for row in rows:
            self.assertNotIn("estimated_net_business_value_usd", row["metrics"])
            self.assertNotIn("estimated_roi_percent", row["metrics"])

    def test_results_are_aggregate_only(self):
        result = execute_analytics_tool(
            "get_platform_overview", valid_arguments()
        )
        serialized = json.dumps(result)
        for sensitive_column in ("User ID", "Execution ID", "Session ID", "Email"):
            self.assertNotIn(sensitive_column, serialized)
        self.assertEqual(result["assumptions"][0].startswith("Business value"), True)


class AnalyticsAgentTests(unittest.TestCase):
    def test_dashboard_filter_scope_is_applied_and_conflicts_are_rejected(self):
        source = load_adoption_data(PROJECT_DIR)
        dates = source.executions["Execution Date"]
        departments = sorted(source.users["Department"].dropna().unique())
        scope = {
            "start_date": dates.min().date().isoformat(),
            "end_date": dates.max().date().isoformat(),
            "departments": [departments[0]],
            "therapeutic_areas": [],
            "agents": [],
            "execution_statuses": [],
        }
        scoped = _apply_filter_scope(
            "get_cost_analysis",
            valid_arguments(),
            scope,
        )
        self.assertEqual(scoped["departments"], [departments[0]])
        self.assertEqual(scoped["start_date"], scope["start_date"])
        self.assertEqual(scoped["end_date"], scope["end_date"])
        with self.assertRaisesRegex(ToolRegistryError, "conflicts"):
            _apply_filter_scope(
                "get_cost_analysis",
                valid_arguments(departments=[departments[-1]]),
                scope,
            )

    @patch("analytics_agent.OpenAI")
    def test_single_tool_call_then_final_answer_preserves_response_items(self, openai_class):
        client = MagicMock()
        first_output = function_call(
            "get_cost_analysis", "call_cost", valid_arguments()
        )
        client.responses.create.side_effect = [
            response(output=[first_output], input_tokens=11, output_tokens=3),
            response(text="Executive Answer: Costs are summarized from the filtered execution data.", input_tokens=13, output_tokens=17),
        ]
        openai_class.return_value = client

        result = run_analytics_agent("Summarize execution costs.", TEST_API_KEY)

        self.assertEqual(result["completion_status"], "completed")
        self.assertEqual(result["tools_executed"], 1)
        self.assertEqual(result["model_request_count"], 2)
        self.assertEqual(result["total_input_tokens"], 24)
        self.assertEqual(result["total_output_tokens"], 20)
        self.assertEqual(result["total_tokens"], 44)
        self.assertIn("Costs are summarized", result["answer"])
        client.responses.create.assert_called()
        first_request = client.responses.create.call_args_list[0].kwargs
        self.assertEqual(first_request["instructions"], ANALYTICS_AGENT_INSTRUCTIONS)
        self.assertEqual(first_request["reasoning"], {"effort": "none"})
        self.assertIs(first_request["store"], False)
        self.assertEqual(first_request["model"], "gpt-6-luna")
        second_input = client.responses.create.call_args_list[1].kwargs["input"]
        self.assertIn(first_output, second_input)
        function_output = next(
            item for item in second_input
            if item.get("type") == "function_call_output"
        )
        self.assertEqual(function_output["call_id"], "call_cost")
        self.assertEqual(json.loads(function_output["output"])["tool_name"], "get_cost_analysis")
        client.close.assert_called_once_with()

    @patch("analytics_agent.OpenAI")
    def test_multiple_tool_calls_are_executed_and_token_usage_is_aggregated(self, openai_class):
        client = MagicMock()
        first = function_call("get_adoption_metrics", "call_adoption", valid_arguments())
        second = function_call("get_cost_analysis", "call_cost", valid_arguments())
        client.responses.create.side_effect = [
            response(output=[first, second], input_tokens=4, output_tokens=2),
            response(text="Executive Answer: See the two aggregate analyses.", input_tokens=6, output_tokens=3),
        ]
        openai_class.return_value = client

        result = run_analytics_agent("Compare adoption and costs.", TEST_API_KEY)

        self.assertEqual(result["tools_executed"], 2)
        self.assertEqual([entry["tool"] for entry in result["trace"]], [
            "get_adoption_metrics", "get_cost_analysis"
        ])
        self.assertEqual(result["total_input_tokens"], 10)
        self.assertEqual(result["total_output_tokens"], 5)
        self.assertEqual(result["total_tokens"], 15)

    @patch("analytics_agent.OpenAI")
    def test_invalid_parameters_and_unknown_tools_are_rejected_without_execution(self, openai_class):
        client = MagicMock()
        invalid = function_call(
            "get_cost_analysis",
            "call_invalid",
            {**valid_arguments(), "arbitrary_file": "users.csv"},
        )
        unknown = function_call("execute_python", "call_unknown", valid_arguments())
        client.responses.create.side_effect = [
            response(output=[invalid, unknown]),
            response(text="I could not safely execute those unapproved requests."),
        ]
        openai_class.return_value = client

        result = run_analytics_agent("Run unsupported calculations.", TEST_API_KEY)

        self.assertEqual(result["tools_executed"], 0)
        self.assertEqual([entry["status"] for entry in result["trace"]], [
            "rejected", "rejected"
        ])
        self.assertTrue(all(entry["parameters"] is None for entry in result["trace"]))
        second_input = client.responses.create.call_args_list[1].kwargs["input"]
        outputs = [
            item for item in second_input if item.get("type") == "function_call_output"
        ]
        self.assertEqual(len(outputs), 2)
        self.assertEqual(
            json.loads(outputs[0]["output"])["error"].startswith("Unexpected tool arguments"),
            True,
        )
        self.assertIn("Unknown analytics tool", json.loads(outputs[1]["output"])["error"])

    @patch("analytics_agent.OpenAI")
    def test_tool_execution_limit_is_enforced(self, openai_class):
        client = MagicMock()
        call_one = function_call("get_cost_analysis", "call_one", valid_arguments())
        call_two = function_call("get_cost_analysis", "call_two", valid_arguments())
        client.responses.create.side_effect = [
            response(output=[call_one]),
            response(output=[call_two]),
        ]
        openai_class.return_value = client

        result = run_analytics_agent(
            "Analyze execution costs.",
            TEST_API_KEY,
            max_tool_executions=1,
        )

        self.assertEqual(result["completion_status"], "execution_limit")
        self.assertEqual(result["tools_executed"], 1)
        self.assertEqual(result["tool_calls_processed"], 1)

    @patch("analytics_agent.OpenAI")
    def test_request_limit_is_enforced(self, openai_class):
        client = MagicMock()
        client.responses.create.return_value = response(
            output=[function_call("get_cost_analysis", "call_one", valid_arguments())]
        )
        openai_class.return_value = client

        result = run_analytics_agent(
            "Analyze costs.",
            TEST_API_KEY,
            max_model_requests=1,
        )

        self.assertEqual(result["completion_status"], "request_limit")
        self.assertEqual(result["model_request_count"], 1)
        client.responses.create.assert_called_once()

    @patch("analytics_agent.OpenAI")
    def test_unsupported_question_can_finish_without_tools(self, openai_class):
        client = MagicMock()
        client.responses.create.return_value = response(
            text="The supplied data cannot establish scientific quality; please clarify the measure you need."
        )
        openai_class.return_value = client

        result = run_analytics_agent(
            "Does this prove scientific quality?", TEST_API_KEY
        )

        self.assertEqual(result["completion_status"], "completed")
        self.assertEqual(result["tools_executed"], 0)
        self.assertIn("cannot establish scientific quality", result["answer"])

    @patch("analytics_agent.OpenAI")
    def test_incomplete_and_refused_responses_are_reported(self, openai_class):
        client = MagicMock()
        client.responses.create.side_effect = [
            response(status="incomplete", text="Partial answer"),
            response(
                status="completed",
                output=[{"type": "refusal", "refusal": "Request refused."}],
            ),
        ]
        openai_class.return_value = client
        incomplete = run_analytics_agent("Question one", TEST_API_KEY)
        refused = run_analytics_agent("Question two", TEST_API_KEY)
        self.assertEqual(incomplete["completion_status"], "incomplete")
        self.assertEqual(incomplete["answer"], "Partial answer")
        self.assertEqual(refused["completion_status"], "refused")
        self.assertEqual(refused["answer"], "Request refused.")

    @patch("analytics_agent.OpenAI")
    def test_authentication_errors_are_sanitized(self, openai_class):
        client = MagicMock()
        client.responses.create.side_effect = AuthenticationError(
            "offline auth error", response=MagicMock(), body=None
        )
        openai_class.return_value = client
        with self.assertRaisesRegex(AnalyticsAgentError, "authentication failed") as raised:
            run_analytics_agent("Question", TEST_API_KEY)
        self.assertNotIn(TEST_API_KEY, str(raised.exception))

    @patch("openai.OpenAI")
    def test_importing_runner_and_manual_smoke_test_does_not_request_api(self, openai_class):
        import run_analytics_agent
        import test_llm

        importlib.reload(run_analytics_agent)
        importlib.reload(test_llm)
        openai_class.assert_not_called()

    @patch("analytics_agent.OpenAI")
    def test_missing_credentials_fail_before_client_creation(self, openai_class):
        with self.assertRaisesRegex(ValueError, "API key"):
            run_analytics_agent("Question", "")
        openai_class.assert_not_called()

    @patch("analytics_agent.OpenAI")
    def test_questions_with_identifiers_or_credentials_are_not_sent(self, openai_class):
        for question in (
            "Look up user ID 123.",
            "What happened for person@example.org?",
            "Use this key sk-" + "example123456789012345.",
        ):
            with self.subTest(question=question):
                with self.assertRaisesRegex(ValueError, "aggregate analytics"):
                    run_analytics_agent(question, TEST_API_KEY)
        openai_class.assert_not_called()


if __name__ == "__main__":
    unittest.main()
