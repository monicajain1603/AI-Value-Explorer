import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from openai import AuthenticationError, RateLimitError

from context_builder import build_executive_context
from insight_schemas import ExecutiveInsightReport
from llm_service import (
    DEFAULT_MODEL,
    EXECUTIVE_ANALYSIS_INSTRUCTIONS,
    LLMServiceError,
    generate_executive_insights,
)


PROJECT_DIR = Path(__file__).resolve().parent
TEST_API_KEY = "offline-test-key"
SAMPLE_CONTEXT = {
    "adoption_metrics": {"registered_users": 10, "workflow_users": 4},
    "business_value_metrics": {"observed": {"cost_usd": 1.25}},
}


def make_report() -> ExecutiveInsightReport:
    return ExecutiveInsightReport(
        executive_summary={
            "statement": "Adoption is measurable in the supplied context.",
            "metric_references": [
                {
                    "metric_id": "adoption_metrics.registered_users",
                    "value": 10,
                }
            ],
        },
        adoption_engagement_observations=[],
        operational_performance_observations=[],
        business_value_observations=[],
        business_risks=[],
        prioritized_recommendations=[
            {"priority": 1, "action": "Review adoption.", "rationale": "R1.", "metric_references": []},
            {"priority": 2, "action": "Review reliability.", "rationale": "R2.", "metric_references": []},
            {"priority": 3, "action": "Review costs.", "rationale": "R3.", "metric_references": []},
        ],
        data_limitations=[],
    )


def make_response(
    *,
    status="completed",
    parsed=None,
    output_text="",
    reason=None,
    output=None,
):
    return SimpleNamespace(
        id="resp-offline-test",
        model=DEFAULT_MODEL,
        status=status,
        output_text=output_text,
        output_parsed=parsed,
        output=output or [],
        incomplete_details=SimpleNamespace(reason=reason),
        usage=SimpleNamespace(
            input_tokens=25,
            input_tokens_details=SimpleNamespace(cached_tokens=5),
            output_tokens=80,
            total_tokens=105,
        ),
    )


class LLMServiceTests(unittest.TestCase):
    def test_context_builder_generates_nonempty_json_context(self):
        context = build_executive_context(data_dir=PROJECT_DIR)
        self.assertTrue(context)
        self.assertIn("adoption_metrics", context)
        json.dumps(context, allow_nan=False)

    @patch("llm_service.OpenAI")
    def test_importing_runner_does_not_make_an_api_request(self, openai_class):
        import run_executive_insights

        importlib.reload(run_executive_insights)
        openai_class.assert_not_called()

    @patch("llm_service.OpenAI")
    def test_structured_parse_and_response_telemetry(self, openai_class):
        client = MagicMock()
        client.responses.parse.return_value = make_response(parsed=make_report())
        openai_class.return_value = client

        result = generate_executive_insights(
            SAMPLE_CONTEXT,
            TEST_API_KEY,
            model="configurable-test-model",
            timeout_seconds=12,
            max_output_tokens=800,
        )

        openai_class.assert_called_once_with(
            api_key=TEST_API_KEY,
            max_retries=0,
            timeout=12,
        )
        client.responses.parse.assert_called_once()
        request = client.responses.parse.call_args.kwargs
        self.assertEqual(request["model"], "configurable-test-model")
        self.assertEqual(request["instructions"], EXECUTIVE_ANALYSIS_INSTRUCTIONS)
        self.assertEqual(request["reasoning"], {"effort": "none"})
        self.assertEqual(request["max_output_tokens"], 800)
        self.assertIs(request["store"], False)
        self.assertIs(request["text_format"], ExecutiveInsightReport)
        serialized_context = request["input"].split(
            "<business_context_json>\n", maxsplit=1
        )[1].split("\n</business_context_json>", maxsplit=1)[0]
        self.assertEqual(json.loads(serialized_context), SAMPLE_CONTEXT)
        self.assertEqual(result["completion_status"], "completed")
        self.assertEqual(result["model_name"], DEFAULT_MODEL)
        self.assertEqual(result["input_tokens"], 25)
        self.assertEqual(result["cached_input_tokens"], 5)
        self.assertEqual(result["output_tokens"], 80)
        self.assertEqual(result["total_tokens"], 105)
        self.assertEqual(result["response_id"], "resp-offline-test")
        self.assertEqual(
            result["structured_report"]["executive_summary"]["statement"],
            "Adoption is measurable in the supplied context.",
        )
        self.assertGreaterEqual(result["response_time_seconds"], 0)
        client.close.assert_called_once_with()

    @patch("llm_service.OpenAI")
    def test_empty_invalid_context_and_missing_credentials_fail_before_request(
        self, openai_class
    ):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            generate_executive_insights({}, TEST_API_KEY)
        with self.assertRaisesRegex(ValueError, "JSON-compatible"):
            generate_executive_insights({"not_json": object()}, TEST_API_KEY)
        with self.assertRaisesRegex(ValueError, "API key"):
            generate_executive_insights(SAMPLE_CONTEXT, "")
        openai_class.assert_not_called()

    @patch("llm_service.OpenAI")
    def test_missing_response_is_reported(self, openai_class):
        client = MagicMock()
        client.responses.parse.return_value = None
        openai_class.return_value = client

        with self.assertRaisesRegex(LLMServiceError, "returned no response"):
            generate_executive_insights(SAMPLE_CONTEXT, TEST_API_KEY)

    @patch("llm_service.OpenAI")
    def test_invalid_structured_response_is_returned_with_status(self, openai_class):
        client = MagicMock()
        client.responses.parse.return_value = make_response(
            parsed={"unexpected": "shape"}
        )
        openai_class.return_value = client

        result = generate_executive_insights(SAMPLE_CONTEXT, TEST_API_KEY)

        self.assertEqual(result["completion_status"], "invalid")
        self.assertIsNone(result["structured_report"])
        self.assertIn("schema", result["executive_report"])

    @patch("llm_service.OpenAI")
    def test_incomplete_response_is_returned_with_reason(self, openai_class):
        client = MagicMock()
        client.responses.parse.return_value = make_response(
            status="incomplete",
            output_text="Partial response",
            reason="max_output_tokens",
        )
        openai_class.return_value = client

        result = generate_executive_insights(SAMPLE_CONTEXT, TEST_API_KEY)

        self.assertEqual(result["executive_report"], "Partial response")
        self.assertEqual(result["completion_status"], "incomplete")
        self.assertEqual(result["incomplete_reason"], "max_output_tokens")

    @patch("llm_service.OpenAI")
    def test_refusal_is_returned_without_structured_report(self, openai_class):
        client = MagicMock()
        client.responses.parse.return_value = make_response(
            output=[
                SimpleNamespace(
                    type="message",
                    content=[
                        SimpleNamespace(
                            type="refusal",
                            refusal="The request was refused.",
                        )
                    ],
                )
            ]
        )
        openai_class.return_value = client

        result = generate_executive_insights(SAMPLE_CONTEXT, TEST_API_KEY)

        self.assertEqual(result["completion_status"], "refused")
        self.assertEqual(result["executive_report"], "The request was refused.")
        self.assertIsNone(result["structured_report"])

    @patch("llm_service.OpenAI")
    def test_authentication_and_rate_limit_errors_are_sanitized(
        self, openai_class
    ):
        client = MagicMock()
        openai_class.return_value = client
        mock_response = MagicMock()

        for error, message in (
            (
                AuthenticationError(
                    "offline auth error",
                    response=mock_response,
                    body=None,
                ),
                "authentication failed",
            ),
            (
                RateLimitError(
                    "offline rate error",
                    response=mock_response,
                    body=None,
                ),
                "rate limit",
            ),
        ):
            with self.subTest(message=message):
                client.responses.parse.side_effect = error
                with self.assertRaisesRegex(LLMServiceError, message) as raised:
                    generate_executive_insights(SAMPLE_CONTEXT, TEST_API_KEY)
                self.assertNotIn(TEST_API_KEY, str(raised.exception))


if __name__ == "__main__":
    unittest.main()
