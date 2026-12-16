"""Offline tests for the leadership reporting LLM workflow."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from leadership_reporting_agent import (
    build_leadership_report_context,
    generate_leadership_report,
    run_leadership_reporting,
)


TEST_API_KEY = "offline-reporting-test-key"


def valid_narrative(context):
    adoption_id = (
        "period_metrics.current.adoption_metrics.workflow_adoption_percent"
    )
    success_id = (
        "period_metrics.current.performance_metrics.workflow_success_rate_percent"
    )
    hours_id = (
        "period_metrics.current.business_value_metrics.estimated_net_human_hours_saved"
    )
    return {
        "executive_summary": {
            "text": "The reporting periods provide a measured view of adoption and reliability.",
            "metric_references": [adoption_id],
        },
        "adoption_and_engagement": {
            "text": "Adoption is cumulative through each period end and uses registered users as its denominator.",
            "metric_references": [adoption_id],
        },
        "operational_performance": {
            "text": "Operational reliability is assessed using all filtered workflow attempts.",
            "metric_references": [success_id],
        },
        "cost_and_business_value": {
            "text": "Productivity outputs are modeled opportunities rather than verified cash savings.",
            "metric_references": [hours_id],
        },
        "risks_and_exceptions": [],
        "opportunities_for_improvement": [],
        "recommended_leadership_actions": [
            {
                "action": "Review the adoption denominator and scope with business owners.",
                "rationale": "Confirm the population definition before interpreting adoption.",
                "supporting_metric_ids": [adoption_id],
                "supporting_finding_ids": [],
            },
            {
                "action": "Review workflow failures and timeouts with platform operators.",
                "rationale": "Use the operational scorecard to identify a targeted follow-up.",
                "supporting_metric_ids": [success_id],
                "supporting_finding_ids": [],
            },
            {
                "action": "Validate productivity assumptions with finance and R&D leads.",
                "rationale": "Modeled productivity is not verified financial savings.",
                "supporting_metric_ids": [hours_id],
                "supporting_finding_ids": [],
            },
        ],
        "decisions_required": [
            "Confirm whether the illustrative reporting thresholds should be reviewed."
        ],
        "data_limitations_and_assumptions": [
            {
                "text": "Source date coverage is inferred from available records rather than an extraction watermark.",
                "metric_references": [],
            }
        ],
    }


def completed_response(narrative):
    return SimpleNamespace(
        status="completed",
        model="offline-model",
        id="resp-offline",
        usage=SimpleNamespace(input_tokens=321, output_tokens=210, total_tokens=531),
        output_parsed=narrative,
    )


class LeadershipReportingAgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = build_leadership_report_context()

    @patch("leadership_reporting_agent.OpenAI")
    def test_successful_report_uses_one_structured_non_stored_request(self, openai_mock):
        client = openai_mock.return_value
        client.responses.parse.return_value = completed_response(
            valid_narrative(self.context)
        )

        result = generate_leadership_report(self.context, TEST_API_KEY)

        client.responses.parse.assert_called_once()
        request = client.responses.parse.call_args.kwargs
        self.assertEqual(request["model"], "gpt-6-luna")
        self.assertFalse(request["store"])
        self.assertEqual(request["max_output_tokens"], 1000)
        self.assertEqual(openai_mock.call_args.kwargs["max_retries"], 0)
        self.assertEqual(result["telemetry"]["model_request_count"], 1)
        self.assertEqual(result["telemetry"]["input_tokens"], 321)
        self.assertEqual(result["telemetry"]["output_tokens"], 210)
        self.assertEqual(result["telemetry"]["total_tokens"], 531)
        self.assertEqual(
            result["validation"]["validation_status"],
            "passed",
        )
        self.assertEqual(
            result["report"]["report_review_status"],
            "DRAFT — HUMAN REVIEW REQUIRED",
        )
        self.assertNotIn(TEST_API_KEY, repr(result))
        client.close.assert_called_once()

    @patch("leadership_reporting_agent.OpenAI")
    def test_unsupported_numeric_claim_is_flagged_for_human_review(self, openai_mock):
        narrative = valid_narrative(self.context)
        narrative["executive_summary"]["text"] = (
            "The workflow success rate is 99%."
        )
        narrative["executive_summary"]["metric_references"] = [
            "period_metrics.current.performance_metrics.workflow_success_rate_percent"
        ]
        client = openai_mock.return_value
        client.responses.parse.return_value = completed_response(narrative)

        result = generate_leadership_report(self.context, TEST_API_KEY)

        self.assertEqual(result["validation"]["validation_status"], "needs_human_review")
        self.assertTrue(result["validation"]["unsupported_numerical_claims"])
        self.assertEqual(client.responses.parse.call_count, 1)

    @patch("leadership_reporting_agent.OpenAI")
    def test_unsupported_metric_reference_is_flagged(self, openai_mock):
        narrative = valid_narrative(self.context)
        narrative["executive_summary"]["metric_references"] = ["metrics.not_available"]
        client = openai_mock.return_value
        client.responses.parse.return_value = completed_response(narrative)

        result = generate_leadership_report(self.context, TEST_API_KEY)

        self.assertIn(
            "metrics.not_available",
            result["validation"]["unsupported_metric_references"],
        )
        self.assertEqual(result["validation"]["validation_status"], "needs_human_review")

    @patch("leadership_reporting_agent.OpenAI")
    def test_incomplete_response_is_not_returned_as_a_report(self, openai_mock):
        client = openai_mock.return_value
        client.responses.parse.return_value = SimpleNamespace(
            status="incomplete",
            model="offline-model",
            id="resp-incomplete",
            usage=SimpleNamespace(input_tokens=12, output_tokens=3, total_tokens=15),
            output_parsed=None,
        )

        result = generate_leadership_report(self.context, TEST_API_KEY)

        self.assertIsNone(result["report"])
        self.assertEqual(result["telemetry"]["completion_status"], "incomplete")
        self.assertEqual(result["telemetry"]["model_request_count"], 1)

    @patch("leadership_reporting_agent.OpenAI")
    def test_refused_response_is_not_returned_as_a_report(self, openai_mock):
        client = openai_mock.return_value
        client.responses.parse.return_value = SimpleNamespace(
            status="completed",
            model="offline-model",
            id="resp-refused",
            usage=None,
            output=[
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="refusal", refusal="Refused")],
                )
            ],
            output_parsed=None,
        )

        result = generate_leadership_report(self.context, TEST_API_KEY)

        self.assertIsNone(result["report"])
        self.assertEqual(result["telemetry"]["completion_status"], "refused")

    @patch("leadership_reporting_agent.OpenAI")
    def test_invalid_context_and_missing_credentials_do_not_call_openai(
        self, openai_mock
    ):
        with self.assertRaises(ValueError):
            generate_leadership_report(self.context, "")
        with self.assertRaises(ValueError):
            generate_leadership_report({"not_json": object()}, TEST_API_KEY)

        openai_mock.assert_not_called()

    @patch("leadership_reporting_agent.OpenAI")
    def test_reusable_workflow_calculates_context_then_makes_one_request(
        self, openai_mock
    ):
        client = openai_mock.return_value
        client.responses.parse.return_value = completed_response(
            valid_narrative(self.context)
        )

        result = run_leadership_reporting(TEST_API_KEY)

        client.responses.parse.assert_called_once()
        self.assertEqual(result["telemetry"]["model_request_count"], 1)
        self.assertTrue(result["context"]["period_metrics"]["current"])
        self.assertIn(
            "detect_risks_and_opportunities",
            result["telemetry"]["analytical_functions_executed"],
        )
        self.assertGreaterEqual(
            result["telemetry"]["total_generation_time_seconds"], 0
        )


if __name__ == "__main__":
    unittest.main()
