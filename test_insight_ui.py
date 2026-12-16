from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from insight_schemas import ExecutiveInsightReport
from insight_ui import (
    make_filter_signature,
    report_is_outdated,
    should_generate_for_signature,
)


PROJECT_DIR = Path(__file__).resolve().parent
SAMPLE_CONTEXT = {
    "adoption_metrics": {"registered_users": 10},
    "business_value_metrics": {"observed": {"cost_usd": 1.25}},
}
SAMPLE_REPORT = ExecutiveInsightReport(
    executive_summary={"statement": "Summary.", "metric_references": []},
    adoption_engagement_observations=[],
    operational_performance_observations=[],
    business_value_observations=[],
    business_risks=[],
    prioritized_recommendations=[
        {"priority": 1, "action": "First.", "rationale": "One.", "metric_references": []},
        {"priority": 2, "action": "Second.", "rationale": "Two.", "metric_references": []},
        {"priority": 3, "action": "Third.", "rationale": "Three.", "metric_references": []},
    ],
    data_limitations=[],
)
SAMPLE_RESULT = {
    "executive_report": SAMPLE_REPORT.model_dump_json(indent=2),
    "structured_report": SAMPLE_REPORT.model_dump(mode="json"),
    "model_name": "offline-model",
    "input_tokens": 100,
    "cached_input_tokens": 20,
    "output_tokens": 200,
    "total_tokens": 300,
    "response_time_seconds": 0.25,
    "response_id": "offline-response",
    "completion_status": "completed",
}


class InsightUIStateTests(unittest.TestCase):
    def test_filter_changes_mark_report_outdated(self):
        original = make_filter_signature({"department": ["R&D"], "period": "Q1"})
        changed = make_filter_signature({"department": ["R&D"], "period": "Q2"})
        self.assertFalse(report_is_outdated({"report": True}, original, original))
        self.assertTrue(report_is_outdated({"report": True}, original, changed))

    def test_same_filter_report_blocks_accidental_duplicate_request(self):
        self.assertFalse(
            should_generate_for_signature(
                {"report": True},
                "same",
                "same",
            )
        )
        self.assertTrue(
            should_generate_for_signature(
                {"report": True},
                "old",
                "new",
            )
        )
        self.assertFalse(
            should_generate_for_signature(
                None,
                None,
                "new",
                request_in_progress=True,
            )
        )

    @patch("insight_ui.generate_executive_insights")
    @patch("insight_ui.build_executive_context", return_value=SAMPLE_CONTEXT)
    @patch("insight_ui._configured_api_key", return_value=None)
    def test_app_is_opt_in_and_repeated_generation_is_guarded(
        self,
        api_key_resolver,
        context_builder,
        generate_insights,
    ):
        generate_insights.return_value = SAMPLE_RESULT
        at = AppTest.from_file(
            str(PROJECT_DIR / "app.py"),
            default_timeout=20,
        ).run()
        self.assertFalse(at.exception, [error.message for error in at.exception])
        self.assertTrue(at.button(key="generate_ai_insights").disabled)
        api_key_resolver.assert_not_called()
        generate_insights.assert_not_called()

        at.checkbox(key="ai_live_enabled").check().run()
        self.assertFalse(at.exception)
        api_key_resolver.assert_not_called()

        at.button(key="generate_ai_insights").click().run()
        self.assertFalse(at.exception, [error.message for error in at.exception])
        self.assertTrue(at.error)
        api_key_resolver.assert_called_once_with()
        generate_insights.assert_not_called()
        context_builder.assert_not_called()

        api_key_resolver.return_value = "offline-test-key"
        at.button(key="generate_ai_insights").click().run()
        self.assertFalse(at.exception, [error.message for error in at.exception])
        context_builder.assert_called_once()
        generate_insights.assert_called_once()

        at.run()
        self.assertEqual(generate_insights.call_count, 1)
        at.button(key="generate_ai_insights").click().run()
        self.assertEqual(generate_insights.call_count, 1)

        at.multiselect(key="departments").set_value(["Biostatistics"]).run()
        self.assertTrue(
            any("outdated" in item.value.lower() for item in at.warning)
        )
        self.assertEqual(generate_insights.call_count, 1)
        at.button(key="generate_ai_insights").click().run()
        self.assertEqual(generate_insights.call_count, 2)
        self.assertEqual(
            context_builder.call_args.kwargs["departments"],
            ["Biostatistics"],
        )


if __name__ == "__main__":
    unittest.main()
