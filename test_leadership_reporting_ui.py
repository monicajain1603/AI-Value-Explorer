"""Offline AppTest coverage for Leadership Reports dashboard integration."""

from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from leadership_reporting_agent import (
    LeadershipNarrative,
    NarrativeSection,
    _report_from_narrative,
    build_leadership_report_context,
)
from leadership_reporting_ui import _PREVIEW_KEY, _REPORT_KEY


PROJECT_DIR = Path(__file__).resolve().parent
TEST_API_KEY = "offline-leadership-ui-test-key"
SAMPLE_REPORT = {
    "report_review_status": "DRAFT — HUMAN REVIEW REQUIRED",
    "reporting_period": {"start_date": "2026-11-30", "end_date": "2026-12-06"},
    "comparison_period": {"start_date": "2026-11-23", "end_date": "2026-11-29"},
    "generated_at": "2026-12-07T12:00:00+00:00",
}


class LeadershipReportingAppTests(unittest.TestCase):
    def run_app(
        self,
        ai_status="disabled",
        report_result=None,
        *,
        mock_report_renderer=True,
    ):
        chat_patch = patch("chat_interface.run_analytics_agent")
        chat_agent = chat_patch.start()
        chat_agent.return_value = {}
        self.addCleanup(chat_patch.stop)

        service_patches = [
            patch("chat_interface._local_ai_status", return_value="disabled"),
            patch("chat_interface._runtime_api_key", return_value=""),
            patch("insight_ui._configured_api_key", return_value=None),
            patch("insight_ui.generate_executive_insights"),
            patch("leadership_reporting_ui._local_ai_status", return_value=ai_status),
            patch(
                "leadership_reporting_ui._runtime_api_key",
                return_value=TEST_API_KEY,
            ),
            patch("leadership_reporting_ui.run_leadership_reporting"),
        ]
        if mock_report_renderer:
            service_patches.append(patch("leadership_reporting_ui._render_report"))
        mocks = []
        for item in service_patches:
            mocks.append(item.start())
            self.addCleanup(item.stop)
        reporting_mock = mocks[-2] if mock_report_renderer else mocks[-1]
        render_mock = mocks[-1] if mock_report_renderer else None
        if report_result is not None:
            reporting_mock.return_value = report_result

        at = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=45).run()
        return at, reporting_mock, render_mock

    @staticmethod
    def make_complete_report(context):
        empty_section = NarrativeSection(
            text="No additional commentary.", metric_references=[]
        )
        narrative = LeadershipNarrative(
            executive_summary=empty_section,
            adoption_and_engagement=empty_section,
            operational_performance=empty_section,
            cost_and_business_value=empty_section,
            risks_and_exceptions=[],
            opportunities_for_improvement=[],
            recommended_leadership_actions=[],
            decisions_required=[],
            data_limitations_and_assumptions=[],
        )
        validation = {
            "validation_status": "passed",
            "unsupported_metric_references": [],
            "unavailable_metric_references": [],
            "unsupported_finding_references": [],
            "unsupported_numerical_claims": [],
        }
        return _report_from_narrative(narrative, context, validation)

    def test_initial_load_preserves_existing_tabs_and_does_not_call_ai(self):
        at, reporting, _render = self.run_app()

        self.assertFalse(at.exception, [exc.message for exc in at.exception])
        self.assertEqual(at.tabs[-1].label, "Leadership Reports")
        self.assertEqual(at.tabs[-2].label, "Ask AI")
        self.assertTrue(at.button(key="leadership_ai_report_button").disabled)
        self.assertFalse(at.button(key="leadership_metrics_preview_button").disabled)
        reporting.assert_not_called()

    def test_metrics_preview_is_python_only(self):
        at, reporting, _render = self.run_app()
        at.button(key="leadership_metrics_preview_button").click().run()

        self.assertFalse(at.exception, [exc.message for exc in at.exception])
        self.assertIsNotNone(at.session_state[_PREVIEW_KEY])
        self.assertIsNone(at.session_state[_REPORT_KEY])
        reporting.assert_not_called()
        self.assertIn("Risks and opportunities", [item.value for item in at.subheader])
        self.assertIn("Agent performance", [item.value for item in at.subheader])

    def test_ai_generation_is_explicit_and_not_repeated_by_reruns_or_filters(self):
        context = build_leadership_report_context()
        result = {
            "report": SAMPLE_REPORT,
            "context": context,
            "telemetry": {
                "model_request_count": 1,
                "analytical_functions_executed": [],
                "risk_rules_triggered": [],
            },
        }
        at, reporting, render_report = self.run_app(
            ai_status="enabled",
            report_result=result,
        )

        reporting.assert_not_called()
        at.button(key="leadership_ai_report_button").click().run()

        self.assertFalse(at.exception, [exc.message for exc in at.exception])
        reporting.assert_called_once()
        self.assertEqual(reporting.call_args.args[0], TEST_API_KEY)
        self.assertNotIn(TEST_API_KEY, repr(at.session_state.to_dict()))
        render_report.assert_called_once()

        at.run()
        at.multiselect(key="departments").set_value(["Biostatistics"]).run()

        self.assertFalse(at.exception, [exc.message for exc in at.exception])
        self.assertEqual(reporting.call_count, 1)

    def test_downloading_a_report_does_not_repeat_narrative_generation(self):
        context = build_leadership_report_context()
        result = {
            "report": self.make_complete_report(context),
            "context": context,
            "telemetry": {
                "model_request_count": 1,
                "analytical_functions_executed": [],
                "risk_rules_triggered": [],
                "model_name": "offline-test-model",
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "total_generation_time_seconds": 0.0,
            },
        }
        with (
            patch("leadership_reporting_ui.render_report_docx", return_value=b"docx"),
            patch("leadership_reporting_ui.render_report_markdown", return_value="md"),
        ):
            at, reporting, _ = self.run_app(
                ai_status="enabled",
                report_result=result,
                mock_report_renderer=False,
            )
            at.button(key="leadership_ai_report_button").click().run()

            self.assertFalse(at.exception, [exc.message for exc in at.exception])
            self.assertEqual(reporting.call_count, 1)
            at.get("download_button")[1].click().run()

        self.assertFalse(at.exception, [exc.message for exc in at.exception])
        self.assertEqual(reporting.call_count, 1)


if __name__ == "__main__":
    unittest.main()
