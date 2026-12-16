"""Offline tests for report Markdown and Word document exports."""

from io import BytesIO
import unittest
import zipfile

from reporting_exports import render_report_docx, render_report_markdown


SAMPLE_REPORT = {
    "report_title": "AI Platform Leadership Intelligence Report",
    "report_review_status": "DRAFT — HUMAN REVIEW REQUIRED",
    "reporting_frequency": "Weekly",
    "reporting_period": {"start_date": "2026-03-09", "end_date": "2026-03-15"},
    "comparison_period": {"start_date": "2026-03-02", "end_date": "2026-03-08"},
    "generated_at": "2026-03-16T12:00:00+00:00",
    "synthetic_data_disclaimer": "Synthetic demonstration data only; human review required.",
    "executive_summary": "Adoption and reliability are summarized for review.",
    "leadership_kpi_scorecard": [
        {
            "metric": "Workflow success rate",
            "current_value": 90.0,
            "comparison_value": 88.0,
            "change": {
                "absolute_change": 2.0,
                "percentage_change": None,
                "change_type": "percentage_points",
            },
            "unit": "percent",
        }
    ],
    "adoption_and_engagement": {
        "narrative": "Adoption follows the dashboard definition.",
        "current_metrics": {"registered_users": 10},
        "comparison_metrics": {"registered_users": 9},
    },
    "operational_performance": {
        "narrative": "Reliability is based on filtered attempts.",
        "current_metrics": {},
        "comparison_metrics": {},
    },
    "cost_and_business_value": {
        "narrative": "Productivity is modeled, not cash savings.",
        "current_metrics": {},
        "comparison_metrics": {},
    },
    "agent_performance": {
        "minimum_executions_for_ranking": 10,
        "highest_performing_agent": None,
        "lowest_performing_agent": None,
        "agents": [],
    },
    "risks_and_exceptions": [],
    "opportunities_for_improvement": [],
    "recommended_leadership_actions": [
        {
            "priority": 1,
            "action": "Review adoption definitions.",
            "rationale": "Confirm scope before making decisions.",
            "supporting_metric_ids": ["period_metrics.current.adoption_metrics.workflow_adoption_percent"],
            "supporting_finding_ids": [],
        }
    ],
    "decisions_required": ["Confirm whether thresholds need review."],
    "data_limitations_and_assumptions": ["All source data is synthetic."],
    "numerical_validation": {"validation_status": "passed"},
}


class ReportingExportTests(unittest.TestCase):
    def test_markdown_export_contains_draft_status_and_core_sections(self):
        markdown = render_report_markdown(SAMPLE_REPORT)

        self.assertIn("DRAFT — HUMAN REVIEW REQUIRED", markdown)
        self.assertIn("Synthetic demonstration data only", markdown)
        self.assertIn("## Leadership KPI scorecard", markdown)
        self.assertIn("## Recommended leadership actions", markdown)
        self.assertIn("## Data limitations and assumptions", markdown)

    def test_word_export_is_a_valid_in_memory_docx_with_draft_status(self):
        payload = render_report_docx(SAMPLE_REPORT)
        stream = BytesIO(payload)

        self.assertTrue(zipfile.is_zipfile(stream))
        with zipfile.ZipFile(stream) as document:
            xml = document.read("word/document.xml").decode("utf-8")

        self.assertIn("DRAFT", xml)
        self.assertIn("HUMAN REVIEW REQUIRED", xml)
        self.assertIn("Synthetic demonstration data only", xml)
        self.assertIn("Leadership KPI scorecard", xml)


if __name__ == "__main__":
    unittest.main()
