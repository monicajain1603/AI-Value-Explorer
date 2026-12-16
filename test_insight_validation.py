import unittest

from insight_validation import validate_executive_report


def build_report(metric_id="adoption_metrics.registered_users", value=500):
    return {
        "executive_summary": {
            "statement": "Registered user count is supplied.",
            "metric_references": [{"metric_id": metric_id, "value": value}],
        },
        "adoption_engagement_observations": [],
        "operational_performance_observations": [],
        "business_value_observations": [],
        "business_risks": [],
        "prioritized_recommendations": [
            {"priority": 1, "action": "First.", "rationale": "One.", "metric_references": []},
            {"priority": 2, "action": "Second.", "rationale": "Two.", "metric_references": []},
            {"priority": 3, "action": "Third.", "rationale": "Three.", "metric_references": []},
        ],
        "data_limitations": [],
    }


class InsightValidationTests(unittest.TestCase):
    def setUp(self):
        self.context = {
            "adoption_metrics": {
                "registered_users": 500,
                "workflow_adoption_percent": 60.0,
                "monthly_retention_rate_percent": None,
            },
            "performance_metrics": {"success_rate_percent": 86.4},
        }

    def test_exact_metric_reference_and_value_pass(self):
        result = validate_executive_report(build_report(), self.context)
        self.assertTrue(result.schema_valid)
        self.assertFalse(result.has_warnings)

    def test_missing_metric_identifier_is_flagged(self):
        result = validate_executive_report(
            build_report("adoption_metrics.nonexistent", 500),
            self.context,
        )
        self.assertEqual(
            result.unsupported_references,
            ("adoption_metrics.nonexistent",),
        )

    def test_numeric_mismatch_is_flagged(self):
        result = validate_executive_report(
            build_report(value=501),
            self.context,
        )
        self.assertEqual(len(result.numerical_inconsistencies), 1)

    def test_null_metric_is_available_as_a_reference_but_marked_unavailable(self):
        report = build_report(
            "adoption_metrics.monthly_retention_rate_percent",
            None,
        )
        result = validate_executive_report(report, self.context)
        self.assertEqual(
            result.unavailable_references,
            ("adoption_metrics.monthly_retention_rate_percent",),
        )
        self.assertFalse(result.numerical_inconsistencies)

    def test_invalid_structure_is_rejected(self):
        result = validate_executive_report({"executive_summary": "wrong"}, self.context)
        self.assertFalse(result.schema_valid)
        self.assertTrue(result.schema_issues)


if __name__ == "__main__":
    unittest.main()
