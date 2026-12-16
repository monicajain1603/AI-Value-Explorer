"""Offline tests for deterministic reporting risk rules."""

import unittest

from risk_detection import (
    RiskThresholds,
    detect_risks_and_opportunities,
)


def reporting_period(
    *,
    executions=40,
    successes=36,
    active_users=12,
    cost_per_success=0.10,
    hours_saved=100.0,
):
    return {
        "adoption_metrics": {
            "distinct_active_workflow_users_in_period": active_users
        },
        "performance_metrics": {
            "workflow_executions": executions,
            "successful_executions": successes,
            "workflow_success_rate_percent": successes / executions * 100
            if executions
            else None,
            "cost_per_successful_execution_usd": cost_per_success,
        },
        "business_value_metrics": {
            "estimated_net_human_hours_saved": hours_saved
        },
    }


class RiskDetectionTests(unittest.TestCase):
    def test_configured_thresholds_trigger_classified_findings(self):
        current = reporting_period(
            executions=30,
            successes=24,
            active_users=8,
            cost_per_success=0.25,
            hours_saved=120,
        )
        comparison = reporting_period(
            executions=40,
            successes=36,
            active_users=12,
            cost_per_success=0.10,
            hours_saved=100,
        )
        result = detect_risks_and_opportunities(current, comparison)
        by_id = {item["finding_id"]: item for item in result["findings"]}

        self.assertEqual(
            by_id["success_rate_below_threshold"]["classification"], "Critical"
        )
        self.assertEqual(
            by_id["success_rate_decline"]["classification"], "Warning"
        )
        self.assertEqual(
            by_id["active_user_decline"]["classification"], "Warning"
        )
        self.assertEqual(
            by_id["cost_per_successful_execution_increase"]["classification"],
            "Warning",
        )
        self.assertEqual(
            by_id["workflow_volume_decline"]["classification"], "Warning"
        )
        self.assertEqual(
            by_id["estimated_hours_saved_increase"]["classification"],
            "Opportunity",
        )
        self.assertEqual(by_id["success_rate_decline"]["change"], -10.0)
        self.assertTrue(result["threshold_assumption"].startswith("All thresholds"))

    def test_small_samples_are_insufficient_instead_of_false_stable_or_risk(self):
        current = reporting_period(
            executions=8,
            successes=4,
            active_users=3,
            cost_per_success=0.5,
            hours_saved=20,
        )
        comparison = reporting_period(
            executions=20,
            successes=18,
            active_users=5,
            cost_per_success=0.1,
            hours_saved=10,
        )
        result = detect_risks_and_opportunities(current, comparison)

        self.assertTrue(
            all(item["classification"] == "Insufficient Data" for item in result["findings"])
        )
        self.assertFalse(result["triggered_rule_ids"])

    def test_missing_metrics_and_incomplete_periods_are_insufficient(self):
        current = reporting_period()
        comparison = reporting_period()
        current["performance_metrics"]["workflow_success_rate_percent"] = None
        result = detect_risks_and_opportunities(
            current,
            comparison,
            current_period_complete=False,
        )

        self.assertTrue(
            all(item["classification"] == "Insufficient Data" for item in result["findings"])
        )

    def test_zero_denominators_are_reported_as_insufficient(self):
        current = reporting_period(cost_per_success=0.0, hours_saved=20)
        comparison = reporting_period(cost_per_success=0.0, hours_saved=0)
        result = detect_risks_and_opportunities(current, comparison)
        by_id = {item["finding_id"]: item for item in result["findings"]}

        self.assertEqual(
            by_id["cost_per_successful_execution_increase"]["classification"],
            "Insufficient Data",
        )
        self.assertEqual(
            by_id["estimated_hours_saved_increase"]["classification"],
            "Insufficient Data",
        )

    def test_thresholds_are_configurable(self):
        current = reporting_period(executions=40, successes=34)
        comparison = reporting_period(executions=40, successes=36)
        result = detect_risks_and_opportunities(
            current,
            comparison,
            thresholds=RiskThresholds(success_rate_below_percent=90),
        )
        finding = next(
            item
            for item in result["findings"]
            if item["finding_id"] == "success_rate_below_threshold"
        )

        self.assertEqual(finding["threshold"], 90)
        self.assertEqual(finding["classification"], "Critical")


if __name__ == "__main__":
    unittest.main()
