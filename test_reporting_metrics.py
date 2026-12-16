"""Offline tests for the leadership reporting metrics engine."""

import unittest
from unittest.mock import patch

import pandas as pd

from adoption_metrics import AdoptionData, load_adoption_data
from context_builder import PROJECT_DIR
from reporting_metrics import (
    _calculate_change,
    available_reporting_periods,
    build_reporting_metrics,
    get_data_coverage,
    resolve_reporting_period,
)


class ReportingMetricsTests(unittest.TestCase):
    def test_weekly_default_uses_latest_complete_week_in_source_data(self):
        periods = resolve_reporting_period("Weekly")
        current = periods["current_period"]
        comparison = periods["comparison_period"]

        self.assertEqual(current["start_date"], "2026-11-30")
        self.assertEqual(current["end_date"], "2026-12-06")
        self.assertTrue(current["complete"])
        self.assertEqual(comparison["start_date"], "2026-11-23")
        self.assertEqual(comparison["end_date"], "2026-11-29")

    def test_week_and_month_period_choices_are_complete_calendar_periods(self):
        weeks = available_reporting_periods("Weekly")
        months = available_reporting_periods("Monthly")

        self.assertTrue(weeks)
        self.assertTrue(months)
        self.assertTrue(all(pd.Timestamp(item["start_date"]).weekday() == 0 for item in weeks))
        self.assertTrue(all(pd.Timestamp(item["end_date"]).weekday() == 6 for item in weeks))
        self.assertTrue(all(pd.Timestamp(item["start_date"]).day == 1 for item in months))
        self.assertTrue(
            all(
                pd.Timestamp(item["end_date"]).day
                == pd.Timestamp(item["end_date"]).days_in_month
                for item in months
            )
        )

    def test_monthly_period_compares_with_the_previous_calendar_month(self):
        period = resolve_reporting_period(
            "Monthly", start_date="2026-11-01", end_date="2026-11-30"
        )

        self.assertEqual(period["comparison_period"]["start_date"], "2026-10-01")
        self.assertEqual(period["comparison_period"]["end_date"], "2026-10-31")
        self.assertTrue(period["current_period"]["complete"])

    def test_custom_range_uses_equal_length_preceding_period_and_marks_incomplete(self):
        period = resolve_reporting_period(
            "Custom date range",
            start_date="2026-12-07",
            end_date="2026-12-12",
        )
        incomplete = resolve_reporting_period(
            "Custom date range",
            start_date="2026-12-07",
            end_date="2026-12-14",
        )

        self.assertEqual(period["comparison_period"]["start_date"], "2026-12-01")
        self.assertEqual(period["comparison_period"]["end_date"], "2026-12-06")
        self.assertEqual(
            (pd.Timestamp(period["current_period"]["end_date"])
             - pd.Timestamp(period["current_period"]["start_date"])).days,
            (pd.Timestamp(period["comparison_period"]["end_date"])
             - pd.Timestamp(period["comparison_period"]["start_date"])).days,
        )
        self.assertTrue(period["current_period"]["complete"])
        self.assertFalse(incomplete["current_period"]["complete"])

    def test_percentage_point_and_percentage_changes_are_calculated_separately(self):
        rate = _calculate_change(80.0, 90.0, "percentage_points")
        count = _calculate_change(120, 100, "count")
        zero_base = _calculate_change(10, 0, "count")
        missing = _calculate_change(None, 0, "count")

        self.assertEqual(rate["absolute_change"], -10.0)
        self.assertIsNone(rate["percentage_change"])
        self.assertEqual(count["absolute_change"], 20.0)
        self.assertEqual(count["percentage_change"], 20.0)
        self.assertIsNone(zero_base["percentage_change"])
        self.assertIsNone(missing["absolute_change"])

    def test_full_dataset_execution_baseline_and_dashboard_adoption_match(self):
        data = load_adoption_data(PROJECT_DIR)
        coverage = get_data_coverage()
        metrics = build_reporting_metrics(
            "Custom date range",
            start_date=coverage["start_date"],
            end_date=coverage["end_date"],
        )
        period = metrics["period_metrics"]["current"]

        self.assertEqual(period["performance_metrics"]["workflow_executions"], 2000)
        self.assertEqual(period["performance_metrics"]["successful_executions"], 1728)
        self.assertAlmostEqual(
            period["performance_metrics"]["workflow_success_rate_percent"],
            86.4,
        )
        expected = data.users["User ID"].nunique()
        self.assertEqual(
            period["adoption_metrics"]["registered_users_as_of_period_end"],
            expected,
        )

    def test_empty_sources_with_explicit_period_return_unavailable_metrics(self):
        empty_data = AdoptionData(
            users=pd.DataFrame(
                {
                    "User ID": pd.Series(dtype="string"),
                    "Department": pd.Series(dtype="string"),
                    "Therapeutic Area": pd.Series(dtype="string"),
                    "Registration Date": pd.Series(dtype="datetime64[ns]"),
                    "User Role": pd.Series(dtype="string"),
                }
            ),
            login_events=pd.DataFrame(
                {
                    "User ID": pd.Series(dtype="string"),
                    "Login Timestamp": pd.Series(dtype="datetime64[ns]"),
                }
            ),
            executions=pd.DataFrame(
                {
                    "Execution ID": pd.Series(dtype="string"),
                    "User ID": pd.Series(dtype="string"),
                    "Execution Date": pd.Series(dtype="datetime64[ns]"),
                    "Execution Status": pd.Series(dtype="string"),
                    "Agent Name": pd.Series(dtype="string"),
                    "Department": pd.Series(dtype="string"),
                    "Therapeutic Area": pd.Series(dtype="string"),
                    "AI Execution Cost in USD": pd.Series(dtype="float64"),
                    "Execution Time in Seconds": pd.Series(dtype="float64"),
                    "Estimated Manual Effort in Minutes": pd.Series(dtype="float64"),
                    "Human Review Time in Minutes": pd.Series(dtype="float64"),
                }
            ),
        )
        with patch("reporting_metrics.load_adoption_data", return_value=empty_data):
            metrics = build_reporting_metrics(
                "Custom date range",
                start_date="2026-01-05",
                end_date="2026-01-06",
            )

        current = metrics["period_metrics"]["current"]
        self.assertIsNone(
            current["adoption_metrics"]["registered_users_as_of_period_end"]
        )
        self.assertIsNone(current["performance_metrics"]["workflow_executions"])
        self.assertIsNone(
            current["performance_metrics"]["workflow_success_rate_percent"]
        )
        self.assertFalse(current["data_quality"]["source_data_available"])
        self.assertFalse(current["period"]["complete"])

    def test_missing_cost_and_effort_inputs_are_counted_and_disclosed(self):
        test_data = AdoptionData(
            users=pd.DataFrame(
                {
                    "User ID": ["u1"],
                    "Department": ["Research"],
                    "Therapeutic Area": ["Oncology"],
                    "Registration Date": pd.to_datetime(["2026-01-01"]),
                    "User Role": ["Researcher"],
                }
            ),
            login_events=pd.DataFrame(
                {
                    "User ID": ["u1"],
                    "Login Timestamp": pd.to_datetime(["2026-01-05"]),
                }
            ),
            executions=pd.DataFrame(
                {
                    "Execution ID": ["e1", "e2", "e3"],
                    "User ID": ["u1", "u1", "u1"],
                    "Execution Date": pd.to_datetime(
                        ["2026-01-05", "2026-01-06", "2026-01-04"]
                    ),
                    "Execution Status": ["Successful", "Failed", "Successful"],
                    "Agent Name": ["Agent A", "Agent A", "Agent A"],
                    "Department": ["Research", "Research", "Research"],
                    "Therapeutic Area": ["Oncology", "Oncology", "Oncology"],
                    "AI Execution Cost in USD": [None, 1.0, 2.0],
                    "Execution Time in Seconds": [3.0, 4.0, 5.0],
                    "Estimated Manual Effort in Minutes": [None, 10.0, 10.0],
                    "Human Review Time in Minutes": [None, 2.0, 2.0],
                }
            ),
        )
        with patch("reporting_metrics.load_adoption_data", return_value=test_data):
            result = build_reporting_metrics(
                "Custom date range",
                start_date="2026-01-05",
                end_date="2026-01-06",
            )

        current = result["period_metrics"]["current"]
        quality = current["data_quality"]
        self.assertEqual(quality["missing_execution_cost_records"], 1)
        self.assertEqual(quality["missing_manual_effort_records_on_successes"], 1)
        self.assertEqual(quality["missing_review_time_records_on_successes"], 1)
        self.assertIn("treat missing row costs as zero", quality["missing_cost_assumption"])
        self.assertIn(
            "treats missing manual effort or review values as zero",
            quality["missing_time_assumption"],
        )
        self.assertEqual(
            current["performance_metrics"]["total_ai_execution_cost_usd"], 1.0
        )

    def test_invalid_frequency_and_unaligned_week_are_rejected(self):
        with self.assertRaises(ValueError):
            resolve_reporting_period("Quarterly")
        with self.assertRaises(ValueError):
            resolve_reporting_period(
                "Weekly", start_date="2026-11-30", end_date="2026-12-05"
            )


if __name__ == "__main__":
    unittest.main()
