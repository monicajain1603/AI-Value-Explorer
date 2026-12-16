import unittest
from datetime import date
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from retention_metrics import calculate_retention_analytics


PROJECT_ROOT = Path(__file__).resolve().parent


def build_sample_data():
    users = pd.DataFrame(
        [
            ("U-A", "Chemistry", "Oncology", "2026-01-01"),
            ("U-B", "Chemistry", "Oncology", "2026-01-02"),
            ("U-C", "Biology", "Cardiology", "2026-01-03"),
            ("U-D", "Biology", "Cardiology", "2026-02-01"),
            ("U-E", "Biology", "Cardiology", "2026-03-01"),
            ("U-F", "Chemistry", "Oncology", "2026-02-17"),
        ],
        columns=[
            "User ID",
            "Department",
            "Therapeutic Area",
            "Registration Date",
        ],
    )
    executions = pd.DataFrame(
        [
            ("U-A", "2026-01-01", "Successful"),
            ("U-A", "2026-01-02", "Failed"),
            ("U-B", "2026-01-05", "Successful"),
            ("U-B", "2026-02-05", "Failed"),
            ("U-B", "2026-02-06", "Successful"),
            ("U-C", "2026-01-15", "Failed"),
            ("U-C", "2026-03-15", "Failed"),
            ("U-C", "2026-03-16", "Successful"),
            ("U-D", "2026-02-10", "Failed"),
            ("U-D", "2026-03-10", "Successful"),
            ("U-E", "2026-03-05", "Successful"),
            ("U-C", "2026-03-31", "Failed"),
        ],
        columns=["User ID", "Execution Date", "Execution Status"],
    )
    return users, executions


class RetentionMetricsTests(unittest.TestCase):
    def setUp(self):
        self.users, self.executions = build_sample_data()

    def analyze(
        self,
        users=None,
        executions=None,
        start="2026-01-01",
        end="2026-03-31",
        **filters,
    ):
        return calculate_retention_analytics(
            self.users if users is None else users,
            self.executions if executions is None else executions,
            start,
            end,
            **filters,
        )

    def test_reference_month_partitions_active_and_previous_users(self):
        result = self.analyze()
        summary = result["summary"]

        self.assertEqual(result["metadata"]["reference_month"], "2026-03")
        self.assertEqual(summary["monthly_active_workflow_users"], 3)
        self.assertEqual(summary["new_users"], 1)
        self.assertEqual(summary["retained_users"], 1)
        self.assertEqual(summary["reactivated_users"], 1)
        self.assertEqual(summary["returning_users"], 2)
        self.assertEqual(summary["newly_inactive_users"], 1)
        self.assertEqual(
            summary["new_users"]
            + summary["retained_users"]
            + summary["reactivated_users"],
            summary["monthly_active_workflow_users"],
        )

        previous_active = 2
        self.assertEqual(
            summary["retained_users"] + summary["newly_inactive_users"],
            previous_active,
        )
        self.assertEqual(summary["monthly_retention_rate"], 50.0)
        self.assertEqual(summary["monthly_inactivity_rate"], 50.0)
        self.assertAlmostEqual(
            summary["monthly_retention_rate"]
            + summary["monthly_inactivity_rate"],
            100.0,
        )
        self.assertEqual(summary["repeat_usage_rate"], 80.0)
        self.assertEqual(summary["median_days_to_first_success"], 4.0)

    def test_skipped_month_user_returns_to_original_cohort(self):
        result = self.analyze()
        assignments = result["cohort_assignments"].set_index("User ID")
        self.assertEqual(assignments.loc["U-C", "Cohort Month"], "2026-01")

        march_cell = result["cohort_matrix"].loc[
            result["cohort_matrix"]["Cohort Month"].eq("2026-01")
            & result["cohort_matrix"]["Month Offset"].eq(2)
        ].iloc[0]
        self.assertEqual(march_cell["Cell Status"], "observed")
        self.assertEqual(march_cell["Retained Users"], 1)
        self.assertAlmostEqual(march_cell["Retention Rate (%)"], 100 / 3)

    def test_cohorts_partition_all_distinct_workflow_users(self):
        result = self.analyze()
        assignments = result["cohort_assignments"]
        sizes = result["cohort_sizes"]

        self.assertEqual(assignments["User ID"].nunique(), 5)
        self.assertEqual(sizes["Cohort Size"].sum(), 5)
        self.assertEqual(assignments["User ID"].nunique(), len(assignments))
        month_zero = result["cohort_matrix"].loc[
            result["cohort_matrix"]["Month Offset"].eq(0)
        ]
        self.assertTrue(month_zero["Retention Rate (%)"].eq(100).all())

    def test_retention_rates_are_bounded(self):
        result = self.analyze()
        rates = result["cohort_matrix"].loc[
            result["cohort_matrix"]["Cell Status"].eq("observed"),
            "Retention Rate (%)",
        ].dropna()
        self.assertTrue(rates.between(0, 100).all())

    def test_partial_and_future_months_are_not_zero_retention(self):
        users = pd.DataFrame(
            [
                ("P-A", "Chemistry", "Oncology", "2026-01-01"),
                ("P-B", "Biology", "Cardiology", "2026-02-01"),
            ],
            columns=[
                "User ID",
                "Department",
                "Therapeutic Area",
                "Registration Date",
            ],
        )
        executions = pd.DataFrame(
            [
                ("P-A", "2026-01-15", "Successful"),
                ("P-A", "2026-02-10", "Failed"),
                ("P-A", "2026-03-15", "Successful"),
                ("P-B", "2026-02-05", "Successful"),
            ],
            columns=["User ID", "Execution Date", "Execution Status"],
        )
        result = self.analyze(
            users=users,
            executions=executions,
            start="2026-01-15",
            end="2026-03-15",
        )

        self.assertEqual(result["metadata"]["reference_month"], "2026-02")
        self.assertTrue(result["metadata"]["first_observation_month_partial"])
        self.assertFalse(result["metadata"]["previous_month_complete"])
        self.assertIsNone(result["summary"]["monthly_retention_rate"])
        self.assertIsNone(result["summary"]["monthly_inactivity_rate"])

        january_march = result["cohort_matrix"].loc[
            result["cohort_matrix"]["Cohort Month"].eq("2026-01")
            & result["cohort_matrix"]["Month Offset"].eq(2)
        ].iloc[0]
        february_future = result["cohort_matrix"].loc[
            result["cohort_matrix"]["Cohort Month"].eq("2026-02")
            & result["cohort_matrix"]["Month Offset"].eq(2)
        ].iloc[0]
        self.assertEqual(january_march["Cell Status"], "incomplete")
        self.assertTrue(pd.isna(january_march["Retention Rate (%)"]))
        self.assertEqual(february_future["Cell Status"], "future")
        self.assertTrue(pd.isna(february_future["Retention Rate (%)"]))

    def test_filtering_does_not_redefine_global_acquisition_month(self):
        users = pd.DataFrame(
            [
                ("U-SELECTED", "Chemistry", "Oncology", "2026-01-01"),
                ("U-OTHER", "Biology", "Cardiology", "2025-12-01"),
            ],
            columns=[
                "User ID",
                "Department",
                "Therapeutic Area",
                "Registration Date",
            ],
        )
        executions = pd.DataFrame(
            [
                ("U-SELECTED", "2026-01-10", "Successful"),
                ("U-SELECTED", "2026-02-10", "Successful"),
                ("U-OTHER", "2025-12-01", "Successful"),
                ("U-OTHER", "2026-01-01", "Successful"),
            ],
            columns=["User ID", "Execution Date", "Execution Status"],
        )
        result = self.analyze(
            users=users,
            executions=executions,
            start="2026-01-01",
            end="2026-02-28",
            departments=["Chemistry"],
        )
        self.assertEqual(
            result["cohort_assignments"].iloc[0]["Cohort Month"], "2026-01"
        )
        self.assertEqual(
            result["metadata"]["observation_start"],
            pd.Timestamp("2025-12-01").date(),
        )

    def test_zero_previous_activity_has_no_rate(self):
        users = pd.DataFrame(
            [("U-ONLY", "Chemistry", "Oncology", "2026-01-01")],
            columns=[
                "User ID",
                "Department",
                "Therapeutic Area",
                "Registration Date",
            ],
        )
        executions = pd.DataFrame(
            [
                ("U-ONLY", "2026-01-01", "Successful"),
                ("U-ONLY", "2026-03-31", "Failed"),
            ],
            columns=["User ID", "Execution Date", "Execution Status"],
        )
        result = self.analyze(users=users, executions=executions)
        self.assertIsNone(result["summary"]["monthly_retention_rate"])
        self.assertIsNone(result["summary"]["monthly_inactivity_rate"])

    def test_empty_workflow_data_returns_empty_analytics(self):
        result = self.analyze(
            executions=pd.DataFrame(
                columns=["User ID", "Execution Date", "Execution Status"]
            )
        )

        self.assertIsNone(result["metadata"]["reference_month"])
        self.assertIsNone(result["summary"]["monthly_active_workflow_users"])
        self.assertIsNone(result["summary"]["repeat_usage_rate"])
        self.assertTrue(result["cohort_matrix"].empty)
        self.assertTrue(
            result["lifecycle"]["Current Lifecycle Classification"]
            .eq("Registered - no workflow yet")
            .all()
        )


class RetentionAppTests(unittest.TestCase):
    def test_dashboard_renders_with_stable_unique_keys_and_unchanged_metrics(self):
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=60)
        self.assertFalse(at.exception, [error.message for error in at.exception])

        tab_labels = [tab.label for tab in at.tabs]
        positions = {label: index for index, label in enumerate(tab_labels)}
        main_tab_labels = [
            "Executive Overview",
            "Adoption & Usage",
            "Retention & Cohorts",
            "Performance & Reliability",
            "Cost & Business Value",
        ]
        self.assertTrue(all(label in positions for label in main_tab_labels))
        main_tab_positions = [positions[label] for label in main_tab_labels]
        self.assertEqual(main_tab_positions, sorted(main_tab_positions))
        chart_keys = [chart.key for chart in at.get("plotly_chart")]
        self.assertEqual(len(chart_keys), len(set(chart_keys)))
        self.assertTrue(
            {
                "retention_cohort_heatmap",
                "retention_cohort_curves",
                "retention_monthly_user_movements",
                "retention_rate_trends",
                "retention_by_department",
                "retention_by_therapeutic_area",
                "retention_time_to_success",
            }.issubset(chart_keys)
        )

        def all_widget_keys():
            keys = [
                element.key
                for kind in (
                    "date_input",
                    "multiselect",
                    "button",
                    "selectbox",
                    "slider",
                    "download_button",
                )
                for element in at.get(kind)
                if element.key
            ]
            keys.extend(
                [
                    at.get_by_key("dashboard_tabs_v43").key,
                    at.get_by_key("adoption_opportunity_tabs").key,
                    at.get_by_key("retention_lifecycle_expander").key,
                ]
            )
            return keys

        widget_keys = all_widget_keys()
        self.assertEqual(len(widget_keys), len(set(widget_keys)))
        self.assertIn("retention_lifecycle_download", widget_keys)

        metrics = {metric.label: metric.value for metric in at.metric}
        self.assertEqual(metrics["Estimated net human hours saved"], "5,649.6")
        self.assertEqual(metrics["Total registered users"], "500")
        self.assertEqual(metrics["Unique logged-in users"], "420")
        self.assertEqual(metrics["Unique workflow users"], "300")
        self.assertEqual(metrics["Login penetration"], "84.0%")
        self.assertEqual(metrics["Workflow adoption"], "60.0%")
        self.assertEqual(metrics["Login-to-execution conversion"], "71.4%")
        self.assertEqual(metrics["Estimated ROI"], "463.8%")
        self.assertEqual(metrics["Monthly active workflow users"], "197")

        at.multiselect(key="agent_names").set_value(
            ["Clinical Data Analysis Agent"]
        )
        at.multiselect(key="execution_statuses").set_value(["Failed"]).run()
        self.assertFalse(at.exception)
        filtered_metrics = {metric.label: metric.value for metric in at.metric}
        self.assertEqual(filtered_metrics["Monthly active workflow users"], "197")
        self.assertEqual(
            chart_keys,
            [chart.key for chart in at.get("plotly_chart")],
        )
        self.assertEqual(widget_keys, all_widget_keys())

        at.multiselect(key="departments").set_value(["Biostatistics"])
        at.multiselect(key="therapeutic_areas").set_value(["Cardiology"]).run()
        self.assertFalse(at.exception)
        filtered_metrics = {metric.label: metric.value for metric in at.metric}
        self.assertLess(
            int(filtered_metrics["Monthly active workflow users"]),
            197,
        )
        self.assertEqual(
            chart_keys,
            [chart.key for chart in at.get("plotly_chart")],
        )
        self.assertEqual(widget_keys, all_widget_keys())

        at.date_input(key="date_range").set_value(
            (date(2026, 6, 14), date(2026, 7, 31))
        ).run()
        self.assertFalse(at.exception, [error.message for error in at.exception])
        selected_period_metrics = {metric.label: metric.value for metric in at.metric}
        self.assertEqual(selected_period_metrics["Monthly retention rate"], "N/A")
        self.assertEqual(
            chart_keys,
            [chart.key for chart in at.get("plotly_chart")],
        )
        self.assertEqual(widget_keys, all_widget_keys())


if __name__ == "__main__":
    unittest.main()
