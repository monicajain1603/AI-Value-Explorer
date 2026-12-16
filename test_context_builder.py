import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

from adoption_metrics import AdoptionData, load_adoption_data
from context_builder import build_executive_context


PROJECT_DIR = Path(__file__).resolve().parent


class ExecutiveContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_adoption_data(PROJECT_DIR)
        cls.context = build_executive_context()

    def test_full_dataset_dashboard_values(self):
        context = self.context
        self.assertEqual(context["adoption_metrics"]["registered_users"], 500)
        self.assertEqual(context["adoption_metrics"]["logged_in_users"], 420)
        self.assertEqual(context["adoption_metrics"]["workflow_users"], 300)
        self.assertEqual(context["performance_metrics"]["total_executions"], 2000)
        self.assertEqual(context["performance_metrics"]["successful_executions"], 1728)
        self.assertEqual(
            context["adoption_metrics"]["workflow_adoption_percent"], 60.0
        )
        self.assertAlmostEqual(
            context["performance_metrics"]["success_rate_percent"], 86.4
        )

    def test_department_and_agent_filters_change_performance_scope(self):
        department = self.data.executions["Department"].dropna().iloc[0]
        agent = self.data.executions["Agent Name"].dropna().iloc[0]
        latest_date = self.data.executions["Execution Date"].max().date()

        department_context = build_executive_context(departments=[department])
        agent_context = build_executive_context(agents=[agent])
        date_context = build_executive_context(
            start_date=latest_date,
            end_date=latest_date,
        )

        self.assertLess(
            department_context["performance_metrics"]["total_executions"], 2000
        )
        self.assertLess(
            department_context["adoption_metrics"]["registered_users"], 500
        )
        self.assertLess(
            agent_context["performance_metrics"]["total_executions"], 2000
        )
        self.assertLess(
            date_context["performance_metrics"]["total_executions"], 2000
        )
        self.assertEqual(
            agent_context["adoption_metrics"]["registered_users"], 500
        )

    def test_execution_status_filter_matches_dashboard_performance_scope(self):
        failed_context = build_executive_context(
            execution_statuses=["Failed"]
        )
        expected_failed = int(
            self.data.executions["Execution Status"].eq("Failed").sum()
        )
        self.assertEqual(
            failed_context["performance_metrics"]["total_executions"],
            expected_failed,
        )
        self.assertEqual(
            failed_context["performance_metrics"]["successful_executions"], 0
        )
        self.assertEqual(
            failed_context["reporting_metadata"]["selected_filters"][
                "execution_statuses"
            ],
            ["Failed"],
        )

    def test_context_is_json_safe_and_aggregate_only(self):
        encoded = json.dumps(self.context, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["reporting_metadata"]["data_generation_type"], "synthetic")

        forbidden_keys = {
            "user id",
            "execution id",
            "login id",
            "session id",
            "email",
        }

        def check_keys(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    self.assertNotIn(key.lower(), forbidden_keys)
                    check_keys(child)
            elif isinstance(value, list):
                for child in value:
                    check_keys(child)

        check_keys(decoded)

    def test_empty_data_uses_null_for_unavailable_metrics(self):
        empty_data = AdoptionData(
            users=pd.DataFrame(
                columns=[
                    "User ID",
                    "Department",
                    "Therapeutic Area",
                    "Registration Date",
                    "User Role",
                    "Region",
                    "Access Status",
                ]
            ),
            login_events=pd.DataFrame(
                columns=[
                    "Login ID",
                    "User ID",
                    "Login Timestamp",
                    "Session ID",
                    "Session Duration Minutes",
                    "Device Type",
                ]
            ),
            executions=pd.DataFrame(
                columns=[
                    "Execution ID",
                    "Execution Date",
                    "User ID",
                    "Department",
                    "Therapeutic Area",
                    "Agent Name",
                    "Workflow Name",
                    "Execution Status",
                    "Input Tokens",
                    "Output Tokens",
                    "Execution Time in Seconds",
                    "Estimated Manual Effort in Minutes",
                    "Human Review Time in Minutes",
                    "AI Execution Cost in USD",
                    "User Satisfaction Rating",
                ]
            ),
        )
        empty_data.users["Registration Date"] = pd.to_datetime(
            empty_data.users["Registration Date"]
        )
        empty_data.login_events["Login Timestamp"] = pd.to_datetime(
            empty_data.login_events["Login Timestamp"]
        )
        empty_data.executions["Execution Date"] = pd.to_datetime(
            empty_data.executions["Execution Date"]
        )
        for column in (
            "Execution Time in Seconds",
            "AI Execution Cost in USD",
            "Estimated Manual Effort in Minutes",
            "Human Review Time in Minutes",
        ):
            empty_data.executions[column] = pd.to_numeric(
                empty_data.executions[column]
            )
        with patch("context_builder.load_adoption_data", return_value=empty_data):
            context = build_executive_context(
                start_date="2026-01-01",
                end_date="2026-01-31",
            )

        self.assertIsNone(context["business_value_metrics"]["observed"][
            "total_estimated_ai_execution_cost_usd"
        ])
        self.assertEqual(context["performance_metrics"]["total_executions"], 0)
        self.assertIsNone(context["adoption_metrics"]["login_penetration_percent"])
        json.dumps(context, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
