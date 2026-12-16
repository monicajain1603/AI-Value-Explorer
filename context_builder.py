"""Prepare an aggregate-only executive context from dashboard source data."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from adoption_metrics import (
    AdoptionData,
    calculate_adoption_analytics,
    load_adoption_data,
)
from business_value_metrics import (
    SCENARIO_PRESETS,
    calculate_business_value_scenario,
    net_saved_minutes,
)
from retention_metrics import calculate_retention_analytics


PROJECT_DIR = Path(__file__).resolve().parent
SCENARIO_ASSUMPTION_DEFAULTS = {
    "hourly_cost_usd": SCENARIO_PRESETS["Base Case"]["scenario_hourly_cost"],
    "productivity_realization_percent": SCENARIO_PRESETS["Base Case"][
        "scenario_realization"
    ],
    "additional_review_percent": SCENARIO_PRESETS["Base Case"][
        "scenario_extra_review"
    ],
    "ai_cost_multiplier": SCENARIO_PRESETS["Base Case"][
        "scenario_ai_cost_multiplier"
    ],
    "platform_cost_usd": SCENARIO_PRESETS["Base Case"]["scenario_platform_cost"],
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA or pd.isna(value):
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp, date)):
        return value.isoformat()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _data_date_bounds(
    data: AdoptionData,
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    date_series = [
        data.executions["Execution Date"],
        data.login_events["Login Timestamp"],
        data.users["Registration Date"],
    ]
    valid_dates = [
        pd.to_datetime(values, errors="coerce").dropna()
        for values in date_series
        if values is not None
    ]
    valid_dates = [values for values in valid_dates if not values.empty]
    if not valid_dates:
        return None, None

    execution_dates = pd.to_datetime(
        data.executions["Execution Date"], errors="coerce"
    ).dropna()
    if not execution_dates.empty:
        return execution_dates.min().normalize(), execution_dates.max().normalize()

    all_dates = pd.concat(valid_dates)
    return all_dates.min().normalize(), all_dates.max().normalize()


def _normalize_assumptions(
    scenario_assumptions: Mapping[str, float] | None,
) -> dict[str, float]:
    assumptions = dict(SCENARIO_ASSUMPTION_DEFAULTS)
    if scenario_assumptions:
        unknown = set(scenario_assumptions) - set(assumptions)
        if unknown:
            raise ValueError(
                f"Unknown scenario assumptions: {', '.join(sorted(unknown))}"
            )
        assumptions.update(scenario_assumptions)

    for name, value in assumptions.items():
        if not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"Scenario assumption {name!r} must be a finite number.")
    return {name: float(value) for name, value in assumptions.items()}


def _empty_metric_sections() -> dict[str, Any]:
    return {
        "adoption_metrics": {
            "registered_users": None,
            "logged_in_users": None,
            "workflow_users": None,
            "users_who_never_logged_in": None,
            "users_logged_in_but_never_executed_workflow": None,
            "login_penetration_percent": None,
            "workflow_adoption_percent": None,
            "login_to_execution_conversion_percent": None,
        },
        "engagement_metrics": {
            "dau": None,
            "wau": None,
            "mau": None,
            "dau_mau_percent": None,
            "wau_mau_percent": None,
        },
        "retention_metrics": {
            "new_users": None,
            "returning_users": None,
            "retained_users": None,
            "reactivated_users": None,
            "inactive_users": None,
            "monthly_retention_rate_percent": None,
        },
        "performance_metrics": {
            "total_executions": None,
            "successful_executions": None,
            "failed_executions": None,
            "timed_out_executions": None,
            "success_rate_percent": None,
            "average_execution_duration_seconds": None,
        },
    }


def build_executive_context(
    start_date: str | date | pd.Timestamp | None = None,
    end_date: str | date | pd.Timestamp | None = None,
    departments: list[str] | None = None,
    therapeutic_areas: list[str] | None = None,
    agents: list[str] | None = None,
    data_dir: str | Path | None = None,
    scenario_assumptions: Mapping[str, float] | None = None,
    execution_statuses: list[str] | None = None,
) -> dict[str, Any]:
    """Build JSON-ready aggregate metrics using the dashboard's calculations.

    Adoption and retention follow dashboard semantics: department and therapeutic
    area select user populations, while the agent filter applies to execution,
    performance, and value metrics only.
    """
    source = load_adoption_data(data_dir or PROJECT_DIR)
    default_start, default_end = _data_date_bounds(source)
    start = pd.Timestamp(start_date).normalize() if start_date is not None else default_start
    end = pd.Timestamp(end_date).normalize() if end_date is not None else default_end
    if start is None and end is not None:
        start = end
    if end is None and start is not None:
        end = start
    if start is not None and end is not None and start > end:
        raise ValueError("The selected reporting period starts after it ends.")

    selected_departments = departments or []
    selected_areas = therapeutic_areas or []
    selected_agents = agents or []
    selected_statuses = execution_statuses or []
    filters = {
        "departments": selected_departments,
        "therapeutic_areas": selected_areas,
        "agents": selected_agents,
        "execution_statuses": selected_statuses,
    }
    reporting_start = start.date().isoformat() if start is not None else None
    reporting_end = end.date().isoformat() if end is not None else None

    executions = source.executions.copy()
    if start is not None and end is not None:
        end_exclusive = end + pd.Timedelta(days=1)
        executions = executions[
            executions["Execution Date"].between(
                start, end_exclusive, inclusive="left"
            )
        ]
    if selected_departments:
        executions = executions[
            executions["Department"].isin(selected_departments)
        ]
    if selected_areas:
        executions = executions[
            executions["Therapeutic Area"].isin(selected_areas)
        ]
    if selected_agents:
        executions = executions[executions["Agent Name"].isin(selected_agents)]
    if selected_statuses:
        executions = executions[
            executions["Execution Status"].isin(selected_statuses)
        ]

    assumptions = _normalize_assumptions(scenario_assumptions)
    metric_sections = _empty_metric_sections()
    if start is not None and end is not None:
        adoption = calculate_adoption_analytics(
            source,
            start,
            end,
            departments=selected_departments or None,
            therapeutic_areas=selected_areas or None,
        )
        adoption_summary = adoption["summary"]
        metric_sections["adoption_metrics"] = {
            "registered_users": adoption_summary["registered_users"],
            "logged_in_users": adoption_summary["logged_in_users"],
            "workflow_users": adoption_summary["workflow_users"],
            "users_who_never_logged_in": len(adoption["never_logged_in"]),
            "users_logged_in_but_never_executed_workflow": len(
                adoption["logged_in_no_workflow"]
            ),
            "login_penetration_percent": adoption_summary[
                "login_penetration_pct"
            ],
            "workflow_adoption_percent": adoption_summary["workflow_adoption_pct"],
            "login_to_execution_conversion_percent": adoption_summary[
                "login_to_execution_conversion_pct"
            ],
        }
        metric_sections["engagement_metrics"] = {
            "dau": adoption_summary["dau"],
            "wau": adoption_summary["wau"],
            "mau": adoption_summary["mau"],
            "dau_mau_percent": adoption_summary["dau_mau_pct"],
            "wau_mau_percent": adoption_summary["wau_mau_pct"],
        }

        retention = calculate_retention_analytics(
            source.users,
            source.executions,
            start,
            end,
            departments=selected_departments or None,
            therapeutic_areas=selected_areas or None,
        )["summary"]
        metric_sections["retention_metrics"] = {
            "new_users": retention["new_users"],
            "returning_users": retention["returning_users"],
            "retained_users": retention["retained_users"],
            "reactivated_users": retention["reactivated_users"],
            "inactive_users": retention["newly_inactive_users"],
            "monthly_retention_rate_percent": retention[
                "monthly_retention_rate"
            ],
        }

    total_executions = len(executions)
    successful = executions[executions["Execution Status"].eq("Successful")]
    successful_count = len(successful)
    failed_count = int(executions["Execution Status"].eq("Failed").sum())
    timed_out_count = int(executions["Execution Status"].eq("Timed Out").sum())
    success_rate = (
        successful_count / total_executions * 100 if total_executions else None
    )
    duration = (
        executions["Execution Time in Seconds"].mean()
        if total_executions and executions["Execution Time in Seconds"].notna().any()
        else None
    )
    metric_sections["performance_metrics"] = {
        "total_executions": total_executions,
        "successful_executions": successful_count,
        "failed_executions": failed_count,
        "timed_out_executions": timed_out_count,
        "success_rate_percent": success_rate,
        "average_execution_duration_seconds": duration,
    }

    total_cost = (
        float(executions["AI Execution Cost in USD"].fillna(0).sum())
        if total_executions
        else None
    )
    average_cost = total_cost / total_executions if total_cost is not None else None
    cost_per_success = (
        total_cost / successful_count
        if total_cost is not None and successful_count
        else None
    )
    net_hours_saved = (
        float(net_saved_minutes(successful).sum() / 60)
        if successful_count
        else None
    )
    modeled = calculate_business_value_scenario(
        successful_executions=successful,
        total_ai_cost=total_cost,
        row_count=total_executions,
        hourly_cost=assumptions["hourly_cost_usd"],
        realization_percent=assumptions["productivity_realization_percent"],
        additional_review_percent=assumptions["additional_review_percent"],
        ai_cost_multiplier=assumptions["ai_cost_multiplier"],
        platform_cost=assumptions["platform_cost_usd"],
    )

    source_dates = [
        values.dropna()
        for values in (
            pd.to_datetime(source.users["Registration Date"], errors="coerce"),
            pd.to_datetime(source.login_events["Login Timestamp"], errors="coerce"),
            pd.to_datetime(source.executions["Execution Date"], errors="coerce"),
        )
    ]
    source_dates = [values for values in source_dates if not values.empty]
    latest_observed = (
        max(values.max() for values in source_dates).date()
        if source_dates
        else None
    )
    freshness = {
        "latest_observed_date": (
            latest_observed.isoformat() if latest_observed is not None else None
        ),
        "days_since_latest_observation": (
            (date.today() - latest_observed).days
            if latest_observed is not None
            else None
        ),
    }

    context = {
        "reporting_metadata": {
            "reporting_start_date": reporting_start,
            "reporting_end_date": reporting_end,
            "selected_filters": filters,
            "data_generation_type": "synthetic",
            "data_freshness": freshness,
        },
        **metric_sections,
        "business_value_metrics": {
            "observed": {
                "total_estimated_ai_execution_cost_usd": total_cost,
                "average_execution_cost_usd": average_cost,
                "cost_per_successful_execution_usd": cost_per_success,
                "estimated_net_human_hours_saved": net_hours_saved,
            },
            "modeled": {
                "assumptions": assumptions,
                "outcomes": modeled,
            },
        },
        "business_definitions_assumptions_and_data_limitations": {
            "business_definitions": [
                "Adoption counts registered users on or before the reporting end date; logins and workflow use are cumulative through that date.",
                "A workflow user has at least one execution, regardless of status. Workflow adoption is workflow users divided by registered users.",
                "Login-to-execution conversion is the share of logged-in users who also executed a workflow by the reporting end date.",
                "DAU, WAU, and MAU count distinct workflow users in trailing 1-day, 7-day, and 30-day windows ending on the reporting end date.",
                "Retention follows the dashboard's complete-calendar-month comparison; inactive users means users active in the preceding month but not the reference month.",
                "Performance metrics use executions within the selected dates, departments, therapeutic areas, agents, and statuses; success rate uses all filtered executions as its denominator.",
                "Net human hours saved uses successful executions only: estimated manual effort less review time, clipped at zero per execution, then summed and divided by 60.",
            ],
            "assumptions": [
                "The business value outcomes are modeled, not observed financial results.",
                "The standalone context uses the dashboard's Base Case simulator assumptions unless scenario_assumptions are supplied.",
                "Agent filters apply to performance and business-value metrics; adoption, engagement, and retention preserve dashboard user-population definitions and do not filter by agent.",
            ],
            "data_limitations": [
                "The current source datasets are explicitly synthetic demonstration data, not production telemetry.",
                "First observed workflow activity is only a proxy for first-ever use; activity before the source observation window is unavailable.",
                "Estimated human effort and review time are inputs to a productivity estimate and do not prove realized time or cash savings.",
                "An unavailable or undefined metric is represented as null; no individual-level records or identifiers are included.",
            ],
        },
    }
    return _json_safe(context)


if __name__ == "__main__":
    print(json.dumps(build_executive_context(), indent=2, allow_nan=False))
