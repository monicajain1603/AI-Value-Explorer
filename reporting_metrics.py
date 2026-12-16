"""Aggregate reporting-period calculations built on dashboard business logic."""

from __future__ import annotations

from datetime import date, datetime, timedelta
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from adoption_metrics import AdoptionData, calculate_adoption_analytics, load_adoption_data
from analytics_tools import calculate_execution_metrics
from business_value_metrics import (
    SCENARIO_PRESETS,
    calculate_business_value_scenario,
    net_saved_minutes,
)
from context_builder import PROJECT_DIR
from risk_detection import DEMONSTRATION_THRESHOLDS, RiskThresholds


REPORTING_FREQUENCIES = ("Weekly", "Monthly", "Custom date range")
BASE_CASE_ASSUMPTIONS = {
    "hourly_cost_usd": float(SCENARIO_PRESETS["Base Case"]["scenario_hourly_cost"]),
    "productivity_realization_percent": float(
        SCENARIO_PRESETS["Base Case"]["scenario_realization"]
    ),
    "additional_review_percent": float(
        SCENARIO_PRESETS["Base Case"]["scenario_extra_review"]
    ),
    "ai_cost_multiplier": float(
        SCENARIO_PRESETS["Base Case"]["scenario_ai_cost_multiplier"]
    ),
    "platform_cost_usd": float(
        SCENARIO_PRESETS["Base Case"]["scenario_platform_cost"]
    ),
}

CHANGE_METRICS = {
    "registered_users_as_of_period_end": "count",
    "distinct_logged_in_users_in_period": "count",
    "distinct_active_workflow_users_in_period": "count",
    "workflow_executions": "count",
    "successful_executions": "count",
    "failure_rate_percent": "percentage_points",
    "timeout_rate_percent": "percentage_points",
    "workflow_success_rate_percent": "percentage_points",
    "total_ai_execution_cost_usd": "currency",
    "cost_per_successful_execution_usd": "currency",
    "estimated_net_human_hours_saved": "hours",
    "estimated_productivity_opportunity_usd": "currency",
}
MINIMUM_EXECUTIONS_FOR_AGENT_RANKING = (
    DEMONSTRATION_THRESHOLDS.minimum_executions_for_agent_ranking
)


def _as_date(value: date | datetime | pd.Timestamp | str, name: str) -> date:
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{name} must use YYYY-MM-DD format.") from exc
        if parsed.isoformat() != value:
            raise ValueError(f"{name} must use YYYY-MM-DD format.")
        return parsed
    raise ValueError(f"{name} must be a date or ISO date string.")


def _python_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _python_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_python_value(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if pd.isna(value):
        return None
    return value


def get_data_coverage(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Return observed date bounds without consulting the machine's current date."""
    data = load_adoption_data(data_dir or PROJECT_DIR)
    date_columns = (
        (data.users, "Registration Date"),
        (data.login_events, "Login Timestamp"),
        (data.executions, "Execution Date"),
    )
    observed = []
    for frame, column in date_columns:
        if column in frame:
            values = pd.to_datetime(frame[column], errors="coerce").dropna()
            if not values.empty:
                observed.append(values.dt.normalize())
    if not observed:
        return {
            "start_date": None,
            "end_date": None,
            "basis": "No valid source dates are available.",
        }
    return {
        "start_date": min(values.min() for values in observed).date().isoformat(),
        "end_date": max(values.max() for values in observed).date().isoformat(),
        "basis": (
            "Inferred from the earliest and latest observed registration, login, "
            "and execution dates; the datasets do not provide an extraction watermark."
        ),
    }


def _month_bounds(month: pd.Period) -> tuple[date, date]:
    return month.start_time.date(), month.end_time.date()


def _latest_complete_week(coverage_end: date) -> tuple[date, date]:
    days_since_sunday = (coverage_end.weekday() + 1) % 7
    end = coverage_end - timedelta(days=days_since_sunday)
    return end - timedelta(days=6), end


def _latest_complete_month(coverage_end: date) -> tuple[date, date]:
    month = pd.Period(coverage_end, freq="M")
    if coverage_end < month.end_time.date():
        month -= 1
    return _month_bounds(month)


def available_reporting_periods(
    frequency: str,
    *,
    data_dir: str | Path | None = None,
) -> list[dict[str, str]]:
    """List full calendar periods within the observed source date bounds."""
    if frequency not in {"Weekly", "Monthly"}:
        raise ValueError("frequency must be Weekly or Monthly.")
    coverage = get_data_coverage(data_dir)
    if not coverage["start_date"] or not coverage["end_date"]:
        return []
    coverage_start = date.fromisoformat(coverage["start_date"])
    coverage_end = date.fromisoformat(coverage["end_date"])
    periods: list[dict[str, str]] = []

    if frequency == "Weekly":
        first_monday = coverage_start + timedelta(
            days=(7 - coverage_start.weekday()) % 7
        )
        current_start, current_end = first_monday, first_monday + timedelta(days=6)
        while current_end <= coverage_end:
            periods.append(
                {
                    "start_date": current_start.isoformat(),
                    "end_date": current_end.isoformat(),
                    "label": (
                        f"{current_start.strftime('%b')} {current_start.day} - "
                        f"{current_end.strftime('%b')} {current_end.day}, "
                        f"{current_end.year}"
                    ),
                }
            )
            current_start += timedelta(days=7)
            current_end += timedelta(days=7)
    else:
        month = pd.Period(coverage_start, freq="M")
        if coverage_start > month.start_time.date():
            month += 1
        while month.end_time.date() <= coverage_end:
            start, end = _month_bounds(month)
            periods.append(
                {
                    "start_date": start.isoformat(),
                    "end_date": end.isoformat(),
                    "label": month.strftime("%B %Y"),
                }
            )
            month += 1
    return periods


def _previous_period(
    frequency: str, current_start: date, current_end: date
) -> tuple[date, date]:
    if frequency == "Weekly":
        return current_start - timedelta(days=7), current_end - timedelta(days=7)
    if frequency == "Monthly":
        previous_month = pd.Period(current_start, freq="M") - 1
        return _month_bounds(previous_month)
    day_count = (current_end - current_start).days + 1
    previous_end = current_start - timedelta(days=1)
    return previous_end - timedelta(days=day_count - 1), previous_end


def resolve_reporting_period(
    frequency: str = "Weekly",
    *,
    start_date: date | datetime | pd.Timestamp | str | None = None,
    end_date: date | datetime | pd.Timestamp | str | None = None,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve the selected period, its preceding equivalent, and completeness."""
    if frequency not in REPORTING_FREQUENCIES:
        raise ValueError(f"frequency must be one of {REPORTING_FREQUENCIES}.")
    coverage = get_data_coverage(data_dir)
    has_coverage = bool(coverage["start_date"] and coverage["end_date"])
    if not has_coverage and (
        frequency != "Custom date range" or start_date is None or end_date is None
    ):
        raise ValueError("The datasets do not contain dates for a reporting period.")
    coverage_start = (
        date.fromisoformat(coverage["start_date"]) if has_coverage else None
    )
    coverage_end = (
        date.fromisoformat(coverage["end_date"]) if has_coverage else None
    )

    if start_date is None and end_date is None:
        if coverage_end is None:
            raise ValueError("Choose a custom reporting range; no source dates are available.")
        if frequency == "Monthly":
            current_start, current_end = _latest_complete_month(coverage_end)
        else:
            current_start, current_end = _latest_complete_week(coverage_end)
    elif start_date is None or end_date is None:
        raise ValueError("Both reporting start and end dates must be supplied.")
    else:
        current_start = _as_date(start_date, "start_date")
        current_end = _as_date(end_date, "end_date")
    if current_start > current_end:
        raise ValueError("The reporting start date cannot be after its end date.")

    if frequency == "Weekly" and (
        current_start.weekday() != 0
        or current_end.weekday() != 6
        or (current_end - current_start).days != 6
    ):
        raise ValueError("Weekly periods must run Monday through Sunday.")
    if frequency == "Monthly":
        month = pd.Period(current_start, freq="M")
        if (current_start, current_end) != _month_bounds(month):
            raise ValueError("Monthly periods must cover one complete calendar month.")

    previous_start, previous_end = _previous_period(
        frequency, current_start, current_end
    )

    def period_object(period_start: date, period_end: date) -> dict[str, Any]:
        return {
            "start_date": period_start.isoformat(),
            "end_date": period_end.isoformat(),
            "label": f"{period_start.isoformat()} to {period_end.isoformat()}",
            "complete": bool(
                coverage_start is not None
                and coverage_end is not None
                and coverage_start <= period_start
                and period_end <= coverage_end
            ),
        }

    return {
        "frequency": frequency,
        "current_period": period_object(current_start, current_end),
        "comparison_period": period_object(previous_start, previous_end),
        "source_coverage": coverage,
    }


def _validate_filters(
    data: AdoptionData, filters: Mapping[str, Any] | None
) -> dict[str, list[str]]:
    filters = filters or {}
    accepted = {
        "departments": "Department",
        "therapeutic_areas": "Therapeutic Area",
        "agents": "Agent Name",
        "execution_statuses": "Execution Status",
    }
    unknown = set(filters) - set(accepted)
    if unknown:
        raise ValueError(f"Unknown reporting filter(s): {', '.join(sorted(unknown))}.")
    normalized: dict[str, list[str]] = {}
    for key, column in accepted.items():
        selected = filters.get(key) or []
        if not isinstance(selected, (list, tuple)) or any(
            not isinstance(value, str) or not value for value in selected
        ):
            raise ValueError(f"{key} must contain non-empty strings.")
        values = list(selected)
        if len(values) != len(set(values)):
            raise ValueError(f"{key} must not contain duplicates.")
        source = data.users[column] if key in {"departments", "therapeutic_areas"} else data.executions[column]
        unsupported = set(values) - set(source.dropna().astype(str))
        if unsupported:
            raise ValueError(f"Unsupported value supplied for {key}.")
        normalized[key] = values
    return normalized


def _period_metrics(
    data: AdoptionData,
    period: Mapping[str, Any],
    filters: Mapping[str, list[str]],
    assumptions: Mapping[str, float],
    minimum_agent_sample: int,
) -> dict[str, Any]:
    start = pd.Timestamp(period["start_date"]).normalize()
    end = pd.Timestamp(period["end_date"]).normalize()
    end_exclusive = end + pd.Timedelta(days=1)
    departments = list(filters["departments"])
    therapeutic_areas = list(filters["therapeutic_areas"])
    adoption = calculate_adoption_analytics(
        data,
        start,
        end,
        departments=departments or None,
        therapeutic_areas=therapeutic_areas or None,
    )["summary"]

    eligible_users = data.users[data.users["Registration Date"] < end_exclusive]
    if departments:
        eligible_users = eligible_users[eligible_users["Department"].isin(departments)]
    if therapeutic_areas:
        eligible_users = eligible_users[
            eligible_users["Therapeutic Area"].isin(therapeutic_areas)
        ]
    eligible_ids = set(eligible_users["User ID"])
    period_logins = data.login_events[
        data.login_events["Login Timestamp"].between(
            start, end_exclusive, inclusive="left"
        )
        & data.login_events["User ID"].isin(eligible_ids)
    ]

    executions = data.executions[
        data.executions["Execution Date"].between(
            start, end_exclusive, inclusive="left"
        )
    ].copy()
    for column, key in (
        ("Department", "departments"),
        ("Therapeutic Area", "therapeutic_areas"),
        ("Agent Name", "agents"),
        ("Execution Status", "execution_statuses"),
    ):
        if filters[key]:
            executions = executions[executions[column].isin(filters[key])]

    execution_metrics = calculate_execution_metrics(executions)
    successful = executions[executions["Execution Status"].eq("Successful")]
    business_value = calculate_business_value_scenario(
        successful_executions=successful,
        total_ai_cost=execution_metrics["total_estimated_ai_execution_cost_usd"],
        row_count=len(executions),
        hourly_cost=float(assumptions["hourly_cost_usd"]),
        realization_percent=float(assumptions["productivity_realization_percent"]),
        additional_review_percent=float(assumptions["additional_review_percent"]),
        ai_cost_multiplier=float(assumptions["ai_cost_multiplier"]),
        platform_cost=float(assumptions["platform_cost_usd"]),
    )

    agent_performance = []
    for name, agent_rows in executions.groupby("Agent Name", dropna=True, sort=True):
        agent_performance.append(
            {
                "agent_name": str(name),
                **calculate_execution_metrics(agent_rows),
            }
        )
    ranked_agents = [
        row
        for row in agent_performance
        if row["total_executions"] >= minimum_agent_sample
        and row["success_rate_percent"] is not None
    ]
    ranked_agents.sort(
        key=lambda row: (-row["success_rate_percent"], row["agent_name"])
    )

    cost_missing = (
        int(executions["AI Execution Cost in USD"].isna().sum())
        if "AI Execution Cost in USD" in executions
        else None
    )
    effort_missing = (
        int(successful["Estimated Manual Effort in Minutes"].isna().sum())
        if "Estimated Manual Effort in Minutes" in successful
        else None
    )
    review_missing = (
        int(successful["Human Review Time in Minutes"].isna().sum())
        if "Human Review Time in Minutes" in successful
        else None
    )
    source_data_available = bool(
        len(data.users) or len(data.login_events) or len(data.executions)
    )

    return {
        "period": dict(period),
        "adoption_metrics": {
            "registered_users_as_of_period_end": (
                int(adoption["registered_users"]) if source_data_available else None
            ),
            "logged_in_users_as_of_period_end": (
                int(adoption["logged_in_users"]) if source_data_available else None
            ),
            "workflow_users_as_of_period_end": (
                int(adoption["workflow_users"]) if source_data_available else None
            ),
            "distinct_logged_in_users_in_period": (
                int(period_logins["User ID"].nunique())
                if source_data_available
                else None
            ),
            "distinct_active_workflow_users_in_period": (
                int(adoption["period_workflow_users"])
                if source_data_available
                else None
            ),
            "login_penetration_percent": (
                adoption["login_penetration_pct"] if source_data_available else None
            ),
            "workflow_adoption_percent": (
                adoption["workflow_adoption_pct"] if source_data_available else None
            ),
            "login_penetration_denominator_registered_users": (
                int(adoption["registered_users"]) if source_data_available else None
            ),
            "workflow_adoption_denominator_registered_users": (
                int(adoption["registered_users"]) if source_data_available else None
            ),
        },
        "performance_metrics": {
            "workflow_executions": (
                execution_metrics["total_executions"]
                if source_data_available
                else None
            ),
            "successful_executions": (
                execution_metrics["successful_executions"]
                if source_data_available
                else None
            ),
            "failed_executions": (
                execution_metrics["failed_executions"]
                if source_data_available
                else None
            ),
            "timed_out_executions": (
                execution_metrics["timed_out_executions"]
                if source_data_available
                else None
            ),
            "failure_rate_percent": execution_metrics["failure_rate_percent"],
            "timeout_rate_percent": execution_metrics["timeout_rate_percent"],
            "workflow_success_rate_percent": execution_metrics[
                "success_rate_percent"
            ],
            "average_execution_duration_seconds": execution_metrics[
                "average_execution_duration_seconds"
            ],
            "total_ai_execution_cost_usd": execution_metrics[
                "total_estimated_ai_execution_cost_usd"
            ],
            "cost_per_successful_execution_usd": execution_metrics[
                "cost_per_successful_execution_usd"
            ],
        },
        "business_value_metrics": {
            "estimated_net_human_hours_saved": business_value["net_hours_saved"],
            "estimated_productivity_opportunity_usd": business_value[
                "gross_productivity_value_usd"
            ],
            "estimated_realized_productivity_value_usd": business_value[
                "realized_productivity_value_usd"
            ],
            "estimated_net_business_value_usd": business_value[
                "net_business_value_usd"
            ],
            "estimated_roi_percent": business_value["roi_percent"],
            "assumptions": dict(assumptions),
        },
        "agent_performance": agent_performance,
        "agent_rankings": {
            "minimum_executions_for_ranking": minimum_agent_sample,
            "highest_performing": ranked_agents[0] if ranked_agents else None,
            "lowest_performing": ranked_agents[-1] if ranked_agents else None,
        },
        "data_quality": {
            "period_complete": bool(period["complete"]),
            "source_data_available": source_data_available,
            "execution_records": int(len(executions)),
            "missing_execution_cost_records": cost_missing,
            "missing_manual_effort_records_on_successes": effort_missing,
            "missing_review_time_records_on_successes": review_missing,
            "missing_cost_assumption": (
                "Dashboard-compatible execution cost totals treat missing row "
                "costs as zero; the missing-record count is shown above."
            ),
            "missing_time_assumption": (
                "The existing net-saved-time calculation treats missing manual "
                "effort or review values as zero."
            ),
        },
    }


def _calculate_change(
    current: Any, previous: Any, change_type: str
) -> dict[str, Any]:
    if current is None or previous is None:
        return {
            "current_value": current,
            "comparison_value": previous,
            "absolute_change": None,
            "percentage_change": None,
            "change_type": change_type,
        }
    absolute = float(current) - float(previous)
    if change_type == "percentage_points":
        return {
            "current_value": current,
            "comparison_value": previous,
            "absolute_change": absolute,
            "percentage_change": None,
            "change_type": change_type,
        }
    percentage = (
        absolute / float(previous) * 100
        if float(previous) != 0
        else None
    )
    return {
        "current_value": current,
        "comparison_value": previous,
        "absolute_change": absolute,
        "percentage_change": percentage,
        "change_type": change_type,
    }


def build_reporting_metrics(
    frequency: str = "Weekly",
    *,
    start_date: date | datetime | pd.Timestamp | str | None = None,
    end_date: date | datetime | pd.Timestamp | str | None = None,
    filters: Mapping[str, Any] | None = None,
    scenario_assumptions: Mapping[str, float] | None = None,
    data_dir: str | Path | None = None,
    thresholds: RiskThresholds = DEMONSTRATION_THRESHOLDS,
) -> dict[str, Any]:
    """Build current and preceding-period aggregate metrics for reporting."""
    data = load_adoption_data(data_dir or PROJECT_DIR)
    periods = resolve_reporting_period(
        frequency,
        start_date=start_date,
        end_date=end_date,
        data_dir=data_dir,
    )
    selected_filters = _validate_filters(data, filters)
    assumptions = dict(BASE_CASE_ASSUMPTIONS)
    if scenario_assumptions:
        unknown = set(scenario_assumptions) - set(assumptions)
        if unknown:
            raise ValueError(
                f"Unknown scenario assumption(s): {', '.join(sorted(unknown))}."
            )
        assumptions.update(scenario_assumptions)
    for name, value in assumptions.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number.")
        if not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"{name} must be a finite non-negative number.")
        assumptions[name] = float(value)
    if assumptions["productivity_realization_percent"] > 100:
        raise ValueError("productivity_realization_percent cannot exceed 100.")

    current = _period_metrics(
        data,
        periods["current_period"],
        selected_filters,
        assumptions,
        thresholds.minimum_executions_for_agent_ranking,
    )
    comparison = _period_metrics(
        data,
        periods["comparison_period"],
        selected_filters,
        assumptions,
        thresholds.minimum_executions_for_agent_ranking,
    )
    changes = {}
    for metric_name, change_type in CHANGE_METRICS.items():
        current_value = None
        comparison_value = None
        for root, target in (
            (current, "current"),
            (comparison, "comparison"),
        ):
            value = None
            for section in (
                "adoption_metrics",
                "performance_metrics",
                "business_value_metrics",
            ):
                if metric_name in root[section]:
                    value = root[section][metric_name]
                    break
            if target == "current":
                current_value = value
            else:
                comparison_value = value
        changes[metric_name] = _calculate_change(
            current_value, comparison_value, change_type
        )

    limitations = [
        "All source data is synthetic demonstration data.",
        periods["source_coverage"]["basis"],
        "Adoption rates use registered users as of period end as the denominator, matching the dashboard; agent and status filters affect execution-derived metrics only.",
        "Productivity and net business value are modeled estimates, not verified cash savings.",
        "Agent success-rate rankings require at least "
        f"{thresholds.minimum_executions_for_agent_ranking} executions per agent and are descriptive, not statistical significance tests.",
        "Missing execution costs and time inputs follow the existing dashboard calculation and are disclosed in each period's data-quality section.",
    ]
    return _python_value(
        {
            "metadata": {
                **periods,
                "data_generation_type": "synthetic",
                "selected_filters": selected_filters,
                "scenario_assumptions": assumptions,
                "limitations": limitations,
            },
            "period_metrics": {
                "current": current,
                "comparison": comparison,
            },
            "changes": changes,
        }
    )


__all__ = [
    "BASE_CASE_ASSUMPTIONS",
    "CHANGE_METRICS",
    "MINIMUM_EXECUTIONS_FOR_AGENT_RANKING",
    "REPORTING_FREQUENCIES",
    "available_reporting_periods",
    "build_reporting_metrics",
    "get_data_coverage",
    "resolve_reporting_period",
]
