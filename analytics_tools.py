"""Read-only, aggregate analytics tools backed by dashboard calculations."""

from __future__ import annotations

from datetime import date
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adoption_metrics import AdoptionData, calculate_adoption_analytics, load_adoption_data
from business_value_metrics import (
    SCENARIO_PRESETS,
    calculate_business_value_scenario,
    net_saved_minutes,
    safe_divide,
)
from context_builder import PROJECT_DIR, build_executive_context


_FILTER_KEYS = {
    "start_date",
    "end_date",
    "departments",
    "therapeutic_areas",
    "agents",
    "execution_statuses",
}
_SCENARIO_DEFAULTS = {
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

_METRIC_INFO = {
    "agent_count": ("agents", "Distinct AI agents represented in the filtered execution data."),
    "registered_users": ("users", "Distinct eligible registered users as of period end."),
    "logged_in_users": ("users", "Distinct eligible users with a login on or before period end."),
    "workflow_users": ("users", "Distinct eligible users with an execution on or before period end."),
    "login_penetration_percent": ("percent", "Logged-in users divided by registered users."),
    "workflow_adoption_percent": ("percent", "Workflow users divided by registered users."),
    "login_to_execution_conversion_percent": (
        "percent",
        "Users with both a login and workflow execution divided by logged-in users.",
    ),
    "dau": ("users", "Distinct workflow users active on the period end date."),
    "wau": ("users", "Distinct workflow users active in the trailing seven days."),
    "mau": ("users", "Distinct workflow users active in the trailing 30 days."),
    "dau_mau_percent": ("percent", "DAU divided by MAU, expressed as a percentage."),
    "wau_mau_percent": ("percent", "WAU divided by MAU, expressed as a percentage."),
    "new_users": ("users", "Users registered during the reporting period."),
    "returning_users": ("users", "Users active in the preceding and reference months."),
    "retained_users": ("users", "Previously active users also active in the reference month."),
    "reactivated_users": ("users", "Previously inactive users active in the reference month."),
    "inactive_users": ("users", "Users active in the preceding month but not reference month."),
    "monthly_retention_rate_percent": (
        "percent",
        "Dashboard monthly retention calculation for the selected period.",
    ),
    "total_executions": ("executions", "Execution records in the filtered period."),
    "successful_executions": ("executions", "Executions with status Successful."),
    "failed_executions": ("executions", "Executions with status Failed."),
    "timed_out_executions": ("executions", "Executions with status Timed Out."),
    "success_rate_percent": (
        "percent",
        "Successful executions divided by all filtered executions.",
    ),
    "failure_rate_percent": ("percent", "Failed executions divided by all filtered executions."),
    "timeout_rate_percent": (
        "percent",
        "Timed-out executions divided by all filtered executions.",
    ),
    "average_execution_duration_seconds": (
        "seconds",
        "Mean non-missing execution duration in the filtered period.",
    ),
    "total_estimated_ai_execution_cost_usd": (
        "USD",
        "Sum of estimated execution costs; missing row costs are treated as zero, matching the dashboard.",
    ),
    "average_execution_cost_usd": (
        "USD/execution",
        "Estimated execution cost divided by filtered execution count.",
    ),
    "cost_per_successful_execution_usd": (
        "USD/successful execution",
        "Estimated execution cost divided by successful execution count.",
    ),
    "estimated_net_human_hours_saved": (
        "hours",
        "Estimated manual effort minus review time for successful executions, clipped at zero per execution.",
    ),
    "estimated_productivity_value_usd": (
        "USD",
        "Estimated net human hours saved multiplied by the assumed hourly cost.",
    ),
    "estimated_realized_productivity_value_usd": (
        "USD",
        "Estimated productivity value multiplied by the assumed realization percentage.",
    ),
    "estimated_net_business_value_usd": (
        "USD",
        "Modeled realized productivity value minus modeled AI and platform costs.",
    ),
    "estimated_roi_percent": (
        "percent",
        "Modeled net business value divided by modeled total cost.",
    ),
    "net_hours_saved": ("hours", "Estimated net human hours saved from successful executions."),
    "gross_productivity_value_usd": ("USD", "Estimated net hours saved multiplied by assumed hourly cost."),
    "realized_productivity_value_usd": ("USD", "Gross productivity estimate multiplied by assumed realization percentage."),
    "adjusted_ai_cost_usd": ("USD", "Estimated execution cost multiplied by the scenario cost factor."),
    "total_modeled_cost_usd": ("USD", "Adjusted estimated AI execution cost plus aggregate platform operating cost."),
    "net_business_value_usd": ("USD", "Modeled realized productivity value minus modeled total cost."),
    "roi_percent": ("percent", "Modeled net business value divided by modeled total cost."),
    "break_even_hours": ("hours", "Modeled total cost divided by hourly cost times realization percentage."),
    "hourly_cost_usd": ("USD/hour", "Assumed labor cost per hour."),
    "productivity_realization_percent": ("percent", "Assumed share of productivity value realized."),
    "additional_review_percent": ("percent", "Assumed additional review time applied to successful executions."),
    "ai_cost_multiplier": ("multiplier", "Assumed multiplier applied to estimated AI execution cost."),
    "platform_cost_usd": ("USD", "Aggregate modeled platform operating cost."),
}


def _clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (pd.Timestamp, date)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if pd.isna(value):
        return None
    return value


def _valid_date(value: str | None, name: str) -> pd.Timestamp | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO date string or null.")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{name} must use YYYY-MM-DD format.") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"{name} must use YYYY-MM-DD format.")
    try:
        return pd.Timestamp(parsed)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} is outside the supported date range.") from exc


def _default_date_bounds(data: AdoptionData) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    date_series = (
        data.users["Registration Date"],
        data.login_events["Login Timestamp"],
        data.executions["Execution Date"],
    )
    available = [series.dropna() for series in date_series if not series.dropna().empty]
    if not available:
        return None, None
    executions = data.executions["Execution Date"].dropna()
    if not executions.empty:
        return executions.min().normalize(), executions.max().normalize()
    combined = pd.concat(available)
    return combined.min().normalize(), combined.max().normalize()


def _available_values(data: AdoptionData, name: str) -> set[str]:
    if name in {"Department", "Therapeutic Area"}:
        column = data.users[name]
    elif name == "Agent Name":
        column = data.executions[name]
    elif name == "Execution Status":
        column = data.executions[name]
    else:
        raise ValueError("Unsupported filter.")
    return set(column.dropna().astype(str))


def _normalize_filters(
    data: AdoptionData,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    departments: list[str] | None = None,
    therapeutic_areas: list[str] | None = None,
    agents: list[str] | None = None,
    execution_statuses: list[str] | None = None,
) -> tuple[pd.Timestamp | None, pd.Timestamp | None, dict[str, list[str]]]:
    start = _valid_date(start_date, "start_date")
    end = _valid_date(end_date, "end_date")
    if (start is None) != (end is None):
        raise ValueError("start_date and end_date must both be provided or both be null.")
    if start is None:
        start, end = _default_date_bounds(data)
    if start is not None and end is not None and start > end:
        raise ValueError("start_date cannot be after end_date.")
    if end is not None and end.date() == date.max:
        raise ValueError("end_date is outside the supported date range.")

    requested = {
        "departments": departments,
        "therapeutic_areas": therapeutic_areas,
        "agents": agents,
        "execution_statuses": execution_statuses,
    }
    dimensions = {
        "departments": "Department",
        "therapeutic_areas": "Therapeutic Area",
        "agents": "Agent Name",
        "execution_statuses": "Execution Status",
    }
    filters: dict[str, list[str]] = {}
    for key, column in dimensions.items():
        values = requested[key]
        if values is None:
            values = []
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value for value in values
        ):
            raise ValueError(f"{key} must be a list of non-empty strings.")
        if len(values) != len(set(values)):
            raise ValueError(f"{key} must not contain duplicate values.")
        unsupported = set(values) - _available_values(data, column)
        if unsupported:
            raise ValueError(f"Unsupported value supplied for {key}.")
        filters[key] = list(values)
    return start, end, filters


def validate_tool_filter_values(arguments: dict[str, Any]) -> None:
    """Validate filter names and values against the current dataset categories."""
    data = load_adoption_data(PROJECT_DIR)
    _normalize_filters(data, **{key: arguments.get(key) for key in _FILTER_KEYS})


def _filter_executions(
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    departments: list[str] | None = None,
    therapeutic_areas: list[str] | None = None,
    agents: list[str] | None = None,
    execution_statuses: list[str] | None = None,
) -> tuple[AdoptionData, pd.DataFrame, dict[str, Any]]:
    data = load_adoption_data(PROJECT_DIR)
    start, end, filters = _normalize_filters(
        data,
        start_date=start_date,
        end_date=end_date,
        departments=departments,
        therapeutic_areas=therapeutic_areas,
        agents=agents,
        execution_statuses=execution_statuses,
    )
    executions = data.executions.copy()
    if start is not None and end is not None:
        executions = executions[
            executions["Execution Date"].between(
                start, end + pd.Timedelta(days=1), inclusive="left"
            )
        ]
    for column, key in (
        ("Department", "departments"),
        ("Therapeutic Area", "therapeutic_areas"),
        ("Agent Name", "agents"),
        ("Execution Status", "execution_statuses"),
    ):
        if filters[key]:
            executions = executions[executions[column].isin(filters[key])]
    applied_filters = {
        "start_date": start.date().isoformat() if start is not None else None,
        "end_date": end.date().isoformat() if end is not None else None,
        **filters,
    }
    return data, executions, applied_filters


def _metric(name: str, value: Any) -> dict[str, Any]:
    unit, definition = _METRIC_INFO.get(name, ("value", "Calculated from the supplied dataset."))
    return {"value": _clean_json(value), "unit": unit, "definition": definition}


def _tool_result(
    name: str,
    applied_filters: dict[str, Any],
    metrics: dict[str, Any],
    *,
    assumptions: list[str] | None = None,
    limitations: list[str] | None = None,
) -> dict[str, Any]:
    return _clean_json(
        {
            "tool_name": name,
            "measurement_period": {
                "start_date": applied_filters["start_date"],
                "end_date": applied_filters["end_date"],
            },
            "applied_filters": applied_filters,
            "metrics": metrics,
            "assumptions": assumptions or [],
            "limitations": limitations or [],
        }
    )


def _context(
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    departments: list[str] | None = None,
    therapeutic_areas: list[str] | None = None,
    agents: list[str] | None = None,
    execution_statuses: list[str] | None = None,
    scenario_assumptions: dict[str, float] | None = None,
) -> dict[str, Any]:
    return build_executive_context(
        start_date=start_date,
        end_date=end_date,
        departments=departments,
        therapeutic_areas=therapeutic_areas,
        agents=agents,
        execution_statuses=execution_statuses,
        scenario_assumptions=scenario_assumptions,
        data_dir=PROJECT_DIR,
    )


def _context_metrics(
    context: dict[str, Any],
    sections: tuple[str, ...],
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}

    def add_values(prefix: str, values: Any) -> None:
        if isinstance(values, dict):
            for key, value in values.items():
                add_values(f"{prefix}.{key}" if prefix else key, value)
        elif isinstance(values, list):
            metrics[prefix] = {
                "value": _clean_json(values),
                "unit": "aggregate values",
                "definition": "Aggregated values returned by the existing dashboard calculation.",
            }
        else:
            metrics[prefix] = _metric(prefix.rsplit(".", 1)[-1], values)

    for section in sections:
        values = context.get(section, {})
        add_values(section, values)
    return metrics


def get_platform_overview(
    start_date: str | None = None,
    end_date: str | None = None,
    departments: list[str] | None = None,
    therapeutic_areas: list[str] | None = None,
    agents: list[str] | None = None,
    execution_statuses: list[str] | None = None,
) -> dict[str, Any]:
    """Summarize adoption, usage, reliability, and business value platform-wide."""
    _filter_executions(
        start_date=start_date,
        end_date=end_date,
        departments=departments,
        therapeutic_areas=therapeutic_areas,
        agents=agents,
        execution_statuses=execution_statuses,
    )
    context = _context(
        start_date=start_date,
        end_date=end_date,
        departments=departments,
        therapeutic_areas=therapeutic_areas,
        agents=agents,
        execution_statuses=execution_statuses,
    )
    metadata = context["reporting_metadata"]
    filters = metadata["selected_filters"]
    applied_filters = {
        "start_date": metadata["reporting_start_date"],
        "end_date": metadata["reporting_end_date"],
        **filters,
    }
    metrics = _context_metrics(
        context,
        (
            "adoption_metrics",
            "engagement_metrics",
            "retention_metrics",
            "performance_metrics",
            "business_value_metrics",
        ),
    )
    return _tool_result(
        "get_platform_overview",
        applied_filters,
        metrics,
        assumptions=[
            "Business value outputs are modeled estimates, not verified financial savings.",
            "Adoption and retention use dashboard user-population definitions; agent/status filters apply only to execution-derived metrics.",
        ],
        limitations=[
            "The source data is synthetic demonstration data.",
            "Metric references are aggregates; individual user or execution records are not returned.",
        ],
    )


def get_adoption_metrics(
    start_date: str | None = None,
    end_date: str | None = None,
    departments: list[str] | None = None,
    therapeutic_areas: list[str] | None = None,
    agents: list[str] | None = None,
    execution_statuses: list[str] | None = None,
) -> dict[str, Any]:
    """Report dashboard-defined registered, login, workflow, and engagement metrics."""
    _filter_executions(
        start_date=start_date,
        end_date=end_date,
        departments=departments,
        therapeutic_areas=therapeutic_areas,
        agents=agents,
        execution_statuses=execution_statuses,
    )
    context = _context(
        start_date=start_date,
        end_date=end_date,
        departments=departments,
        therapeutic_areas=therapeutic_areas,
        agents=agents,
        execution_statuses=execution_statuses,
    )
    metadata = context["reporting_metadata"]
    return _tool_result(
        "get_adoption_metrics",
        {
            "start_date": metadata["reporting_start_date"],
            "end_date": metadata["reporting_end_date"],
            **metadata["selected_filters"],
        },
        _context_metrics(
            context,
            ("adoption_metrics", "engagement_metrics", "retention_metrics"),
        ),
        assumptions=[
            "Registered, logged-in, and workflow-user counts are cumulative through period end as defined by the dashboard.",
            "Agent and execution-status selections do not narrow the adoption user population.",
        ],
        limitations=["The source data is synthetic demonstration data."],
    )


def calculate_execution_metrics(executions: pd.DataFrame) -> dict[str, Any]:
    """Calculate dashboard-defined aggregate execution and cost metrics."""
    total = int(len(executions))
    successful = int(executions["Execution Status"].eq("Successful").sum())
    failed = int(executions["Execution Status"].eq("Failed").sum())
    timed_out = int(executions["Execution Status"].eq("Timed Out").sum())
    total_cost = (
        float(executions["AI Execution Cost in USD"].fillna(0).sum())
        if total
        else None
    )
    duration = (
        float(executions["Execution Time in Seconds"].mean())
        if total and executions["Execution Time in Seconds"].notna().any()
        else None
    )
    return {
        "total_executions": total,
        "successful_executions": successful,
        "failed_executions": failed,
        "timed_out_executions": timed_out,
        "success_rate_percent": safe_divide(successful, total) * 100
        if total
        else None,
        "failure_rate_percent": safe_divide(failed, total) * 100 if total else None,
        "timeout_rate_percent": safe_divide(timed_out, total) * 100 if total else None,
        "total_estimated_ai_execution_cost_usd": total_cost,
        "average_execution_cost_usd": safe_divide(total_cost, total),
        "cost_per_successful_execution_usd": safe_divide(total_cost, successful),
        "average_execution_duration_seconds": duration,
    }


def _execution_metrics(executions: pd.DataFrame) -> dict[str, Any]:
    """Backward-compatible alias for the original internal helper."""
    return calculate_execution_metrics(executions)


def _by_agent(executions: pd.DataFrame) -> list[dict[str, Any]]:
    output = []
    for agent_name, group in executions.groupby("Agent Name", dropna=True, sort=True):
        metrics = calculate_execution_metrics(group)
        output.append(
            {
                "agent_name": str(agent_name),
                "metrics": {
                    key: _metric(key, value) for key, value in metrics.items()
                },
            }
        )
    return output


def get_agent_performance(
    start_date: str | None = None,
    end_date: str | None = None,
    departments: list[str] | None = None,
    therapeutic_areas: list[str] | None = None,
    agents: list[str] | None = None,
    execution_statuses: list[str] | None = None,
) -> dict[str, Any]:
    """Compare aggregate execution reliability and duration across selected agents."""
    _, executions, filters = _filter_executions(
        start_date=start_date,
        end_date=end_date,
        departments=departments,
        therapeutic_areas=therapeutic_areas,
        agents=agents,
        execution_statuses=execution_statuses,
    )
    return _tool_result(
        "get_agent_performance",
        filters,
        {
            "agent_count": _metric("agent_count", executions["Agent Name"].nunique()),
            "by_agent": {
                "value": _by_agent(executions),
                "unit": "aggregate agent summaries",
                "definition": "Each row groups filtered execution records by AI agent; it contains no execution-level records.",
            },
        },
        assumptions=["Success, failure, and timeout rates use each agent's filtered execution count as denominator."],
        limitations=["The source data is synthetic demonstration data."],
    )


def get_cost_analysis(
    start_date: str | None = None,
    end_date: str | None = None,
    departments: list[str] | None = None,
    therapeutic_areas: list[str] | None = None,
    agents: list[str] | None = None,
    execution_statuses: list[str] | None = None,
) -> dict[str, Any]:
    """Summarize observed estimated execution costs and cost efficiency."""
    _, executions, filters = _filter_executions(
        start_date=start_date,
        end_date=end_date,
        departments=departments,
        therapeutic_areas=therapeutic_areas,
        agents=agents,
        execution_statuses=execution_statuses,
    )
    return _tool_result(
        "get_cost_analysis",
        filters,
        {key: _metric(key, value) for key, value in calculate_execution_metrics(executions).items()},
        assumptions=[
            "Missing per-execution cost values are treated as zero, matching the dashboard calculation.",
            "Costs are dataset estimates, not invoices or verified cash expenditures.",
        ],
        limitations=["The source data is synthetic demonstration data."],
    )


def _scenario_assumptions(
    hourly_cost_usd: float | None,
    productivity_realization_percent: float | None,
    additional_review_percent: float | None,
    ai_cost_multiplier: float | None,
    platform_cost_usd: float | None,
) -> dict[str, float]:
    supplied = {
        "hourly_cost_usd": hourly_cost_usd,
        "productivity_realization_percent": productivity_realization_percent,
        "additional_review_percent": additional_review_percent,
        "ai_cost_multiplier": ai_cost_multiplier,
        "platform_cost_usd": platform_cost_usd,
    }
    result = dict(_SCENARIO_DEFAULTS)
    for name, value in supplied.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number or null.")
        try:
            finite = math.isfinite(value)
        except (OverflowError, TypeError, ValueError):
            finite = False
        if not finite or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number.")
        result[name] = float(value)
    if result["productivity_realization_percent"] > 100:
        raise ValueError("productivity_realization_percent cannot exceed 100.")
    return result


def get_business_value(
    start_date: str | None = None,
    end_date: str | None = None,
    departments: list[str] | None = None,
    therapeutic_areas: list[str] | None = None,
    agents: list[str] | None = None,
    execution_statuses: list[str] | None = None,
    hourly_cost_usd: float | None = None,
    productivity_realization_percent: float | None = None,
    additional_review_percent: float | None = None,
    ai_cost_multiplier: float | None = None,
    platform_cost_usd: float | None = None,
) -> dict[str, Any]:
    """Estimate saved time and modeled productivity/ROI under explicit assumptions."""
    _, executions, filters = _filter_executions(
        start_date=start_date,
        end_date=end_date,
        departments=departments,
        therapeutic_areas=therapeutic_areas,
        agents=agents,
        execution_statuses=execution_statuses,
    )
    assumptions = _scenario_assumptions(
        hourly_cost_usd,
        productivity_realization_percent,
        additional_review_percent,
        ai_cost_multiplier,
        platform_cost_usd,
    )
    successful = executions[executions["Execution Status"].eq("Successful")]
    execution_metrics = calculate_execution_metrics(executions)
    total_cost = execution_metrics["total_estimated_ai_execution_cost_usd"]
    outcomes = calculate_business_value_scenario(
        successful_executions=successful,
        total_ai_cost=total_cost,
        row_count=len(executions),
        hourly_cost=assumptions["hourly_cost_usd"],
        realization_percent=assumptions["productivity_realization_percent"],
        additional_review_percent=assumptions["additional_review_percent"],
        ai_cost_multiplier=assumptions["ai_cost_multiplier"],
        platform_cost=assumptions["platform_cost_usd"],
    )
    value_map = {
        "estimated_net_human_hours_saved": outcomes["net_hours_saved"],
        "estimated_productivity_value_usd": outcomes["gross_productivity_value_usd"],
        "estimated_realized_productivity_value_usd": outcomes[
            "realized_productivity_value_usd"
        ],
        "estimated_adjusted_ai_cost_usd": outcomes["adjusted_ai_cost_usd"],
        "estimated_total_modeled_cost_usd": outcomes["total_modeled_cost_usd"],
        "estimated_net_business_value_usd": outcomes["net_business_value_usd"],
        "estimated_roi_percent": outcomes["roi_percent"],
        "estimated_break_even_hours": outcomes["break_even_hours"],
    }
    return _tool_result(
        "get_business_value",
        filters,
        {
            **{key: _metric(key, value) for key, value in value_map.items()},
            "assumptions": {
                "value": assumptions,
                "unit": "scenario inputs",
                "definition": "Dashboard Base Case defaults unless overridden by supplied parameters.",
            },
        },
        assumptions=[
            "Time saved is estimated from successful executions only, with review time subtracted and negative per-execution values clipped to zero.",
            "Productivity value, realization, costs, net business value, and ROI are modeled scenario outputs, not verified financial savings.",
            "The platform operating cost is included once for this aggregate scenario, not allocated to individual agents.",
        ],
        limitations=["The source data is synthetic demonstration data."],
    )


def compare_ai_agents(
    start_date: str | None = None,
    end_date: str | None = None,
    departments: list[str] | None = None,
    therapeutic_areas: list[str] | None = None,
    agents: list[str] | None = None,
    execution_statuses: list[str] | None = None,
    hourly_cost_usd: float | None = None,
    productivity_realization_percent: float | None = None,
    additional_review_percent: float | None = None,
) -> dict[str, Any]:
    """Compare agent-level execution, cost, and productivity aggregates without allocating platform overhead."""
    _, executions, filters = _filter_executions(
        start_date=start_date,
        end_date=end_date,
        departments=departments,
        therapeutic_areas=therapeutic_areas,
        agents=agents,
        execution_statuses=execution_statuses,
    )
    assumptions = _scenario_assumptions(
        hourly_cost_usd,
        productivity_realization_percent,
        additional_review_percent,
        None,
        None,
    )
    comparison_assumptions = {
        key: assumptions[key]
        for key in (
            "hourly_cost_usd",
            "productivity_realization_percent",
            "additional_review_percent",
        )
    }
    rows = []
    for agent_name, group in executions.groupby("Agent Name", dropna=True, sort=True):
        metrics = calculate_execution_metrics(group)
        successful = group[group["Execution Status"].eq("Successful")]
        hours_saved = (
            float(net_saved_minutes(successful, assumptions["additional_review_percent"]).sum() / 60)
            if len(successful)
            else None
        )
        productivity_value = (
            hours_saved * assumptions["hourly_cost_usd"]
            if hours_saved is not None
            else None
        )
        realized_value = (
            productivity_value * assumptions["productivity_realization_percent"] / 100
            if productivity_value is not None
            else None
        )
        metrics.update(
            {
                "estimated_net_human_hours_saved": hours_saved,
                "estimated_productivity_value_usd": productivity_value,
                "estimated_realized_productivity_value_usd": realized_value,
            }
        )
        rows.append(
            {
                "agent_name": str(agent_name),
                "metrics": {
                    key: _metric(key, value) for key, value in metrics.items()
                },
            }
        )
    return _tool_result(
        "compare_ai_agents",
        filters,
        {
            "by_agent": {
                "value": rows,
                "unit": "aggregate agent summaries",
                "definition": "Comparison of filtered execution metrics and modeled productivity estimates by agent.",
            },
            "scenario_assumptions": {
                "value": comparison_assumptions,
                "unit": "scenario inputs",
                "definition": "Defaults and supplied assumptions used only for time/productivity estimates; platform cost is not allocated to agent rows.",
            },
            "platform_operating_cost_allocation": {
                "value": None,
                "unit": "USD",
                "definition": "Not allocated to agents; no supported allocation basis is available.",
            },
        },
        assumptions=[
            "Per-agent execution costs include only estimated execution costs recorded for that agent.",
            "Per-agent productivity value is modeled from successful executions and supplied/default scenario assumptions.",
            "Platform operating cost is not allocated to each agent; therefore per-agent net business value and ROI are not reported.",
        ],
        limitations=["The source data is synthetic demonstration data."],
    )


__all__ = [
    "compare_ai_agents",
    "get_adoption_metrics",
    "get_agent_performance",
    "get_business_value",
    "get_cost_analysis",
    "get_platform_overview",
]
