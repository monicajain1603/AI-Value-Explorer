"""Deterministic leadership risk and opportunity rules for synthetic reporting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping


@dataclass(frozen=True)
class RiskThresholds:
    success_rate_below_percent: float = 85.0
    success_rate_decline_percentage_points: float = 5.0
    active_user_decline_percent: float = 10.0
    cost_per_successful_execution_increase_percent: float = 15.0
    workflow_volume_decline_percent: float = 15.0
    estimated_hours_saved_increase_percent: float = 10.0
    minimum_executions_for_rate: int = 30
    minimum_users_for_decline: int = 10
    minimum_executions_for_agent_ranking: int = 10


DEMONSTRATION_THRESHOLDS = RiskThresholds()
THRESHOLD_ASSUMPTION = (
    "All thresholds are configurable illustrative demonstration assumptions; "
    "they are not enterprise-approved targets or external benchmarks."
)
SEVERITY_MAPPING = {
    "Critical": "A configured threshold indicates an immediate reliability risk for leadership review.",
    "Warning": "A configured adverse period-over-period change warrants investigation.",
    "Opportunity": "A configured positive movement identifies a potential area to validate and scale.",
    "Stable": "The rule was evaluable and its configured threshold was not crossed.",
    "Insufficient Data": "Required period coverage, metric values, or minimum sample size was unavailable.",
}


def _validate_thresholds(thresholds: RiskThresholds) -> RiskThresholds:
    for name, value in asdict(thresholds).items():
        if name.startswith("minimum_"):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        elif (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or value < 0
        ):
            raise ValueError(f"{name} must be a finite non-negative number.")
    return thresholds


def _metric(period: Mapping[str, Any], section: str, name: str) -> Any:
    values = period.get(section)
    if not isinstance(values, Mapping):
        return None
    return values.get(name)


def _finding(
    *,
    rule_id: str,
    title: str,
    classification: str,
    metric_id: str,
    observed: Any,
    comparison: Any,
    threshold: Any,
    unit: str,
    rationale: str,
    change: Any = None,
    sample: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "finding_id": rule_id,
        "title": title,
        "classification": classification,
        "metric_id": metric_id,
        "observed_value": observed,
        "comparison_value": comparison,
        "change": change,
        "threshold": threshold,
        "unit": unit,
        "sample": dict(sample or {}),
        "rationale": rationale,
        "triggered": classification
        in {"Critical", "Warning", "Opportunity"},
    }


def detect_risks_and_opportunities(
    current: Mapping[str, Any],
    comparison: Mapping[str, Any],
    *,
    current_period_complete: bool = True,
    comparison_period_complete: bool = True,
    thresholds: RiskThresholds = DEMONSTRATION_THRESHOLDS,
) -> dict[str, Any]:
    """Evaluate every configured rule and return triggered, stable, or insufficient."""
    thresholds = _validate_thresholds(thresholds)
    periods_complete = current_period_complete and comparison_period_complete
    current_executions = _metric(
        current, "performance_metrics", "workflow_executions"
    )
    comparison_executions = _metric(
        comparison, "performance_metrics", "workflow_executions"
    )
    current_successes = _metric(
        current, "performance_metrics", "successful_executions"
    )
    comparison_successes = _metric(
        comparison, "performance_metrics", "successful_executions"
    )
    findings: list[dict[str, Any]] = []

    success_rate = _metric(
        current, "performance_metrics", "workflow_success_rate_percent"
    )
    success_rate_comparison = _metric(
        comparison, "performance_metrics", "workflow_success_rate_percent"
    )
    if not periods_complete or success_rate is None or current_executions is None:
        success_level_classification = "Insufficient Data"
        success_level_rationale = "Complete period coverage and a measured success rate are required."
    elif current_executions < thresholds.minimum_executions_for_rate:
        success_level_classification = "Insufficient Data"
        success_level_rationale = (
            f"Current sample has fewer than {thresholds.minimum_executions_for_rate} executions."
        )
    elif success_rate < thresholds.success_rate_below_percent:
        success_level_classification = "Critical"
        success_level_rationale = "The observed success rate is below the configured demonstration threshold."
    else:
        success_level_classification = "Stable"
        success_level_rationale = "The observed success rate is at or above the configured demonstration threshold."
    findings.append(
        _finding(
            rule_id="success_rate_below_threshold",
            title="Workflow success rate",
            classification=success_level_classification,
            metric_id="period_metrics.current.performance_metrics.workflow_success_rate_percent",
            observed=success_rate,
            comparison=success_rate_comparison,
            threshold=thresholds.success_rate_below_percent,
            unit="percent",
            rationale=success_level_rationale,
            sample={"current_executions": current_executions},
        )
    )

    success_change = (
        float(success_rate) - float(success_rate_comparison)
        if success_rate is not None and success_rate_comparison is not None
        else None
    )
    rate_sample_ok = (
        isinstance(current_executions, int)
        and isinstance(comparison_executions, int)
        and current_executions >= thresholds.minimum_executions_for_rate
        and comparison_executions >= thresholds.minimum_executions_for_rate
    )
    if (
        not periods_complete
        or success_change is None
        or not rate_sample_ok
    ):
        success_change_classification = "Insufficient Data"
        success_change_rationale = (
            "Both complete periods and the configured minimum execution sample are required."
        )
    elif success_change < -thresholds.success_rate_decline_percentage_points:
        success_change_classification = "Warning"
        success_change_rationale = (
            "The workflow success rate declined by more than the configured number of percentage points."
        )
    else:
        success_change_classification = "Stable"
        success_change_rationale = (
            "The workflow success-rate decline did not exceed the configured threshold."
        )
    findings.append(
        _finding(
            rule_id="success_rate_decline",
            title="Success-rate period change",
            classification=success_change_classification,
            metric_id="changes.workflow_success_rate_percent",
            observed=success_rate,
            comparison=success_rate_comparison,
            threshold=thresholds.success_rate_decline_percentage_points,
            unit="percentage points",
            rationale=success_change_rationale,
            change=success_change,
            sample={
                "current_executions": current_executions,
                "comparison_executions": comparison_executions,
            },
        )
    )

    active_users = _metric(
        current, "adoption_metrics", "distinct_active_workflow_users_in_period"
    )
    active_users_comparison = _metric(
        comparison, "adoption_metrics", "distinct_active_workflow_users_in_period"
    )
    active_user_change_percent = (
        (float(active_users) - float(active_users_comparison))
        / float(active_users_comparison)
        * 100
        if active_users is not None and active_users_comparison not in (None, 0)
        else None
    )
    if (
        not periods_complete
        or active_users is None
        or active_users_comparison is None
        or active_users_comparison < thresholds.minimum_users_for_decline
    ):
        active_classification = "Insufficient Data"
        active_rationale = (
            "Complete periods and the configured minimum comparison-period user sample are required."
        )
    elif active_user_change_percent < -thresholds.active_user_decline_percent:
        active_classification = "Warning"
        active_rationale = "Distinct active workflow users declined beyond the configured threshold."
    else:
        active_classification = "Stable"
        active_rationale = "Distinct active workflow users did not decline beyond the configured threshold."
    findings.append(
        _finding(
            rule_id="active_user_decline",
            title="Active workflow users",
            classification=active_classification,
            metric_id="changes.distinct_active_workflow_users_in_period",
            observed=active_users,
            comparison=active_users_comparison,
            threshold=thresholds.active_user_decline_percent,
            unit="percent decrease",
            rationale=active_rationale,
            change=active_user_change_percent,
            sample={
                "current_active_users": active_users,
                "comparison_active_users": active_users_comparison,
            },
        )
    )

    current_cost = _metric(
        current, "performance_metrics", "cost_per_successful_execution_usd"
    )
    comparison_cost = _metric(
        comparison, "performance_metrics", "cost_per_successful_execution_usd"
    )
    cost_change_percent = (
        (float(current_cost) - float(comparison_cost))
        / float(comparison_cost)
        * 100
        if current_cost is not None and comparison_cost not in (None, 0)
        else None
    )
    cost_sample_ok = (
        isinstance(current_executions, int)
        and isinstance(comparison_executions, int)
        and current_executions >= thresholds.minimum_executions_for_rate
        and comparison_executions >= thresholds.minimum_executions_for_rate
        and isinstance(current_successes, int)
        and isinstance(comparison_successes, int)
        and current_successes > 0
        and comparison_successes > 0
    )
    if (
        not periods_complete
        or current_cost is None
        or comparison_cost is None
        or cost_change_percent is None
        or not cost_sample_ok
    ):
        cost_classification = "Insufficient Data"
        cost_rationale = "Both complete periods, measurable successful executions, and adequate samples are required."
    elif cost_change_percent > thresholds.cost_per_successful_execution_increase_percent:
        cost_classification = "Warning"
        cost_rationale = "Cost per successful execution increased beyond the configured threshold."
    else:
        cost_classification = "Stable"
        cost_rationale = "Cost per successful execution did not increase beyond the configured threshold."
    findings.append(
        _finding(
            rule_id="cost_per_successful_execution_increase",
            title="Cost per successful execution",
            classification=cost_classification,
            metric_id="changes.cost_per_successful_execution_usd",
            observed=current_cost,
            comparison=comparison_cost,
            threshold=thresholds.cost_per_successful_execution_increase_percent,
            unit="percent increase",
            rationale=cost_rationale,
            change=cost_change_percent,
            sample={
                "current_executions": current_executions,
                "comparison_executions": comparison_executions,
                "current_successes": current_successes,
                "comparison_successes": comparison_successes,
            },
        )
    )

    current_volume = current_executions
    comparison_volume = comparison_executions
    volume_change_percent = (
        (float(current_volume) - float(comparison_volume))
        / float(comparison_volume)
        * 100
        if current_volume is not None and comparison_volume not in (None, 0)
        else None
    )
    if (
        not periods_complete
        or current_volume is None
        or comparison_volume is None
        or comparison_volume < thresholds.minimum_executions_for_rate
    ):
        volume_classification = "Insufficient Data"
        volume_rationale = "Complete periods and the configured minimum comparison-period execution sample are required."
    elif volume_change_percent < -thresholds.workflow_volume_decline_percent:
        volume_classification = "Warning"
        volume_rationale = "Workflow volume declined beyond the configured threshold."
    else:
        volume_classification = "Stable"
        volume_rationale = "Workflow volume did not decline beyond the configured threshold."
    findings.append(
        _finding(
            rule_id="workflow_volume_decline",
            title="Workflow execution volume",
            classification=volume_classification,
            metric_id="changes.workflow_executions",
            observed=current_volume,
            comparison=comparison_volume,
            threshold=thresholds.workflow_volume_decline_percent,
            unit="percent decrease",
            rationale=volume_rationale,
            change=volume_change_percent,
            sample={
                "current_executions": current_volume,
                "comparison_executions": comparison_volume,
            },
        )
    )

    hours_saved = _metric(
        current, "business_value_metrics", "estimated_net_human_hours_saved"
    )
    hours_saved_comparison = _metric(
        comparison, "business_value_metrics", "estimated_net_human_hours_saved"
    )
    hours_change_percent = (
        (float(hours_saved) - float(hours_saved_comparison))
        / float(hours_saved_comparison)
        * 100
        if hours_saved is not None and hours_saved_comparison not in (None, 0)
        else None
    )
    if (
        not periods_complete
        or hours_saved is None
        or hours_saved_comparison in (None, 0)
        or not isinstance(comparison_executions, int)
        or comparison_executions < thresholds.minimum_executions_for_rate
    ):
        hours_classification = "Insufficient Data"
        hours_rationale = "Complete periods, a positive comparison estimate, and an adequate comparison sample are required."
    elif hours_change_percent > thresholds.estimated_hours_saved_increase_percent:
        hours_classification = "Opportunity"
        hours_rationale = (
            "Estimated net hours saved increased beyond the configured threshold; "
            "this is a modeled productivity opportunity, not verified savings."
        )
    else:
        hours_classification = "Stable"
        hours_rationale = "Estimated net hours saved did not increase beyond the configured threshold."
    findings.append(
        _finding(
            rule_id="estimated_hours_saved_increase",
            title="Estimated net hours saved",
            classification=hours_classification,
            metric_id="changes.estimated_net_human_hours_saved",
            observed=hours_saved,
            comparison=hours_saved_comparison,
            threshold=thresholds.estimated_hours_saved_increase_percent,
            unit="percent increase",
            rationale=hours_rationale,
            change=hours_change_percent,
            sample={
                "current_executions": current_executions,
                "comparison_executions": comparison_executions,
            },
        )
    )

    return {
        "findings": findings,
        "triggered_rule_ids": [
            item["finding_id"] for item in findings if item["triggered"]
        ],
        "thresholds": asdict(thresholds),
        "threshold_assumption": THRESHOLD_ASSUMPTION,
        "severity_mapping": dict(SEVERITY_MAPPING),
    }


__all__ = [
    "DEMONSTRATION_THRESHOLDS",
    "RiskThresholds",
    "SEVERITY_MAPPING",
    "THRESHOLD_ASSUMPTION",
    "detect_risks_and_opportunities",
]
