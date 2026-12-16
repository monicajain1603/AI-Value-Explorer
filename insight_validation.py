"""Deterministic checks for structured insight reports and metric references."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from pydantic import ValidationError

from insight_schemas import ExecutiveInsightReport, MetricReference


METRIC_SECTIONS = {
    "adoption_metrics",
    "engagement_metrics",
    "retention_metrics",
    "performance_metrics",
    "business_value_metrics",
}
_MISSING = object()


@dataclass(frozen=True)
class InsightValidationResult:
    schema_valid: bool
    schema_issues: tuple[str, ...]
    unsupported_references: tuple[str, ...]
    unavailable_references: tuple[str, ...]
    numerical_inconsistencies: tuple[str, ...]
    recommendation_issues: tuple[str, ...]

    @property
    def has_warnings(self) -> bool:
        return any(
            (
                self.schema_issues,
                self.unsupported_references,
                self.unavailable_references,
                self.numerical_inconsistencies,
                self.recommendation_issues,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["has_warnings"] = self.has_warnings
        return result


def _numeric_metric_ids(context: dict[str, Any]) -> set[str]:
    metric_ids: set[str] = set()

    def visit(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, f"{path}.{key}" if path else str(key))
        elif value is None or (
            isinstance(value, (int, float)) and not isinstance(value, bool)
        ):
            metric_ids.add(path)

    for section in METRIC_SECTIONS:
        value = context.get(section)
        if isinstance(value, dict):
            visit(value, section)
    return metric_ids


def _get_path(context: dict[str, Any], metric_id: str) -> Any:
    current: Any = context
    for part in metric_id.split("."):
        if not part or not isinstance(current, dict) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _report_references(
    report: ExecutiveInsightReport,
) -> list[MetricReference]:
    references = list(report.executive_summary.metric_references)
    observation_groups = (
        report.adoption_engagement_observations,
        report.operational_performance_observations,
        report.business_value_observations,
        report.business_risks,
        report.prioritized_recommendations,
        report.data_limitations,
    )
    for group in observation_groups:
        for item in group:
            references.extend(item.metric_references)
    return references


def validate_executive_report(
    report: ExecutiveInsightReport | dict[str, Any],
    business_context: dict[str, Any],
) -> InsightValidationResult:
    """Validate shape, metric paths, and exact reported metric values."""
    try:
        parsed_report = ExecutiveInsightReport.model_validate(report)
    except ValidationError:
        return InsightValidationResult(
            schema_valid=False,
            schema_issues=("Report does not match the executive insight schema.",),
            unsupported_references=(),
            unavailable_references=(),
            numerical_inconsistencies=(),
            recommendation_issues=(),
        )

    valid_metric_ids = _numeric_metric_ids(business_context)
    unsupported: set[str] = set()
    unavailable: set[str] = set()
    inconsistent: set[str] = set()

    for reference in _report_references(parsed_report):
        metric_id = reference.metric_id
        if metric_id not in valid_metric_ids:
            unsupported.add(metric_id)
            continue
        expected = _get_path(business_context, metric_id)
        if expected is None:
            unavailable.add(metric_id)
            if reference.value is not None:
                inconsistent.add(
                    f"{metric_id}: context value is unavailable but report cited "
                    f"{reference.value}."
                )
        elif reference.value is None or not math.isclose(
            float(reference.value),
            float(expected),
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            inconsistent.add(
                f"{metric_id}: report cited {reference.value}; context contains "
                f"{expected}."
            )

    priorities = [
        item.priority for item in parsed_report.prioritized_recommendations
    ]
    recommendation_issues = []
    if len(priorities) != 3 or set(priorities) != {1, 2, 3}:
        recommendation_issues.append(
            "Recommendations must contain priorities 1, 2, and 3 exactly once."
        )

    return InsightValidationResult(
        schema_valid=True,
        schema_issues=(),
        unsupported_references=tuple(sorted(unsupported)),
        unavailable_references=tuple(sorted(unavailable)),
        numerical_inconsistencies=tuple(sorted(inconsistent)),
        recommendation_issues=tuple(recommendation_issues),
    )
