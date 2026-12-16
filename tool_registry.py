"""Strict OpenAI function schemas and an explicit analytics-tool allowlist."""

from __future__ import annotations

import json
import math
from typing import Any, Callable

import analytics_tools


class ToolRegistryError(ValueError):
    """Raised when an unapproved tool or invalid arguments are requested."""


_FILTER_PROPERTIES = {
    "start_date": {"type": ["string", "null"], "description": "Inclusive start date, YYYY-MM-DD; null selects the dataset default."},
    "end_date": {"type": ["string", "null"], "description": "Inclusive end date, YYYY-MM-DD; null selects the dataset default."},
    "departments": {"type": "array", "items": {"type": "string"}, "description": "Department values from the dataset; use [] for all."},
    "therapeutic_areas": {"type": "array", "items": {"type": "string"}, "description": "Therapeutic Area values from the dataset; use [] for all."},
    "agents": {"type": "array", "items": {"type": "string"}, "description": "AI Agent values from the dataset; use [] for all."},
    "execution_statuses": {"type": "array", "items": {"type": "string"}, "description": "Execution Status values from the dataset; use [] for all."},
}
_FILTER_REQUIRED = list(_FILTER_PROPERTIES)
_SCENARIO_PROPERTIES = {
    "hourly_cost_usd": {"type": ["number", "null"], "description": "Assumed hourly labor cost in USD; null uses the dashboard Base Case."},
    "productivity_realization_percent": {"type": ["number", "null"], "description": "Assumed productivity realization from 0 to 100 percent; null uses Base Case."},
    "additional_review_percent": {"type": ["number", "null"], "description": "Additional review time percentage; null uses Base Case."},
    "ai_cost_multiplier": {"type": ["number", "null"], "description": "Multiplier applied to estimated AI execution cost; null uses Base Case."},
    "platform_cost_usd": {"type": ["number", "null"], "description": "Aggregate modeled platform operating cost in USD; null uses Base Case."},
}
_SCENARIO_REQUIRED = list(_SCENARIO_PROPERTIES)
_COMPARISON_PROPERTIES = {
    name: _SCENARIO_PROPERTIES[name]
    for name in (
        "hourly_cost_usd",
        "productivity_realization_percent",
        "additional_review_percent",
    )
}


def _is_finite_number(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


_DESCRIPTIONS = {
    "get_platform_overview": "Use for a high-level, aggregate summary across adoption, engagement, reliability, costs, and modeled business value.",
    "get_adoption_metrics": "Use when asked about registered, logged-in, workflow users, adoption, engagement, or dashboard-defined retention.",
    "get_agent_performance": "Use to compare aggregate execution success, failures, timeouts, duration, and cost by agent.",
    "get_cost_analysis": "Use to analyze estimated execution spend, average cost, and cost per successful execution.",
    "get_business_value": "Use for estimated time saved and modeled productivity value, net business value, or ROI under explicit assumptions.",
    "compare_ai_agents": "Use for side-by-side agent execution cost and productivity estimates. It deliberately does not allocate platform overhead or report per-agent net value/ROI.",
}

TOOL_ALLOWLIST: dict[str, Callable[..., dict[str, Any]]] = {
    "get_platform_overview": analytics_tools.get_platform_overview,
    "get_adoption_metrics": analytics_tools.get_adoption_metrics,
    "get_agent_performance": analytics_tools.get_agent_performance,
    "get_cost_analysis": analytics_tools.get_cost_analysis,
    "get_business_value": analytics_tools.get_business_value,
    "compare_ai_agents": analytics_tools.compare_ai_agents,
}


def _schema_for(name: str) -> dict[str, Any]:
    properties = dict(_FILTER_PROPERTIES)
    required = list(_FILTER_REQUIRED)
    if name == "get_business_value":
        properties.update(_SCENARIO_PROPERTIES)
        required.extend(_SCENARIO_REQUIRED)
    elif name == "compare_ai_agents":
        properties.update(_COMPARISON_PROPERTIES)
        required.extend(_COMPARISON_PROPERTIES)
    return {
        "type": "function",
        "name": name,
        "description": _DESCRIPTIONS[name],
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


TOOL_SCHEMAS = tuple(_schema_for(name) for name in TOOL_ALLOWLIST)


def get_openai_tools() -> list[dict[str, Any]]:
    """Return fresh Responses API function schemas."""
    return json.loads(json.dumps(TOOL_SCHEMAS))


def validate_tool_arguments(
    tool_name: str,
    arguments: str | dict[str, Any],
) -> dict[str, Any]:
    if tool_name not in TOOL_ALLOWLIST:
        raise ToolRegistryError("Unknown analytics tool requested.")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ToolRegistryError("Tool arguments are not valid JSON.") from exc
    if not isinstance(arguments, dict):
        raise ToolRegistryError("Tool arguments must be a JSON object.")

    schema = next(item for item in TOOL_SCHEMAS if item["name"] == tool_name)
    properties = schema["parameters"]["properties"]
    required = set(schema["parameters"]["required"])
    provided = set(arguments)
    missing = required - provided
    unknown = provided - set(properties)
    if missing:
        raise ToolRegistryError(
            f"Missing required argument(s): {', '.join(sorted(missing))}."
        )
    if unknown:
        raise ToolRegistryError("Unexpected tool arguments are not allowed.")

    for name in _FILTER_REQUIRED:
        value = arguments[name]
        if name in {"start_date", "end_date"}:
            if value is not None and not isinstance(value, str):
                raise ToolRegistryError(f"{name} must be a date string or null.")
        elif not isinstance(value, list) or any(
            not isinstance(item, str) for item in value
        ):
            raise ToolRegistryError(f"{name} must be an array of strings.")

    if (arguments["start_date"] is None) != (arguments["end_date"] is None):
        raise ToolRegistryError("Both start_date and end_date must be set together.")

    scenario_names = (
        _SCENARIO_REQUIRED
        if tool_name == "get_business_value"
        else list(_COMPARISON_PROPERTIES)
        if tool_name == "compare_ai_agents"
        else ()
    )
    for name in scenario_names:
        value = arguments[name]
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not _is_finite_number(value)
        ):
            raise ToolRegistryError(f"{name} must be a finite number or null.")

    try:
        analytics_tools.validate_tool_filter_values(arguments)
    except ValueError as exc:
        raise ToolRegistryError(str(exc)) from exc
    return arguments


def execute_analytics_tool(tool_name: str, arguments: str | dict[str, Any]) -> dict[str, Any]:
    """Validate and execute exactly one allowlisted, read-only analytics function."""
    validated = validate_tool_arguments(tool_name, arguments)
    try:
        result = TOOL_ALLOWLIST[tool_name](**validated)
        # Reject any accidental non-JSON values or non-finite numbers at the boundary.
        return json.loads(json.dumps(result, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ToolRegistryError(f"Analytics tool could not process the arguments: {exc}") from exc
