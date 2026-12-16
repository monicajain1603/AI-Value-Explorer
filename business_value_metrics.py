"""Reusable calculations for the dashboard's modeled business-value scenario."""

from __future__ import annotations

import pandas as pd


SCENARIO_PRESETS: dict[str, dict[str, int | float]] = {
    "Conservative": {
        "scenario_hourly_cost": 75,
        "scenario_realization": 25,
        "scenario_extra_review": 50,
        "scenario_ai_cost_multiplier": 1.5,
        "scenario_platform_cost": 50000,
    },
    "Base Case": {
        "scenario_hourly_cost": 100,
        "scenario_realization": 50,
        "scenario_extra_review": 0,
        "scenario_ai_cost_multiplier": 1.0,
        "scenario_platform_cost": 50000,
    },
    "Optimistic": {
        "scenario_hourly_cost": 150,
        "scenario_realization": 80,
        "scenario_extra_review": 0,
        "scenario_ai_cost_multiplier": 0.75,
        "scenario_platform_cost": 50000,
    },
}


def safe_divide(
    numerator: int | float | None, denominator: int | float | None
) -> float | None:
    if denominator is None or denominator == 0:
        return None
    return numerator / denominator


def net_saved_minutes(
    successful_executions: pd.DataFrame,
    additional_review_percent: float = 0,
) -> pd.Series:
    adjusted_review = (
        successful_executions["Human Review Time in Minutes"].fillna(0)
        * (1 + additional_review_percent / 100)
    )
    return (
        successful_executions["Estimated Manual Effort in Minutes"].fillna(0)
        - adjusted_review
    ).clip(lower=0)


def calculate_business_value_scenario(
    successful_executions: pd.DataFrame,
    total_ai_cost: float | None,
    row_count: int,
    hourly_cost: float,
    realization_percent: float,
    additional_review_percent: float,
    ai_cost_multiplier: float,
    platform_cost: float,
) -> dict[str, float | None]:
    """Calculate scenario outcomes using the dashboard's current definitions."""
    if not row_count:
        return {
            "net_hours_saved": None,
            "gross_productivity_value_usd": None,
            "realized_productivity_value_usd": None,
            "adjusted_ai_cost_usd": None,
            "total_modeled_cost_usd": None,
            "net_business_value_usd": None,
            "roi_percent": None,
            "break_even_hours": None,
        }

    net_hours_saved = (
        net_saved_minutes(successful_executions, additional_review_percent).sum()
        / 60
    )
    gross_value = net_hours_saved * hourly_cost
    realized_value = gross_value * realization_percent / 100
    adjusted_ai_cost = total_ai_cost * ai_cost_multiplier
    total_modeled_cost = adjusted_ai_cost + platform_cost
    net_business_value = realized_value - total_modeled_cost
    roi_ratio = safe_divide(net_business_value, total_modeled_cost)
    break_even_denominator = hourly_cost * realization_percent / 100

    return {
        "net_hours_saved": net_hours_saved,
        "gross_productivity_value_usd": gross_value,
        "realized_productivity_value_usd": realized_value,
        "adjusted_ai_cost_usd": adjusted_ai_cost,
        "total_modeled_cost_usd": total_modeled_cost,
        "net_business_value_usd": net_business_value,
        "roi_percent": roi_ratio * 100 if roi_ratio is not None else None,
        "break_even_hours": safe_divide(
            total_modeled_cost, break_even_denominator
        ),
    }
