"""Configurable token-price estimates, separate from business value calculations."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from typing import Any, Mapping


PRICING_ENVIRONMENT_VARIABLE = "AI_VALUE_EXPLORER_MODEL_PRICING_JSON"


@dataclass(frozen=True)
class ModelPricing:
    input_usd_per_million_tokens: float
    cached_input_usd_per_million_tokens: float
    output_usd_per_million_tokens: float


def load_model_pricing(
    raw_config: str | None = None,
) -> dict[str, ModelPricing]:
    """Load per-model rates from JSON config; no model rates are assumed."""
    if raw_config is None:
        raw_config = os.getenv(PRICING_ENVIRONMENT_VARIABLE)
    if not raw_config:
        return {}
    try:
        config = json.loads(raw_config)
    except json.JSONDecodeError as exc:
        raise ValueError("Model pricing configuration is not valid JSON.") from exc
    if not isinstance(config, dict):
        raise ValueError("Model pricing configuration must be a JSON object.")

    prices: dict[str, ModelPricing] = {}
    required_keys = {
        "input_usd_per_million_tokens",
        "cached_input_usd_per_million_tokens",
        "output_usd_per_million_tokens",
    }
    for model_name, rates in config.items():
        if not isinstance(model_name, str) or not model_name or not isinstance(rates, dict):
            raise ValueError("Each model pricing entry must be an object keyed by model.")
        if set(rates) != required_keys:
            raise ValueError(
                f"Pricing for {model_name!r} must define all three input/output rates."
            )
        values = [rates[key] for key in sorted(required_keys)]
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            for value in values
        ):
            raise ValueError("Model token rates must be finite, non-negative numbers.")
        prices[model_name] = ModelPricing(**rates)
    return prices


def estimate_inference_cost(
    model_name: str,
    input_tokens: int | None,
    cached_input_tokens: int | None,
    output_tokens: int | None,
    pricing: Mapping[str, ModelPricing],
) -> float | None:
    """Estimate request cost from actual usage and explicitly configured rates."""
    rates = pricing.get(model_name)
    if rates is None or any(
        value is None for value in (input_tokens, cached_input_tokens, output_tokens)
    ):
        return None
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in (input_tokens, cached_input_tokens, output_tokens)
    ):
        raise ValueError("Token usage must contain non-negative integer counts.")
    if cached_input_tokens > input_tokens:
        raise ValueError("Cached input tokens cannot exceed total input tokens.")

    uncached_tokens = input_tokens - cached_input_tokens
    cost = (
        uncached_tokens * rates.input_usd_per_million_tokens
        + cached_input_tokens * rates.cached_input_usd_per_million_tokens
        + output_tokens * rates.output_usd_per_million_tokens
    ) / 1_000_000
    return cost
