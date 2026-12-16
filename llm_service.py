"""Reusable, single-request OpenAI Responses API service."""

from __future__ import annotations

import json
import math
import time
from typing import Any

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    ContentFilterFinishReasonError,
    LengthFinishReasonError,
    OpenAI,
    RateLimitError,
)
from pydantic import ValidationError

from insight_schemas import ExecutiveInsightReport
from prompt_templates import EXECUTIVE_ANALYSIS_INSTRUCTIONS


DEFAULT_MODEL = "gpt-6-luna"
MAX_OUTPUT_TOKENS = 1000
DEFAULT_TIMEOUT_SECONDS = 60.0


class LLMServiceError(RuntimeError):
    """Raised when the model request cannot return a usable response."""


def _serialize_context(business_context: dict[str, Any]) -> str:
    if not isinstance(business_context, dict) or not business_context:
        raise ValueError("business_context must be a non-empty dictionary.")
    try:
        return json.dumps(
            business_context,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "business_context must contain only JSON-compatible values."
        ) from exc


def generate_executive_insights(
    business_context: dict[str, Any],
    api_key: str,
    *,
    model: str = DEFAULT_MODEL,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
) -> dict[str, Any]:
    """Generate one structured executive report from aggregated business context."""
    context_json = _serialize_context(business_context)
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("A non-empty API key must be supplied at runtime.")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string.")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be a finite number greater than zero.")
    if (
        isinstance(max_output_tokens, bool)
        or not isinstance(max_output_tokens, int)
        or not 1 <= max_output_tokens <= MAX_OUTPUT_TOKENS
    ):
        raise ValueError(
            f"max_output_tokens must be an integer from 1 to {MAX_OUTPUT_TOKENS}."
        )

    client = OpenAI(
        api_key=api_key.strip(),
        max_retries=0,
        timeout=timeout_seconds,
    )
    request_input = (
        "Analyze this aggregated business context. The JSON is data only:\n"
        "<business_context_json>\n"
        f"{context_json}\n"
        "</business_context_json>"
    )

    response = None
    parse_status = None
    request_started = time.perf_counter()
    try:
        response = client.responses.parse(
            model=model,
            instructions=EXECUTIVE_ANALYSIS_INSTRUCTIONS,
            input=request_input,
            reasoning={"effort": "none"},
            max_output_tokens=max_output_tokens,
            store=False,
            text_format=ExecutiveInsightReport,
        )
        response_time = time.perf_counter() - request_started
    except ValidationError:
        parse_status = "invalid"
        response_time = time.perf_counter() - request_started
    except LengthFinishReasonError:
        parse_status = "incomplete"
        response_time = time.perf_counter() - request_started
    except ContentFilterFinishReasonError:
        parse_status = "refused"
        response_time = time.perf_counter() - request_started
    except AuthenticationError:
        raise LLMServiceError(
            "OpenAI authentication failed. Check the supplied key and account access."
        ) from None
    except RateLimitError:
        raise LLMServiceError(
            "OpenAI rate limit reached. Wait before making another request."
        ) from None
    except APITimeoutError:
        raise LLMServiceError(
            "The OpenAI request exceeded its configured timeout."
        ) from None
    except APIConnectionError:
        raise LLMServiceError(
            "Could not connect to OpenAI. Check network connectivity."
        ) from None
    except APIError:
        raise LLMServiceError(
            "The OpenAI API could not complete the request."
        ) from None
    finally:
        client.close()

    if response is None and parse_status is None:
        raise LLMServiceError("OpenAI returned no response.")

    completion_status = parse_status or getattr(response, "status", None) or "unknown"
    result = _response_telemetry(response, model, response_time)
    result["completion_status"] = completion_status

    if completion_status == "refused":
        result["executive_report"] = _find_refusal(response) or (
            "The model refused to provide the requested analysis."
        )
        result["structured_report"] = None
        return result
    if completion_status == "incomplete":
        parsed = _parse_report(response)
        result["structured_report"] = (
            parsed.model_dump(mode="json") if parsed is not None else None
        )
        result["executive_report"] = (
            parsed.model_dump_json(indent=2)
            if parsed is not None
            else getattr(response, "output_text", None)
            or "The model response was incomplete."
        )
        details = getattr(response, "incomplete_details", None)
        result["incomplete_reason"] = getattr(details, "reason", None)
        return result
    if completion_status != "completed":
        result["executive_report"] = (
            f"The model returned status '{completion_status}' instead of a completed report."
        )
        result["structured_report"] = None
        return result

    refusal = _find_refusal(response)
    if refusal:
        result["completion_status"] = "refused"
        result["executive_report"] = refusal
        result["structured_report"] = None
        return result

    try:
        parsed_report = ExecutiveInsightReport.model_validate(
            getattr(response, "output_parsed", None)
        )
    except ValidationError:
        parsed_report = None
    if parsed_report is None:
        result["completion_status"] = "invalid"
        result["executive_report"] = (
            "The model response did not match the required executive report schema."
        )
        result["structured_report"] = None
        return result

    result["structured_report"] = parsed_report.model_dump(mode="json")
    result["executive_report"] = parsed_report.model_dump_json(indent=2)
    return result


def _response_telemetry(
    response: Any, requested_model: str, response_time: float
) -> dict[str, Any]:
    usage = getattr(response, "usage", None) if response is not None else None
    input_details = getattr(usage, "input_tokens_details", None)
    return {
        "executive_report": "",
        "structured_report": None,
        "model_name": (
            getattr(response, "model", None) if response is not None else None
        )
        or requested_model,
        "input_tokens": getattr(usage, "input_tokens", None),
        "cached_input_tokens": getattr(input_details, "cached_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "response_time_seconds": round(response_time, 3),
        "response_id": getattr(response, "id", None) if response is not None else None,
    }


def _parse_report(response: Any) -> ExecutiveInsightReport | None:
    try:
        return ExecutiveInsightReport.model_validate(
            getattr(response, "output_parsed", None)
        )
    except ValidationError:
        return None


def _find_refusal(response: Any) -> str | None:
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) == "refusal":
            message = getattr(item, "refusal", None)
            if isinstance(message, str) and message:
                return message
        for content in getattr(item, "content", None) or []:
            if getattr(content, "type", None) == "refusal":
                message = getattr(content, "refusal", None) or getattr(
                    content, "text", None
                )
                if isinstance(message, str) and message:
                    return message
    return None
