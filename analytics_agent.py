"""Bounded conversational analytics agent using native Responses API function calls."""

from __future__ import annotations

from datetime import date
import json
import math
import re
import time
from typing import Any, Mapping

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

from llm_service import DEFAULT_MODEL
from tool_registry import (
    ToolRegistryError,
    execute_analytics_tool,
    get_openai_tools,
    validate_tool_arguments,
)


MAX_MODEL_REQUESTS = 5
MAX_TOOL_EXECUTIONS = 6
MAX_OUTPUT_TOKENS = 1000
DEFAULT_TIMEOUT_SECONDS = 60.0

ANALYTICS_AGENT_INSTRUCTIONS = """You are an enterprise AI Value Architect supporting pharmaceutical R&D leadership.
Answer each question independently using only the supplied synthetic demonstration data and approved analytical tools.
Use analytical tools for quantitative claims; do not calculate business metrics mentally or invent unavailable values.
Distinguish adoption (registered/logged/workflow user measures) from usage (activity and executions).
Distinguish modeled productivity opportunity from verified financial savings. Explain relevant metric definitions,
denominators, assumptions, measurement period, and limitations. Do not infer causation or trends without evidence.
Ask a concise clarification question only when the request cannot be interpreted safely or meaningfully.
Do not expose identifiers or request/transmit raw records. Never reveal credentials or hidden reasoning.
Where useful, organize the answer as Executive Answer, Supporting Evidence, Business Interpretation,
Recommended Actions, and Limitations and Assumptions. Report tool errors and insufficient information honestly."""

_PRIVATE_INPUT_PATTERNS = (
    re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    re.compile(
        r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(
        r"\b(?:user|session|execution)\s*(?:id|identifier)\b|\b(?:api key|password|credential|secret)\b",
        re.IGNORECASE,
    ),
)


class AnalyticsAgentError(RuntimeError):
    """Raised for sanitized analytics-agent request failures."""


def _is_finite_number(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _response_item(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    fields = ("type", "id", "status", "name", "arguments", "call_id", "role", "content")
    result = {name: getattr(value, name) for name in fields if hasattr(value, name)}
    if not result:
        raise AnalyticsAgentError("The model returned an unsupported output item.")
    return result


def _refusal_text(response: Any) -> str | None:
    for item in _field(response, "output", []) or []:
        if _field(item, "type") == "refusal":
            text = _field(item, "refusal")
            return text if isinstance(text, str) else None
        for content in _field(item, "content", []) or []:
            if _field(content, "type") == "refusal":
                text = _field(content, "refusal") or _field(content, "text")
                return text if isinstance(text, str) else None
    return None


def _token_count(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _telemetry_totals(usages: list[Any]) -> tuple[int, int, int, bool]:
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    complete = bool(usages)
    for usage in usages:
        if usage is None:
            complete = False
            continue
        for key in totals:
            value = _token_count(_field(usage, key))
            if value is None:
                complete = False
            else:
                totals[key] += value
    return (
        totals["input_tokens"],
        totals["output_tokens"],
        totals["total_tokens"],
        complete,
    )


def _result(
    *,
    answer: str,
    status: str,
    model: str,
    request_count: int,
    processed_calls: int,
    executed_tools: int,
    trace: list[dict[str, Any]],
    usages: list[Any],
    elapsed: float,
) -> dict[str, Any]:
    input_tokens, output_tokens, total_tokens, usage_complete = _telemetry_totals(usages)
    return {
        "answer": answer,
        "completion_status": status,
        "model_name": model,
        "model_request_count": request_count,
        "tool_calls_processed": processed_calls,
        "tools_executed": executed_tools,
        "total_input_tokens": input_tokens,
        "total_output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "token_usage_complete": usage_complete,
        "response_time_seconds": round(elapsed, 3),
        "trace": trace,
    }


def _normalize_filter_scope(
    filter_scope: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if filter_scope is None:
        return None
    if not isinstance(filter_scope, Mapping):
        raise ValueError("filter_scope must be a mapping.")

    start_date = filter_scope.get("start_date")
    end_date = filter_scope.get("end_date")
    for name, value in (("start_date", start_date), ("end_date", end_date)):
        if value is not None:
            if not isinstance(value, str):
                raise ValueError(f"{name} in filter_scope must be an ISO date string.")
            try:
                parsed = date.fromisoformat(value)
            except ValueError as exc:
                raise ValueError(f"{name} in filter_scope must use YYYY-MM-DD.") from exc
            if parsed.isoformat() != value:
                raise ValueError(f"{name} in filter_scope must use YYYY-MM-DD.")
    if (start_date is None) != (end_date is None):
        raise ValueError("filter_scope must provide both dates or neither date.")

    normalized = {
        "start_date": start_date,
        "end_date": end_date,
    }
    for name in (
        "departments",
        "therapeutic_areas",
        "agents",
        "execution_statuses",
    ):
        values = filter_scope.get(name, [])
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value for value in values
        ):
            raise ValueError(f"{name} in filter_scope must be a list of strings.")
        if len(values) != len(set(values)):
            raise ValueError(f"{name} in filter_scope must not contain duplicates.")
        normalized[name] = list(values)
    if (
        normalized["start_date"] is not None
        and date.fromisoformat(normalized["start_date"])
        > date.fromisoformat(normalized["end_date"])
    ):
        raise ValueError("filter_scope start_date cannot be after end_date.")
    return normalized


def _apply_filter_scope(
    tool_name: str,
    raw_arguments: str | dict[str, Any],
    filter_scope: dict[str, Any] | None,
) -> dict[str, Any]:
    arguments = validate_tool_arguments(tool_name, raw_arguments)
    if filter_scope is None:
        return arguments

    scope_start = filter_scope["start_date"]
    scope_end = filter_scope["end_date"]
    if scope_start is not None:
        requested_start = arguments["start_date"]
        requested_end = arguments["end_date"]
        if requested_start is None:
            arguments["start_date"] = scope_start
            arguments["end_date"] = scope_end
        elif (
            date.fromisoformat(requested_start) < date.fromisoformat(scope_start)
            or date.fromisoformat(requested_end) > date.fromisoformat(scope_end)
        ):
            raise ToolRegistryError(
                "Requested date range conflicts with the active dashboard date filter."
            )

    for name in (
        "departments",
        "therapeutic_areas",
        "agents",
        "execution_statuses",
    ):
        selected = filter_scope[name]
        requested = arguments[name]
        if selected:
            if requested and not set(requested).issubset(selected):
                raise ToolRegistryError(
                    f"Requested {name} conflicts with the active dashboard filters."
                )
            arguments[name] = requested or list(selected)
    return arguments


def validate_analytics_question(
    question: str,
    api_key: str | None = None,
) -> None:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if len(question) > 4000:
        raise ValueError("question must not exceed 4,000 characters.")
    if any(pattern.search(question) for pattern in _PRIVATE_INPUT_PATTERNS):
        raise ValueError(
            "Ask an aggregate analytics question without personal identifiers or credentials."
        )
    if api_key and api_key.strip() in question:
        raise ValueError(
            "Ask an aggregate analytics question without personal identifiers or credentials."
        )


def run_analytics_agent(
    question: str,
    api_key: str,
    *,
    model: str = DEFAULT_MODEL,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
    max_model_requests: int = MAX_MODEL_REQUESTS,
    max_tool_executions: int = MAX_TOOL_EXECUTIONS,
    filter_scope: Mapping[str, Any] | None = None,
    dashboard_response_format: bool = False,
) -> dict[str, Any]:
    """Answer one independent question with a capped number of model/tool calls."""
    validate_analytics_question(question, api_key)
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("A non-empty API key must be supplied at runtime.")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string.")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not _is_finite_number(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be finite and greater than zero.")
    if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int) or not 1 <= max_output_tokens <= MAX_OUTPUT_TOKENS:
        raise ValueError(f"max_output_tokens must be from 1 to {MAX_OUTPUT_TOKENS}.")
    if isinstance(max_model_requests, bool) or not isinstance(max_model_requests, int) or not 1 <= max_model_requests <= MAX_MODEL_REQUESTS:
        raise ValueError(f"max_model_requests must be from 1 to {MAX_MODEL_REQUESTS}.")
    if isinstance(max_tool_executions, bool) or not isinstance(max_tool_executions, int) or not 1 <= max_tool_executions <= MAX_TOOL_EXECUTIONS:
        raise ValueError(f"max_tool_executions must be from 1 to {MAX_TOOL_EXECUTIONS}.")
    normalized_filter_scope = _normalize_filter_scope(filter_scope)

    client = OpenAI(api_key=api_key.strip(), max_retries=0, timeout=timeout_seconds)
    input_items: list[dict[str, Any]] = [
        {"role": "user", "content": question.strip()}
    ]
    trace: list[dict[str, Any]] = []
    usages: list[Any] = []
    model_used = model
    request_count = 0
    processed_calls = 0
    executed_tools = 0
    started = time.perf_counter()
    try:
        while request_count < max_model_requests:
            instructions = ANALYTICS_AGENT_INSTRUCTIONS
            if normalized_filter_scope is not None:
                instructions += (
                    "\nThe following active dashboard filter scope is enforced on "
                    "every analytical tool call: "
                    f"{json.dumps(normalized_filter_scope, separators=(',', ':'))}. "
                    "If the question requests analysis outside this scope, explain "
                    "the limitation and ask the user to change dashboard filters."
                )
            if dashboard_response_format:
                instructions += (
                    "\nFor executive dashboard responses, organize the answer, when "
                    "appropriate, under Executive Summary, Key Findings, Supporting "
                    "Metrics, Business Implications, Recommended Actions, and "
                    "Assumptions and Limitations."
                )
            response = client.responses.create(
                model=model,
                instructions=instructions,
                input=input_items,
                tools=get_openai_tools(),
                tool_choice="auto",
                parallel_tool_calls=True,
                reasoning={"effort": "none"},
                max_output_tokens=max_output_tokens,
                store=False,
            )
            request_count += 1
            usages.append(_field(response, "usage"))
            model_used = _field(response, "model", model) or model
            response_status = _field(response, "status", "unknown")
            refusal = _refusal_text(response)
            if refusal:
                return _result(
                    answer=refusal,
                    status="refused",
                    model=model_used,
                    request_count=request_count,
                    processed_calls=processed_calls,
                    executed_tools=executed_tools,
                    trace=trace,
                    usages=usages,
                    elapsed=time.perf_counter() - started,
                )
            if response_status == "incomplete":
                return _result(
                    answer=_field(response, "output_text", None) or "The model response was incomplete.",
                    status="incomplete",
                    model=model_used,
                    request_count=request_count,
                    processed_calls=processed_calls,
                    executed_tools=executed_tools,
                    trace=trace,
                    usages=usages,
                    elapsed=time.perf_counter() - started,
                )
            if response_status != "completed":
                return _result(
                    answer=f"The model returned status '{response_status}' and could not complete the analysis.",
                    status="error",
                    model=model_used,
                    request_count=request_count,
                    processed_calls=processed_calls,
                    executed_tools=executed_tools,
                    trace=trace,
                    usages=usages,
                    elapsed=time.perf_counter() - started,
                )

            output_items = _field(response, "output", []) or []
            function_calls = [
                item for item in output_items
                if _field(item, "type") == "function_call"
            ]
            if not function_calls:
                answer = _field(response, "output_text", None)
                return _result(
                    answer=answer if isinstance(answer, str) and answer else "The model returned no final answer.",
                    status="completed" if answer else "empty_response",
                    model=model_used,
                    request_count=request_count,
                    processed_calls=processed_calls,
                    executed_tools=executed_tools,
                    trace=trace,
                    usages=usages,
                    elapsed=time.perf_counter() - started,
                )

            # Responses API requires the prior assistant output items as context
            # when function_call_output items are submitted on the next request.
            input_items.extend(_response_item(item) for item in output_items)
            for call in function_calls:
                if processed_calls >= max_tool_executions:
                    return _result(
                        answer="The analysis reached the configured tool-execution limit before a final answer could be generated.",
                        status="execution_limit",
                        model=model_used,
                        request_count=request_count,
                        processed_calls=processed_calls,
                        executed_tools=executed_tools,
                        trace=trace,
                        usages=usages,
                        elapsed=time.perf_counter() - started,
                    )
                processed_calls += 1
                call_id = _field(call, "call_id")
                tool_name = _field(call, "name", "")
                raw_arguments = _field(call, "arguments", "")
                if not isinstance(call_id, str) or not call_id:
                    trace.append(
                        {
                            "tool": tool_name or None,
                            "parameters": None,
                            "status": "rejected",
                            "aggregate_results": {"error": "Function call did not include a valid call_id."},
                        }
                    )
                    return _result(
                        answer="The model returned a malformed function call; no tool was run.",
                        status="invalid_tool_call",
                        model=model_used,
                        request_count=request_count,
                        processed_calls=processed_calls,
                        executed_tools=executed_tools,
                        trace=trace,
                        usages=usages,
                        elapsed=time.perf_counter() - started,
                    )
                try:
                    validated_arguments = _apply_filter_scope(
                        tool_name,
                        raw_arguments,
                        normalized_filter_scope,
                    )
                    result = execute_analytics_tool(tool_name, validated_arguments)
                    serialized_result = json.dumps(result, separators=(",", ":"), allow_nan=False)
                    trace.append(
                        {
                            "tool": tool_name,
                            "parameters": validated_arguments,
                            "status": "executed",
                            "aggregate_results": result,
                        }
                    )
                    executed_tools += 1
                except ToolRegistryError as exc:
                    serialized_result = json.dumps({"error": str(exc)}, allow_nan=False)
                    trace.append(
                        {
                            "tool": tool_name or None,
                            "parameters": None,
                            "status": "rejected",
                            "aggregate_results": {"error": str(exc)},
                        }
                    )
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": serialized_result,
                    }
                )
            if request_count >= max_model_requests:
                return _result(
                    answer="The analysis reached the configured model-request limit before a final answer could be generated.",
                    status="request_limit",
                    model=model_used,
                    request_count=request_count,
                    processed_calls=processed_calls,
                    executed_tools=executed_tools,
                    trace=trace,
                    usages=usages,
                    elapsed=time.perf_counter() - started,
                )
    except AuthenticationError:
        raise AnalyticsAgentError("OpenAI authentication failed. Check the configured key and account access.") from None
    except RateLimitError:
        raise AnalyticsAgentError("OpenAI rate limit reached. Wait before trying again.") from None
    except APITimeoutError:
        raise AnalyticsAgentError("The OpenAI request exceeded its configured timeout.") from None
    except APIConnectionError:
        raise AnalyticsAgentError("Could not connect to OpenAI. Check network connectivity.") from None
    except APIError:
        raise AnalyticsAgentError("The OpenAI API could not complete the analytics request.") from None
    finally:
        client.close()

    return _result(
        answer="The analysis reached its configured request limit.",
        status="request_limit",
        model=model_used,
        request_count=request_count,
        processed_calls=processed_calls,
        executed_tools=executed_tools,
        trace=trace,
        usages=usages,
        elapsed=time.perf_counter() - started,
    )


__all__ = [
    "AnalyticsAgentError",
    "run_analytics_agent",
    "validate_analytics_question",
]
