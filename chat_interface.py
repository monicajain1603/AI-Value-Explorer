"""Session-scoped Streamlit chat UI for the V6A conversational analytics agent."""

from __future__ import annotations

from datetime import date, datetime
import os
import uuid
from typing import Any, Mapping

import streamlit as st

from analytics_agent import (
    AnalyticsAgentError,
    run_analytics_agent,
    validate_analytics_question,
)
from llm_service import DEFAULT_MODEL


LOCAL_AI_ENABLEMENT_FLAG = "AI_VALUE_EXPLORER_LOCAL_AI_ENABLED"
CHAT_INPUT_KEY = "ask_ai_chat_input"
MESSAGES_KEY = "ask_ai_messages"
PENDING_KEY = "ask_ai_pending_submission"
PROCESSED_KEY = "ask_ai_last_processed_submission"
IN_PROGRESS_KEY = "ask_ai_request_in_progress"

SUGGESTED_QUESTIONS = (
    "How well is our AI platform being adopted?",
    "Which AI agent has the highest success rate?",
    "Where are users dropping out of the adoption funnel?",
    "Which AI agents are the most cost-efficient?",
    "What is our estimated business value?",
    "Which AI agents should we prioritize for investment?",
)

_FILTER_LABELS = {
    "departments": "Department",
    "therapeutic_areas": "Therapeutic area",
    "agents": "AI agent",
    "execution_statuses": "Execution status",
}
_FILTER_KEYS = (
    "start_date",
    "end_date",
    "departments",
    "therapeutic_areas",
    "agents",
    "execution_statuses",
)


def _local_ai_status() -> str:
    if os.environ.get(LOCAL_AI_ENABLEMENT_FLAG) != "1":
        return "disabled"
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        return "missing_key"
    return "enabled"


def _runtime_api_key() -> str:
    return os.environ.get("OPENAI_API_KEY", "")


def _iso_date(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{name} must be a date or ISO date string.") from exc
        if parsed.isoformat() != value:
            raise ValueError(f"{name} must use YYYY-MM-DD format.")
        return value
    raise ValueError(f"{name} must be a date or ISO date string.")


def normalize_filter_scope(filters: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(filters, Mapping):
        raise ValueError("dashboard_filters must be a mapping.")
    start_date = _iso_date(filters.get("start_date"), "start_date")
    end_date = _iso_date(filters.get("end_date"), "end_date")
    if (start_date is None) != (end_date is None):
        raise ValueError("Both dashboard date filters must be set together.")
    scope: dict[str, Any] = {
        "start_date": start_date,
        "end_date": end_date,
    }
    for key in _FILTER_KEYS[2:]:
        values = filters.get(key) or []
        if not isinstance(values, (list, tuple)) or any(
            not isinstance(value, str) or not value for value in values
        ):
            raise ValueError(f"{key} must contain only non-empty text values.")
        if len(values) != len(set(values)):
            raise ValueError(f"{key} must not contain duplicate values.")
        scope[key] = list(values)
    if (
        start_date is not None
        and date.fromisoformat(start_date) > date.fromisoformat(end_date)
    ):
        raise ValueError("The dashboard start date cannot be after its end date.")
    return scope


def format_filter_scope(scope: Mapping[str, Any]) -> str:
    start_date = scope.get("start_date") or "dataset default"
    end_date = scope.get("end_date") or "dataset default"
    parts = [f"Date range: {start_date} to {end_date}"]
    for key, label in _FILTER_LABELS.items():
        values = scope.get(key, [])
        parts.append(f"{label}: {', '.join(values) if values else 'All'}")
    return " · ".join(parts)


def _queue_question(question: str, scope: Mapping[str, Any]) -> None:
    st.session_state[PENDING_KEY] = {
        "submission_id": uuid.uuid4().hex,
        "question": question.strip(),
        "filter_scope": dict(scope),
    }


def _queue_chat_input(scope: Mapping[str, Any]) -> None:
    question = st.session_state.get(CHAT_INPUT_KEY)
    if isinstance(question, str) and question.strip():
        _queue_question(question, scope)


def _clear_conversation() -> None:
    st.session_state[MESSAGES_KEY] = []
    st.session_state[PENDING_KEY] = None


def _activity_filters(arguments: Any) -> dict[str, Any] | None:
    if not isinstance(arguments, dict):
        return None
    return {key: arguments.get(key) for key in _FILTER_KEYS if key in arguments}


def _render_activity(activity: Mapping[str, Any], scope: Mapping[str, Any]) -> None:
    with st.expander("View Agent Activity", expanded=False):
        trace = activity.get("trace") or []
        if not trace:
            st.caption("No analytical tools were selected for this answer.")
        for item in trace:
            st.markdown(
                f"**Tool:** {item.get('tool') or 'Unknown'}  \n"
                f"**Execution status:** {item.get('status', 'unknown')}"
            )
            filters = _activity_filters(item.get("parameters"))
            if filters is None:
                st.caption(
                    "Applied analytical filters: "
                    f"{format_filter_scope(scope)}"
                )
            else:
                st.caption("Applied analytical filters")
                st.json(filters)
            error = (item.get("aggregate_results") or {}).get("error")
            if error:
                st.caption(f"Tool note: {error}")

        st.caption(f"Model name: {activity.get('model_name', 'Unavailable')}")
        st.caption(
            f"Model requests: {activity.get('model_request_count', 0)} · "
            f"Tools executed: {activity.get('tools_executed', 0)}"
        )
        st.caption(
            f"Input tokens: {activity.get('total_input_tokens', 0)} · "
            f"Output tokens: {activity.get('total_output_tokens', 0)} · "
            f"Total tokens: {activity.get('total_tokens', 0)}"
        )
        st.caption(
            "Total response time: "
            f"{activity.get('response_time_seconds', 0)} seconds · "
            f"Completion status: {activity.get('completion_status', 'unavailable')}"
        )
        if not activity.get("token_usage_complete", True):
            st.caption("Token usage was unavailable for one or more model responses.")


def _render_history(messages: list[dict[str, Any]]) -> None:
    with st.container(height=560, border=True, autoscroll=True):
        if not messages:
            st.caption("Your independent question-and-answer history will appear here.")
        for message in messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                st.caption(
                    "Analysis scope: "
                    f"{format_filter_scope(message['filter_scope'])}"
                )
                if message["role"] == "assistant":
                    _render_activity(
                        message.get("activity") or {},
                        message["filter_scope"],
                    )


def _record_error(
    question: str,
    scope: dict[str, Any],
    exc: AnalyticsAgentError | ValueError,
    *,
    include_question: bool = True,
) -> None:
    messages = st.session_state[MESSAGES_KEY]
    if include_question:
        messages.append(
            {
                "message_id": uuid.uuid4().hex,
                "role": "user",
                "content": question,
                "filter_scope": scope,
            }
        )
    messages.append(
        {
            "message_id": uuid.uuid4().hex,
            "role": "assistant",
            "content": (
                "I could not complete that analysis. "
                f"{exc}"
            ),
            "filter_scope": scope,
            "activity": {
                "completion_status": "error",
                "model_name": os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
                "model_request_count": 0,
                "tools_executed": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_tokens": 0,
                "response_time_seconds": 0,
                "trace": [],
                "token_usage_complete": False,
            },
        }
    )


def _process_pending(default_scope: dict[str, Any], model: str) -> None:
    pending = st.session_state.get(PENDING_KEY)
    if not isinstance(pending, dict):
        return
    submission_id = pending.get("submission_id")
    question = pending.get("question")
    if (
        not isinstance(submission_id, str)
        or submission_id == st.session_state.get(PROCESSED_KEY)
        or not isinstance(question, str)
    ):
        st.session_state[PENDING_KEY] = None
        return

    scope = pending.get("filter_scope", default_scope)
    if not isinstance(scope, dict):
        scope = default_scope
    st.session_state[PROCESSED_KEY] = submission_id
    st.session_state[PENDING_KEY] = None
    if st.session_state.get(IN_PROGRESS_KEY):
        return
    st.session_state[IN_PROGRESS_KEY] = True
    try:
        validate_analytics_question(question)
        if _local_ai_status() != "enabled":
            raise AnalyticsAgentError(
                "Local AI access is disabled or its runtime API key is unavailable."
            )
        api_key = _runtime_api_key()
        validate_analytics_question(question, api_key)
        with st.spinner("Analyzing the synthetic demonstration data..."):
            result = run_analytics_agent(
                question,
                api_key,
                model=model,
                filter_scope=scope,
                dashboard_response_format=True,
            )
        st.session_state[MESSAGES_KEY].append(
            {
                "message_id": uuid.uuid4().hex,
                "role": "user",
                "content": question,
                "filter_scope": scope,
            }
        )
        st.session_state[MESSAGES_KEY].append(
            {
                "message_id": uuid.uuid4().hex,
                "role": "assistant",
                "content": result["answer"],
                "filter_scope": scope,
                "activity": result,
            }
        )
    except (AnalyticsAgentError, ValueError) as exc:
        _record_error(
            question,
            scope,
            exc,
            include_question=not isinstance(exc, ValueError)
            or "personal identifiers or credentials" not in str(exc),
        )
    finally:
        api_key = ""
        st.session_state[IN_PROGRESS_KEY] = False


def render_ask_ai_interface(dashboard_filters: Mapping[str, Any]) -> None:
    """Render the chat tab and run the V6A agent only for a queued submission."""
    st.session_state.setdefault(MESSAGES_KEY, [])
    st.session_state.setdefault(PENDING_KEY, None)
    st.session_state.setdefault(PROCESSED_KEY, None)
    st.session_state.setdefault(IN_PROGRESS_KEY, False)

    scope = normalize_filter_scope(dashboard_filters)
    status = _local_ai_status()
    model = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)

    st.title("AI Value Intelligence Assistant")
    st.write(
        "Ask questions about AI adoption, performance, reliability, cost and business value."
    )
    st.markdown("**:material/science: Synthetic demonstration data**")
    st.caption(
        "Each question is analyzed independently. Earlier messages are shown only "
        "in this browser session and are not sent to the agent."
    )
    st.markdown(f"**Active analytical scope**  \n{format_filter_scope(scope)}")

    if status == "disabled":
        st.info(
            "Conversational AI is disabled in this run. Start the dashboard with "
            "`run_local_dashboard.py` to enable local analysis."
        )
    elif status == "missing_key":
        st.warning(
            "The local AI launcher is enabled, but no runtime API key is available."
        )

    messages = st.session_state[MESSAGES_KEY]
    st.button(
        "Clear conversation",
        key="ask_ai_clear_conversation",
        icon=":material/delete_sweep:",
        disabled=not messages and st.session_state.get(PENDING_KEY) is None,
        on_click=_clear_conversation,
    )

    pending = st.session_state.get(PENDING_KEY)
    if not messages and pending is None:
        st.subheader("Suggested business questions")
        for row in range(3):
            left, right = st.columns(2)
            for column, question_index in (
                (left, row * 2),
                (right, row * 2 + 1),
            ):
                question = SUGGESTED_QUESTIONS[question_index]
                column.button(
                    question,
                    key=f"ask_ai_suggestion_{question_index}",
                    width="stretch",
                    wrap=True,
                    disabled=status != "enabled",
                    on_click=_queue_question,
                    args=(question, scope),
                )

    if pending is not None:
        _process_pending(scope, model)

    _render_history(st.session_state[MESSAGES_KEY])
    st.chat_input(
        "Ask an aggregate business question",
        key=CHAT_INPUT_KEY,
        max_chars=4000,
        disabled=status != "enabled" or st.session_state[IN_PROGRESS_KEY],
        submit_mode="disable",
        on_submit=_queue_chat_input,
        kwargs={"scope": scope},
    )


__all__ = [
    "LOCAL_AI_ENABLEMENT_FLAG",
    "SUGGESTED_QUESTIONS",
    "format_filter_scope",
    "normalize_filter_scope",
    "render_ask_ai_interface",
]
