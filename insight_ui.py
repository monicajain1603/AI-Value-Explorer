"""Streamlit presentation and opt-in request handling for executive insights."""

from __future__ import annotations

import json
import os
from typing import Any, Mapping

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from context_builder import build_executive_context
from insight_schemas import ExecutiveInsightReport
from insight_validation import validate_executive_report
from llm_pricing import estimate_inference_cost, load_model_pricing
from llm_service import (
    DEFAULT_MODEL,
    LLMServiceError,
    MAX_OUTPUT_TOKENS,
    generate_executive_insights,
)


def make_filter_signature(filters: Mapping[str, Any]) -> str:
    return json.dumps(filters, sort_keys=True, default=str, separators=(",", ":"))


def report_is_outdated(
    report: Any, report_filter_signature: str | None, current_signature: str
) -> bool:
    return report is not None and report_filter_signature != current_signature


def should_generate_for_signature(
    report: Any,
    report_filter_signature: str | None,
    current_signature: str,
    request_in_progress: bool = False,
) -> bool:
    if request_in_progress:
        return False
    return report is None or report_filter_signature != current_signature


def _configured_api_key() -> str | None:
    environment_key = os.getenv("OPENAI_API_KEY")
    if environment_key and environment_key.strip():
        return environment_key.strip()
    try:
        secret_key = st.secrets.get("OPENAI_API_KEY")
    except StreamlitSecretNotFoundError:
        return None
    return secret_key.strip() if isinstance(secret_key, str) and secret_key.strip() else None


def _render_metric_references(references: list[dict[str, Any]]) -> None:
    if references:
        rendered = "; ".join(
            f"{reference['metric_id']} = {reference['value']}"
            for reference in references
        )
        st.caption(f"Context metrics: {rendered}")


def _render_observations(
    title: str, observations: list[dict[str, Any]]
) -> None:
    st.subheader(title)
    if not observations:
        st.text("No observations were returned for this section.")
        return
    for observation in observations:
        st.text(
            f"[{observation['classification'].replace('_', ' ').title()}] "
            f"{observation['statement']}"
        )
        _render_metric_references(observation["metric_references"])


def _render_report(report: ExecutiveInsightReport) -> None:
    st.subheader("Executive summary")
    st.text(report.executive_summary.statement)
    _render_metric_references(report.executive_summary.metric_references)

    _render_observations(
        "Adoption and engagement observations",
        [
            item.model_dump(mode="json")
            for item in report.adoption_engagement_observations
        ],
    )
    _render_observations(
        "Operational performance observations",
        [
            item.model_dump(mode="json")
            for item in report.operational_performance_observations
        ],
    )
    _render_observations(
        "Business value observations",
        [item.model_dump(mode="json") for item in report.business_value_observations],
    )

    st.subheader("Business risks")
    if not report.business_risks:
        st.text("No risks or opportunities were returned.")
    for item in report.business_risks:
        st.text(
            f"[{item.kind.title()} / {item.classification.replace('_', ' ').title()}] "
            f"{item.statement}"
        )
        _render_metric_references(
            [reference.model_dump(mode="json") for reference in item.metric_references]
        )

    st.subheader("Prioritized recommendations")
    for recommendation in sorted(
        report.prioritized_recommendations, key=lambda item: item.priority
    ):
        st.text(
            f"{recommendation.priority}. {recommendation.action}\n"
            f"Rationale: {recommendation.rationale}"
        )
        _render_metric_references(
            [
                reference.model_dump(mode="json")
                for reference in recommendation.metric_references
            ]
        )

    st.subheader("Data limitations")
    if not report.data_limitations:
        st.text("No data limitations were returned.")
    for limitation in report.data_limitations:
        st.text(limitation.statement)
        _render_metric_references(
            [
                reference.model_dump(mode="json")
                for reference in limitation.metric_references
            ]
        )


def _render_validation(validation: dict[str, Any]) -> None:
    if not validation["schema_valid"]:
        st.error("The response did not pass structured schema validation.")
        return

    if validation["unsupported_references"]:
        st.warning(
            "Unsupported metric references: "
            + ", ".join(validation["unsupported_references"])
        )
    if validation["numerical_inconsistencies"]:
        st.warning(
            "Metric value checks found inconsistencies: "
            + " ".join(validation["numerical_inconsistencies"])
        )
    if validation["recommendation_issues"]:
        st.warning("Recommendation checks: " + " ".join(validation["recommendation_issues"]))
    if validation["unavailable_references"]:
        st.info(
            "The report references unavailable metrics: "
            + ", ".join(validation["unavailable_references"])
        )
    st.caption(
        "These checks validate structure and cited metric values, not the factual "
        "accuracy of every narrative statement."
    )


def _render_telemetry(result: dict[str, Any]) -> None:
    estimated_cost = None
    pricing_error = None
    try:
        pricing = load_model_pricing()
        estimated_cost = estimate_inference_cost(
            model_name=result["model_name"],
            input_tokens=result["input_tokens"],
            cached_input_tokens=result["cached_input_tokens"],
            output_tokens=result["output_tokens"],
            pricing=pricing,
        )
    except ValueError:
        pricing_error = "Configured token pricing is invalid; cost estimate unavailable."

    with st.expander("Technical telemetry"):
        first_row = st.columns(3)
        first_row[0].metric("Model", result["model_name"])
        first_row[1].metric("Completion status", result["completion_status"])
        first_row[2].metric(
            "Response latency",
            f"{result['response_time_seconds']:.3f} s",
        )

        second_row = st.columns(4)
        second_row[0].metric(
            "Input tokens",
            result["input_tokens"] if result["input_tokens"] is not None else "N/A",
        )
        second_row[1].metric(
            "Cached input tokens",
            (
                result["cached_input_tokens"]
                if result["cached_input_tokens"] is not None
                else "N/A"
            ),
        )
        second_row[2].metric(
            "Output tokens",
            result["output_tokens"] if result["output_tokens"] is not None else "N/A",
        )
        second_row[3].metric(
            "Total tokens",
            result["total_tokens"] if result["total_tokens"] is not None else "N/A",
        )
        st.metric(
            "Estimated inference cost",
            f"${estimated_cost:.8f}" if estimated_cost is not None else "Not configured",
        )
        st.caption(
            "Inference cost is an estimate based on actual API token usage and "
            "configured model rates; it is separate from modeled business value."
        )
        if pricing_error:
            st.warning(pricing_error)
        elif estimated_cost is None:
            st.info(
                "Configure per-model token rates with "
                "AI_VALUE_EXPLORER_MODEL_PRICING_JSON to estimate inference cost."
            )
        if result.get("response_id"):
            st.text(f"Response ID: {result['response_id']}")


def render_ai_executive_insights(
    filters: dict[str, Any],
    scenario_assumptions: dict[str, float],
) -> None:
    """Render the AI insights tab; the only request path is its explicit button."""
    state_defaults = {
        "ai_insights_report": None,
        "ai_insights_validation": None,
        "ai_insights_context_signature": None,
        "ai_insights_telemetry": None,
        "ai_insights_request_in_progress": False,
    }
    for key, default in state_defaults.items():
        st.session_state.setdefault(key, default)

    current_signature = make_filter_signature(
        {"filters": filters, "scenario_assumptions": scenario_assumptions}
    )
    stored_report = st.session_state["ai_insights_report"]
    stored_signature = st.session_state["ai_insights_context_signature"]
    outdated = report_is_outdated(
        stored_report, stored_signature, current_signature
    )

    st.caption(
        "Only aggregated dashboard metrics are sent. No user-level records or raw "
        "execution data are included."
    )
    enabled = st.checkbox(
        "Enable live cloud analysis for this session",
        value=False,
        key="ai_live_enabled",
        help="Live model access is off by default and requires this opt-in plus a configured API key.",
    )
    if not enabled:
        st.info("Live cloud analysis is disabled. Enable it to make an explicit request.")

    output_limit = st.select_slider(
        "Maximum output tokens",
        options=[400, 600, 800, MAX_OUTPUT_TOKENS],
        value=MAX_OUTPUT_TOKENS,
        key="ai_output_token_limit",
        help="Each generation makes at most one API request.",
    )
    model_name = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
    st.caption(f"Configured model: {model_name}")

    if outdated:
        st.warning(
            "Filters or business-value assumptions have changed. The displayed "
            "report is retained but marked outdated."
        )

    if stored_report is not None and st.button(
        "Clear generated report",
        key="clear_ai_insights_report",
    ):
        st.session_state["ai_insights_report"] = None
        st.session_state["ai_insights_validation"] = None
        st.session_state["ai_insights_context_signature"] = None
        st.session_state["ai_insights_telemetry"] = None
        stored_report = None
        stored_signature = None
        outdated = False

    generate_clicked = st.button(
        "Generate Executive Insights",
        key="generate_ai_insights",
        type="primary",
        disabled=not enabled,
    )
    if generate_clicked:
        if not should_generate_for_signature(
            stored_report,
            stored_signature,
            current_signature,
            st.session_state["ai_insights_request_in_progress"],
        ):
            st.info(
                "A report already exists for these filters. Clear it explicitly "
                "before generating another report."
            )
        else:
            api_key = _configured_api_key()
            if not api_key:
                st.error(
                    "No OpenAI API key is configured. Set OPENAI_API_KEY in the "
                    "environment or Streamlit secrets; no request was made."
                )
            else:
                st.session_state["ai_insights_request_in_progress"] = True
                try:
                    with st.spinner("Generating structured executive insights..."):
                        context = build_executive_context(
                            start_date=filters["start_date"],
                            end_date=filters["end_date"],
                            departments=filters["departments"],
                            therapeutic_areas=filters["therapeutic_areas"],
                            agents=filters["agents"],
                            execution_statuses=filters["execution_statuses"],
                            scenario_assumptions=scenario_assumptions,
                        )
                        result = generate_executive_insights(
                            context,
                            api_key,
                            model=model_name,
                            max_output_tokens=output_limit,
                        )
                        validation = None
                        if result["structured_report"] is not None:
                            validation = validate_executive_report(
                                result["structured_report"], context
                            ).to_dict()
                        st.session_state["ai_insights_report"] = result
                        st.session_state["ai_insights_validation"] = validation
                        st.session_state["ai_insights_telemetry"] = result
                        st.session_state[
                            "ai_insights_context_signature"
                        ] = current_signature
                except (LLMServiceError, ValueError) as exc:
                    st.error(f"Executive insights could not be generated: {exc}")
                finally:
                    api_key = None
                    st.session_state["ai_insights_request_in_progress"] = False

    result = st.session_state["ai_insights_report"]
    if result is None:
        return

    if result["completion_status"] == "completed" and result["structured_report"]:
        report = ExecutiveInsightReport.model_validate(result["structured_report"])
        _render_report(report)
        validation = st.session_state["ai_insights_validation"]
        if validation:
            _render_validation(validation)
    else:
        status = result["completion_status"]
        if status in {"incomplete", "refused", "invalid"}:
            st.warning(f"Model response status: {status}.")
        else:
            st.error(f"Model response status: {status}.")
        st.text(result["executive_report"])

    st.download_button(
        "Download generated report",
        data=json.dumps(
            {
                "report": result["structured_report"],
                "completion_status": result["completion_status"],
                "validation": st.session_state["ai_insights_validation"],
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        file_name="ai_executive_insights.json",
        mime="application/json",
        key="download_ai_insights_report",
    )
    _render_telemetry(result)
