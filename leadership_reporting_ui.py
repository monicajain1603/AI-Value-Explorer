"""Streamlit presentation for the opt-in leadership reporting workflow."""

from __future__ import annotations

from datetime import date
import json
import os
from pathlib import Path
import uuid
from typing import Any, Mapping

import pandas as pd
import streamlit as st

from chat_interface import _local_ai_status, _runtime_api_key
from leadership_reporting_agent import (
    LeadershipReportError,
    run_leadership_reporting,
)
from llm_service import DEFAULT_MODEL
from reporting_exports import render_report_docx, render_report_markdown
from reporting_metrics import (
    available_reporting_periods,
    build_reporting_metrics,
    get_data_coverage,
    resolve_reporting_period,
)
from risk_detection import detect_risks_and_opportunities


_PENDING_KEY = "leadership_report_pending_request"
_PROCESSED_KEY = "leadership_report_processed_request"
_PREVIEW_KEY = "leadership_report_metrics_preview"
_REPORT_KEY = "leadership_report_generated_result"


def _queue_report_request(signature: str, parameters: dict[str, Any]) -> None:
    st.session_state[_PENDING_KEY] = {
        "request_id": uuid.uuid4().hex,
        "signature": signature,
        "parameters": parameters,
    }


def _selection_signature(parameters: Mapping[str, Any]) -> str:
    return json.dumps(parameters, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _format_metric(value: Any, unit: str) -> str:
    if value is None:
        return "Unavailable"
    if unit == "percent":
        return f"{value:,.1f}%"
    if unit == "USD":
        return f"${value:,.2f}"
    if unit == "USD/success":
        return f"${value:,.4f}"
    if unit == "hours":
        return f"{value:,.1f} hours"
    return f"{value:,}"


def _delta_text(change: Mapping[str, Any] | None) -> str | None:
    if not change or change.get("absolute_change") is None:
        return None
    amount = change["absolute_change"]
    if change.get("change_type") == "percentage_points":
        return f"{amount:+.1f} percentage points"
    percent = change.get("percentage_change")
    if percent is None:
        return f"{amount:+,.2f} (comparison value is zero)"
    return f"{amount:+,.2f} ({percent:+.1f}%)"


def _period_parameters(
    frequency: str,
    filters: Mapping[str, Any],
    assumptions: Mapping[str, float],
    data_dir: str | Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    coverage = get_data_coverage(data_dir)
    if frequency == "Weekly":
        options = available_reporting_periods("Weekly", data_dir=data_dir)
        default = resolve_reporting_period("Weekly", data_dir=data_dir)["current_period"]
        labels = [item["label"] for item in options]
        selected_label = st.selectbox(
            "Reporting week",
            options=labels,
            index=(
                next(
                    (
                        index
                        for index, option in enumerate(options)
                        if option["start_date"] == default["start_date"]
                        and option["end_date"] == default["end_date"]
                    ),
                    len(labels) - 1,
                )
                if labels
                else None
            ),
            key="leadership_reporting_week",
            disabled=not labels,
        )
        selected = next(
            (item for item in options if item["label"] == selected_label), None
        )
        if selected is None:
            return {}, {
                "current_period": default,
                "comparison_period": resolve_reporting_period(
                    "Weekly", data_dir=data_dir
                )["comparison_period"],
                "source_coverage": coverage,
            }
        period = resolve_reporting_period(
            "Weekly",
            start_date=selected["start_date"],
            end_date=selected["end_date"],
            data_dir=data_dir,
        )
    elif frequency == "Monthly":
        options = available_reporting_periods("Monthly", data_dir=data_dir)
        default = resolve_reporting_period("Monthly", data_dir=data_dir)["current_period"]
        labels = [item["label"] for item in options]
        selected_label = st.selectbox(
            "Reporting month",
            options=labels,
            index=(
                next(
                    (
                        index
                        for index, option in enumerate(options)
                        if option["start_date"] == default["start_date"]
                        and option["end_date"] == default["end_date"]
                    ),
                    len(labels) - 1,
                )
                if labels
                else None
            ),
            key="leadership_reporting_month",
            disabled=not labels,
        )
        selected = next(
            (item for item in options if item["label"] == selected_label), None
        )
        if selected is None:
            return {}, {
                "current_period": default,
                "comparison_period": resolve_reporting_period(
                    "Monthly", data_dir=data_dir
                )["comparison_period"],
                "source_coverage": coverage,
            }
        period = resolve_reporting_period(
            "Monthly",
            start_date=selected["start_date"],
            end_date=selected["end_date"],
            data_dir=data_dir,
        )
    else:
        default = resolve_reporting_period("Weekly", data_dir=data_dir)
        selected_range = st.date_input(
            "Custom reporting date range",
            value=(
                date.fromisoformat(default["current_period"]["start_date"]),
                date.fromisoformat(default["current_period"]["end_date"]),
            ),
            key="leadership_reporting_custom_range",
        )
        if not isinstance(selected_range, (tuple, list)) or len(selected_range) != 2:
            return {}, {
                "current_period": {
                    "start_date": None,
                    "end_date": None,
                    "complete": False,
                },
                "comparison_period": default["comparison_period"],
                "source_coverage": coverage,
            }
        period = resolve_reporting_period(
            "Custom date range",
            start_date=selected_range[0],
            end_date=selected_range[1],
            data_dir=data_dir,
        )

    parameters = {
        "frequency": frequency,
        "start_date": period["current_period"]["start_date"],
        "end_date": period["current_period"]["end_date"],
        "filters": {
            key: list(filters.get(key) or [])
            for key in (
                "departments",
                "therapeutic_areas",
                "agents",
                "execution_statuses",
            )
        },
        "scenario_assumptions": dict(assumptions),
        "data_dir": str(data_dir) if data_dir else None,
    }
    return parameters, period


def _render_scorecard(context: Mapping[str, Any]) -> None:
    current = context["period_metrics"]["current"]
    specifications = (
        ("Registered users", "adoption_metrics", "registered_users_as_of_period_end", "users"),
        ("Active workflow users", "adoption_metrics", "distinct_active_workflow_users_in_period", "users"),
        ("Workflow adoption", "adoption_metrics", "workflow_adoption_percent", "percent"),
        ("Workflow executions", "performance_metrics", "workflow_executions", "executions"),
        ("Workflow success rate", "performance_metrics", "workflow_success_rate_percent", "percent"),
        ("Total AI execution cost", "performance_metrics", "total_ai_execution_cost_usd", "USD"),
        ("Cost per successful execution", "performance_metrics", "cost_per_successful_execution_usd", "USD/success"),
        ("Estimated net hours saved", "business_value_metrics", "estimated_net_human_hours_saved", "hours"),
        ("Estimated productivity opportunity", "business_value_metrics", "estimated_productivity_opportunity_usd", "USD"),
    )
    with st.grid(3, min_column_width=210, gap="small"):
        for label, section, metric, unit in specifications:
            value = current[section].get(metric)
            change = context["changes"].get(metric)
            st.metric(
                label,
                _format_metric(value, unit),
                _delta_text(change),
                delta_description="versus comparison period",
                border=True,
                height="stretch",
            )


def _render_findings(context: Mapping[str, Any]) -> None:
    st.subheader("Risks and opportunities")
    findings = context["risk_detection"]["findings"]
    for finding in findings:
        label = finding["classification"]
        details = (
            f"Observed: {_format_metric(finding['observed_value'], finding['unit'])}; "
            f"comparison: {_format_metric(finding['comparison_value'], finding['unit'])}; "
            f"threshold: {_format_metric(finding['threshold'], finding['unit'])}."
        )
        text = f"**{label} — {finding['title']}**  \n{finding['rationale']}  \n{details}"
        if label == "Critical":
            st.error(text)
        elif label == "Warning":
            st.warning(text)
        elif label == "Opportunity":
            st.success(text)
        elif label == "Insufficient Data":
            st.info(text)
        else:
            st.caption(f"Stable — {finding['title']}: {finding['rationale']}")
    st.caption(context["risk_detection"]["threshold_assumption"])


def _render_metric_comparison(
    current: Mapping[str, Any],
    comparison: Mapping[str, Any],
    *,
    alt: str,
) -> None:
    rows = []
    for name, value in current.items():
        if isinstance(value, Mapping) or isinstance(value, list):
            continue
        rows.append(
            {
                "Metric": name.replace("_", " ").capitalize(),
                "Current period": value,
                "Comparison period": comparison.get(name),
            }
        )
    if rows:
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            alt=alt,
        )


def _render_metrics_preview(context: Mapping[str, Any]) -> None:
    _render_scorecard(context)
    _render_findings(context)

    current = context["period_metrics"]["current"]
    comparison = context["period_metrics"]["comparison"]
    st.subheader("Agent performance")
    rows = []
    for row in current["agent_performance"]:
        prior = next(
            (
                item
                for item in comparison["agent_performance"]
                if item["agent_name"] == row["agent_name"]
            ),
            {},
        )
        rows.append(
            {
                "AI agent": row["agent_name"],
                "Current executions": row["total_executions"],
                "Current success rate": row["success_rate_percent"],
                "Comparison executions": prior.get("total_executions"),
                "Comparison success rate": prior.get("success_rate_percent"),
                "Current cost per success (USD)": row[
                    "cost_per_successful_execution_usd"
                ],
            }
        )
    if rows:
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            alt="Aggregate AI agent execution and success-rate comparison",
        )
    else:
        st.info("No agent execution records are available in this reporting scope.")

    current_period = current["period"]
    previous_period = comparison["period"]
    st.caption(
        "Current-period completeness: "
        f"{'complete' if current_period['complete'] else 'incomplete'}; "
        "comparison-period completeness: "
        f"{'complete' if previous_period['complete'] else 'incomplete'}."
    )
    st.subheader("Data quality and missing inputs")
    for label, period_metrics in (
        ("Current period", current),
        ("Comparison period", comparison),
    ):
        quality = period_metrics["data_quality"]
        st.caption(
            f"{label}: {quality['execution_records']} filtered execution records; "
            f"missing cost rows: {quality['missing_execution_cost_records']}; "
            "missing effort values on successful executions: "
            f"{quality['missing_manual_effort_records_on_successes']}; "
            "missing review values on successful executions: "
            f"{quality['missing_review_time_records_on_successes']}."
        )
        st.caption(
            f"{quality['missing_cost_assumption']} {quality['missing_time_assumption']}"
        )


def _render_report(
    report: Mapping[str, Any],
    telemetry: Mapping[str, Any],
    context: Mapping[str, Any],
) -> None:
    st.warning(
        report["report_review_status"],
        title="Draft report — human review required",
    )
    st.caption(report["synthetic_data_disclaimer"])
    st.markdown(
        f"**Reporting period:** {_period_label(report['reporting_period'])}  \n"
        f"**Comparison period:** {_period_label(report['comparison_period'])}  \n"
        f"**Generated:** {report['generated_at']}"
    )

    st.header("Executive summary")
    st.write(report["executive_summary"])
    st.header("Leadership KPI scorecard")
    _render_scorecard(context)

    for heading, key in (
        ("Adoption and engagement", "adoption_and_engagement"),
        ("Operational performance", "operational_performance"),
        ("Cost and business value", "cost_and_business_value"),
    ):
        st.subheader(heading)
        st.write(report[key]["narrative"])
        _render_metric_comparison(
            report[key]["current_metrics"],
            report[key]["comparison_metrics"],
            alt=f"Aggregate {heading.lower()} metrics for current and comparison periods",
        )

    agent_section = report["agent_performance"]
    st.subheader("Highest and lowest performing agents")
    highest = agent_section["highest_performing_agent"]
    lowest = agent_section["lowest_performing_agent"]
    if highest is None or lowest is None:
        st.info(
            "Agent rankings are unavailable because no agent met the configured "
            "minimum sample size."
        )
    else:
        high, low = st.columns(2)
        high.metric(
            "Highest success rate",
            f"{highest['agent_name']} — "
            f"{_format_metric(highest['success_rate_percent'], 'percent')}",
        )
        low.metric(
            "Lowest success rate",
            f"{lowest['agent_name']} — "
            f"{_format_metric(lowest['success_rate_percent'], 'percent')}",
        )
        st.caption(
            "Rankings require at least "
            f"{agent_section['minimum_executions_for_ranking']} executions per agent."
        )
    if agent_section["agents"]:
        agent_rows = [
            {
                "AI agent": row["agent_name"],
                "Current executions": row["current_executions"],
                "Current success rate (%)": row["current_success_rate_percent"],
                "Comparison executions": row["comparison_executions"],
                "Comparison success rate (%)": row[
                    "comparison_success_rate_percent"
                ],
                "Current cost per success (USD)": row[
                    "current_cost_per_successful_execution_usd"
                ],
                "Comparison cost per success (USD)": row[
                    "comparison_cost_per_successful_execution_usd"
                ],
            }
            for row in agent_section["agents"]
        ]
        st.dataframe(
            pd.DataFrame(agent_rows),
            hide_index=True,
            width="stretch",
            alt="Aggregate AI agent success-rate and cost comparison by period",
        )

    _render_findings(context)
    st.subheader("Recommended leadership actions")
    for item in report["recommended_leadership_actions"]:
        st.markdown(
            f"**Priority {item['priority']}: {item['action']}**  \n"
            f"{item['rationale']}"
        )
    st.subheader("Decisions required")
    if report["decisions_required"]:
        for decision in report["decisions_required"]:
            st.markdown(f"- {decision}")
    else:
        st.caption("No specific decision was identified.")

    st.subheader("Data limitations and assumptions")
    for item in report["data_limitations_and_assumptions"]:
        st.markdown(f"- {item}")
    st.subheader("Data quality and missing inputs")
    for label, period_key in (
        ("Current period", "current_period"),
        ("Comparison period", "comparison_period"),
    ):
        quality = report["data_quality"][period_key]
        st.caption(
            f"{label}: {quality['execution_records']} filtered attempts; "
            f"{quality['missing_execution_cost_records']} missing cost rows; "
            f"{quality['missing_manual_effort_records_on_successes']} missing "
            "manual-effort values on successes; "
            f"{quality['missing_review_time_records_on_successes']} missing "
            "review values on successes."
        )
    st.caption(
        "Missing cost/time values follow the dashboard's documented calculations; "
        "see the counts above."
    )
    st.subheader("Scenario assumptions")
    st.json(report["scenario_assumptions"])

    validation = report["numerical_validation"]
    if validation["validation_status"] == "needs_human_review":
        st.error(
            "Automated validation found unsupported metric references or "
            "numerical claims. Review the report before using it."
        )
        for group in (
            "unsupported_metric_references",
            "unavailable_metric_references",
            "unsupported_finding_references",
            "unsupported_numerical_claims",
        ):
            for issue in validation.get(group, []):
                st.caption(f"{group.replace('_', ' ').capitalize()}: {issue}")
    else:
        st.info(
            "Deterministic checks passed; this does not establish narrative "
            "factual accuracy. Human review remains required."
        )

    st.download_button(
        "Download Word report (.docx)",
        data=render_report_docx(report),
        file_name="ai_platform_leadership_report_draft.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        key="leadership_report_download_docx",
    )
    st.download_button(
        "Download Markdown report (.md)",
        data=render_report_markdown(report),
        file_name="ai_platform_leadership_report_draft.md",
        mime="text/markdown",
        key="leadership_report_download_markdown",
    )

    with st.expander("Report Generation Details", expanded=False):
        st.write(
            {
                "Reporting period": _period_label(report["reporting_period"]),
                "Analytical functions executed": telemetry.get(
                    "analytical_functions_executed", []
                ),
                "Risk rules triggered": telemetry.get("risk_rules_triggered", []),
                "Model used": telemetry.get("model_name"),
                "Number of LLM requests": telemetry.get("model_request_count"),
                "Input tokens": telemetry.get("input_tokens"),
                "Output tokens": telemetry.get("output_tokens"),
                "Total tokens": telemetry.get("total_tokens"),
                "Total generation time (seconds)": telemetry.get(
                    "total_generation_time_seconds"
                ),
                "Validation status": validation["validation_status"],
                "Synthetic workflow execution costs": (
                    "Business metrics only; OpenAI inference usage is reported "
                    "separately in token telemetry."
                ),
                "Selected filters": context["metadata"]["selected_filters"],
            }
        )


def _period_label(period: Mapping[str, Any]) -> str:
    return f"{period.get('start_date', 'Unavailable')} to {period.get('end_date', 'Unavailable')}"


def render_leadership_reports(
    *,
    filters: Mapping[str, Any] | None = None,
    scenario_assumptions: Mapping[str, float] | None = None,
    data_dir: str | Path | None = None,
) -> None:
    """Render the report page; no cloud request occurs without an explicit click."""
    st.session_state.setdefault(_PENDING_KEY, None)
    st.session_state.setdefault(_PROCESSED_KEY, None)
    st.session_state.setdefault(_PREVIEW_KEY, None)
    st.session_state.setdefault(_REPORT_KEY, None)

    filters = filters or {}
    assumptions = scenario_assumptions or {}
    st.title("Leadership Reports")
    st.caption(
        "Prepare evidence-based leadership reporting from aggregated synthetic data. "
        "Metrics preview is Python-only; AI commentary requires an explicit request."
    )
    st.markdown("**:material/science: Synthetic demonstration data**")

    frequency = st.selectbox(
        "Reporting frequency",
        options=["Weekly", "Monthly", "Custom date range"],
        key="leadership_reporting_frequency",
    )
    try:
        parameters, selected_period = _period_parameters(
            frequency, filters, assumptions, data_dir
        )
    except ValueError as exc:
        st.error(f"Reporting period is invalid: {exc}")
        return

    if selected_period.get("current_period", {}).get("start_date"):
        st.markdown(
            f"**Current period:** {_period_label(selected_period['current_period'])} "
            f"({'complete' if selected_period['current_period'].get('complete') else 'incomplete'})  \n"
            f"**Comparison period:** {_period_label(selected_period['comparison_period'])} "
            f"({'complete' if selected_period['comparison_period'].get('complete') else 'incomplete'})"
        )
    st.caption(
        "Active dashboard filters: "
        + json.dumps(
            parameters.get("filters", filters),
            sort_keys=True,
            ensure_ascii=False,
        )
    )
    st.caption(
        "The reporting-period selector determines report dates; department, "
        "therapeutic area, agent, and execution-status selections are inherited "
        "from the dashboard."
    )

    if not parameters:
        st.warning("No complete reporting period is available for this dataset.")
        return

    signature = _selection_signature(parameters)
    preview_column, report_column = st.columns(2)
    with preview_column:
        preview_clicked = st.button(
            "Generate Metrics Preview",
            key="leadership_metrics_preview_button",
            icon=":material/analytics:",
            width="stretch",
        )
    ai_status = _local_ai_status()
    with report_column:
        st.button(
            "Generate AI Leadership Report",
            key="leadership_ai_report_button",
            icon=":material/description:",
            width="stretch",
            disabled=ai_status != "enabled",
            on_click=_queue_report_request,
            args=(signature, parameters),
        )

    if ai_status == "disabled":
        st.info(
            "AI reporting is disabled in this run. Start with the existing "
            "run_local_dashboard.py launcher to enable local AI features."
        )
    elif ai_status == "missing_key":
        st.warning("The local AI launcher is enabled but no runtime API key is available.")

    if preview_clicked:
        try:
            preview = build_reporting_metrics(
                parameters["frequency"],
                start_date=parameters["start_date"],
                end_date=parameters["end_date"],
                filters=parameters["filters"],
                scenario_assumptions=parameters["scenario_assumptions"],
                data_dir=data_dir,
            )
            preview["risk_detection"] = detect_risks_and_opportunities(
                preview["period_metrics"]["current"],
                preview["period_metrics"]["comparison"],
                current_period_complete=preview["metadata"]["current_period"][
                    "complete"
                ],
                comparison_period_complete=preview["metadata"][
                    "comparison_period"
                ]["complete"],
            )
            st.session_state[_PREVIEW_KEY] = {
                "signature": signature,
                "context": preview,
            }
        except (ValueError, KeyError) as exc:
            st.error(f"Metrics preview could not be calculated: {exc}")

    pending = st.session_state.get(_PENDING_KEY)
    if (
        isinstance(pending, dict)
        and pending.get("request_id") != st.session_state.get(_PROCESSED_KEY)
    ):
        request_id = pending.get("request_id")
        st.session_state[_PROCESSED_KEY] = request_id
        st.session_state[_PENDING_KEY] = None
        if _local_ai_status() != "enabled":
            st.session_state[_REPORT_KEY] = {
                "signature": pending["signature"],
                "error": "AI reporting is disabled or the runtime key is unavailable.",
            }
        else:
            try:
                with st.spinner("Generating a draft leadership report..."):
                    result = run_leadership_reporting(
                        _runtime_api_key(),
                        **pending["parameters"],
                        model=os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
                    )
                st.session_state[_REPORT_KEY] = {
                    "signature": pending["signature"],
                    "result": result,
                }
                st.session_state[_PREVIEW_KEY] = {
                    "signature": pending["signature"],
                    "context": result["context"],
                }
            except (LeadershipReportError, ValueError) as exc:
                st.session_state[_REPORT_KEY] = {
                    "signature": pending["signature"],
                    "error": str(exc),
                }

    preview_state = st.session_state.get(_PREVIEW_KEY)
    report_state = st.session_state.get(_REPORT_KEY)
    if preview_state:
        if preview_state["signature"] != signature:
            st.warning(
                "The metrics preview reflects an earlier reporting period or "
                "filter scope. Generate a fresh preview to update it."
            )
        _render_metrics_preview(preview_state["context"])

    if report_state:
        if report_state["signature"] != signature:
            st.warning(
                "This report was generated for a different reporting period or "
                "filter scope and is now marked outdated."
            )
        if "error" in report_state:
            st.error(f"Leadership report generation could not complete: {report_state['error']}")
        else:
            result = report_state["result"]
            if result["report"] is None:
                st.error(
                    "No reviewable report was returned. Completion status: "
                    f"{result['telemetry']['completion_status']}."
                )
                if result.get("context"):
                    _render_metrics_preview(result["context"])
            else:
                _render_report(
                    result["report"],
                    result["telemetry"],
                    result["context"],
                )


__all__ = ["render_leadership_reports"]
