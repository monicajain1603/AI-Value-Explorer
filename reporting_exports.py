"""In-memory Markdown and Word exports for leadership report drafts."""

from __future__ import annotations

from io import BytesIO
from typing import Any, Mapping


def _format_value(value: Any, unit: str | None = None) -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, float)):
        if unit == "percent" or (unit and unit.startswith("percent ")):
            return f"{value:,.1f}%"
        if unit == "percentage points":
            suffix = " pp"
            return f"{value:,.1f}{suffix}"
        if unit in {"USD", "USD/success"}:
            return f"${value:,.2f}"
        if unit == "hours":
            return f"{value:,.1f} hours"
        return f"{value:,.2f}" if isinstance(value, float) else f"{value:,}"
    return str(value)


def _period_label(period: Mapping[str, Any]) -> str:
    return f"{period.get('start_date', 'Unavailable')} to {period.get('end_date', 'Unavailable')}"


def render_report_markdown(report: Mapping[str, Any]) -> str:
    """Render a leadership report as an exportable Markdown document."""
    lines = [
        f"# {report.get('report_title', 'Leadership report')}",
        "",
        f"**{report.get('report_review_status', 'DRAFT — HUMAN REVIEW REQUIRED')}**",
        "",
        str(report.get("synthetic_data_disclaimer", "")),
        "",
        f"- **Reporting period:** {_period_label(report.get('reporting_period', {}))}",
        f"- **Comparison period:** {_period_label(report.get('comparison_period', {}))}",
        f"- **Frequency:** {report.get('reporting_frequency', 'Unavailable')}",
        f"- **Generated:** {report.get('generated_at', 'Unavailable')}",
        "",
        "## Executive summary",
        "",
        str(report.get("executive_summary", "Unavailable")),
        "",
        "## Leadership KPI scorecard",
        "",
        "| KPI | Current | Comparison | Change |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in report.get("leadership_kpi_scorecard", []):
        change = row.get("change") or {}
        change_value = change.get("absolute_change")
        change_label = _format_value(change_value, change.get("change_type"))
        if change.get("change_type") != "percentage_points":
            percent_change = change.get("percentage_change")
            if percent_change is not None:
                change_label += f" ({_format_value(percent_change, 'percent')})"
        lines.append(
            "| {metric} | {current} | {comparison} | {change} |".format(
                metric=row.get("metric", "Metric"),
                current=_format_value(row.get("current_value"), row.get("unit")),
                comparison=_format_value(
                    row.get("comparison_value"), row.get("unit")
                ),
                change=change_label,
            )
        )

    section_specs = (
        ("Adoption and engagement", "adoption_and_engagement"),
        ("Operational performance", "operational_performance"),
        ("Cost and business value", "cost_and_business_value"),
    )
    for title, key in section_specs:
        section = report.get(key, {})
        lines.extend(["", f"## {title}", "", str(section.get("narrative", "")), ""])
        current_metrics = section.get("current_metrics", {})
        comparison_metrics = section.get("comparison_metrics", {})
        if current_metrics:
            lines.extend(
                [
                    "| Metric | Current | Comparison |",
                    "| --- | ---: | ---: |",
                ]
            )
            for name, value in current_metrics.items():
                if isinstance(value, (int, float)) or value is None:
                    old_value = comparison_metrics.get(name)
                    lines.append(
                        f"| {name.replace('_', ' ').capitalize()} | "
                        f"{_format_value(value)} | {_format_value(old_value)} |"
                    )

    agent_section = report.get("agent_performance", {})
    lines.extend(["", "## Agent performance", ""])
    highest = agent_section.get("highest_performing_agent")
    lowest = agent_section.get("lowest_performing_agent")
    if highest is None or lowest is None:
        lines.append(
            "No highest or lowest agent ranking is available at the configured "
            "minimum sample size."
        )
    else:
        lines.extend(
            [
                f"- **Highest-performing agent (by success rate):** "
                f"{highest['agent_name']} — "
                f"{_format_value(highest['success_rate_percent'], 'percent')} "
                f"({highest['total_executions']} executions).",
                f"- **Lowest-performing agent (by success rate):** "
                f"{lowest['agent_name']} — "
                f"{_format_value(lowest['success_rate_percent'], 'percent')} "
                f"({lowest['total_executions']} executions).",
                f"- Rankings require at least "
                f"{agent_section.get('minimum_executions_for_ranking')} executions per agent.",
            ]
        )
    if agent_section.get("agents"):
        lines.extend(
            [
                "",
                "| Agent | Current attempts | Current success rate | Current cost/success | Comparison attempts | Comparison success rate | Comparison cost/success |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in agent_section["agents"]:
            lines.append(
                f"| {row['agent_name']} | "
                f"{_format_value(row['current_executions'])} | "
                f"{_format_value(row['current_success_rate_percent'], 'percent')} | "
                f"{_format_value(row['current_cost_per_successful_execution_usd'], 'USD/success')} | "
                f"{_format_value(row['comparison_executions'])} | "
                f"{_format_value(row['comparison_success_rate_percent'], 'percent')} | "
                f"{_format_value(row['comparison_cost_per_successful_execution_usd'], 'USD/success')} |"
            )

    findings = report.get("risks_and_exceptions", [])
    lines.extend(["", "## Risks and exceptions", ""])
    relevant_findings = [
        item for item in findings if item.get("classification") != "Stable"
    ]
    if not relevant_findings:
        lines.append("No configured risk rules were triggered.")
    for item in relevant_findings:
        lines.append(
            f"- **{item.get('classification')}: {item.get('title')}** — "
            f"{item.get('rationale')} Observed: "
            f"{_format_value(item.get('observed_value'), item.get('unit'))}; "
            f"comparison: {_format_value(item.get('comparison_value'), item.get('unit'))}; "
            f"threshold: {_format_value(item.get('threshold'), item.get('unit'))}."
        )
        if item.get("executive_commentary"):
            lines.append(f"  - Leadership interpretation: {item['executive_commentary']}")

    lines.extend(["", "## Opportunities for improvement", ""])
    opportunities = report.get("opportunities_for_improvement", [])
    if not opportunities:
        lines.append("No deterministic opportunity rule was triggered.")
    for item in opportunities:
        lines.append(
            f"- **{item.get('title')}** — "
            f"{item.get('executive_commentary') or item.get('rationale')}"
        )

    lines.extend(["", "## Recommended leadership actions", ""])
    for item in report.get("recommended_leadership_actions", []):
        lines.extend(
            [
                f"{item.get('priority')}. **{item.get('action')}**",
                f"   - Rationale: {item.get('rationale')}",
            ]
        )
        evidence = item.get("supporting_metric_ids") or []
        finding_ids = item.get("supporting_finding_ids") or []
        if evidence or finding_ids:
            lines.append(
                "   - Supporting evidence: "
                + ", ".join([*evidence, *finding_ids])
            )

    lines.extend(["", "## Decisions required", ""])
    decisions = report.get("decisions_required") or []
    lines.extend([f"- {item}" for item in decisions] or ["No specific decision was identified."])
    lines.extend(["", "## Data limitations and assumptions", ""])
    lines.extend(
        [
            f"- {item}"
            for item in report.get("data_limitations_and_assumptions", [])
        ]
    )

    validation = report.get("numerical_validation", {})
    data_quality = report.get("data_quality", {})
    lines.extend(["", "## Data quality and missing inputs", ""])
    for label, key in (
        ("Current period", "current_period"),
        ("Comparison period", "comparison_period"),
    ):
        quality = data_quality.get(key, {})
        lines.append(
            f"- **{label}:** filtered executions "
            f"{_format_value(quality.get('execution_records'))}; missing costs "
            f"{_format_value(quality.get('missing_execution_cost_records'))}; "
            "missing manual-effort values on successes "
            f"{_format_value(quality.get('missing_manual_effort_records_on_successes'))}; "
            "missing review values on successes "
            f"{_format_value(quality.get('missing_review_time_records_on_successes'))}."
        )
    lines.extend(
        [
            "- Missing cost and time input handling follows the documented dashboard definitions.",
            "",
            "## Scenario assumptions",
            "",
        ]
    )
    for name, value in report.get("scenario_assumptions", {}).items():
        lines.append(f"- {name.replace('_', ' ').capitalize()}: {_format_value(value)}")
    lines.extend(
        [
            "",
            "## Validation and review",
            "",
            f"- Validation status: {validation.get('validation_status', 'Unavailable')}",
            f"- Review status: {report.get('report_review_status', REPORT_REVIEW_STATUS)}",
            "- Automated checks do not prove that narrative interpretations are factually accurate.",
        ]
    )
    return "\n".join(lines).strip() + "\n"


REPORT_REVIEW_STATUS = "DRAFT — HUMAN REVIEW REQUIRED"


def render_report_docx(report: Mapping[str, Any]) -> bytes:
    """Create a formatted Word document in memory without writing to disk."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

    styles = document.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(9)
    for name in ("Title", "Heading 1", "Heading 2"):
        styles[name].font.name = "Arial"
        styles[name].font.color.rgb = RGBColor(17, 17, 17)
    styles["Heading 1"].font.color.rgb = RGBColor(215, 25, 32)

    title = document.add_heading(
        str(report.get("report_title", "Leadership report")), level=0
    )
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    status = document.add_paragraph()
    status_run = status.add_run(
        str(report.get("report_review_status", REPORT_REVIEW_STATUS))
    )
    status_run.bold = True
    status_run.font.color.rgb = RGBColor(215, 25, 32)
    disclaimer = document.add_paragraph(
        str(report.get("synthetic_data_disclaimer", ""))
    )
    disclaimer.paragraph_format.space_after = Pt(8)

    document.add_paragraph(
        f"Reporting period: {_period_label(report.get('reporting_period', {}))}"
    )
    document.add_paragraph(
        f"Comparison period: {_period_label(report.get('comparison_period', {}))}"
    )
    document.add_paragraph(
        f"Frequency: {report.get('reporting_frequency', 'Unavailable')} | "
        f"Generated: {report.get('generated_at', 'Unavailable')}"
    )

    def add_table(headers: list[str], rows: list[list[str]]) -> None:
        table = document.add_table(rows=1, cols=len(headers))
        table.style = "Table Grid"
        for index, value in enumerate(headers):
            cell = table.rows[0].cells[index]
            cell.text = value
            properties = cell._tc.get_or_add_tcPr()
            shading = OxmlElement("w:shd")
            shading.set(qn("w:fill"), "D71920")
            properties.append(shading)
            for run in cell.paragraphs[0].runs:
                run.bold = True
                run.font.color.rgb = RGBColor(255, 255, 255)
        for values in rows:
            cells = table.add_row().cells
            for index, value in enumerate(values):
                cells[index].text = value

    document.add_heading("Executive summary", level=1)
    document.add_paragraph(str(report.get("executive_summary", "Unavailable")))

    document.add_heading("Leadership KPI scorecard", level=1)
    scorecard_rows = []
    for row in report.get("leadership_kpi_scorecard", []):
        change = row.get("change") or {}
        change_value = change.get("absolute_change")
        change_text = _format_value(change_value, change.get("change_type"))
        if change.get("change_type") != "percentage_points":
            pct = change.get("percentage_change")
            if pct is not None:
                change_text += f" ({_format_value(pct, 'percent')})"
        scorecard_rows.append(
            [
                str(row.get("metric")),
                _format_value(row.get("current_value"), row.get("unit")),
                _format_value(row.get("comparison_value"), row.get("unit")),
                change_text,
            ]
        )
    add_table(["KPI", "Current", "Comparison", "Change"], scorecard_rows)

    for heading, key in (
        ("Adoption and engagement", "adoption_and_engagement"),
        ("Operational performance", "operational_performance"),
        ("Cost and business value", "cost_and_business_value"),
    ):
        section_data = report.get(key, {})
        document.add_heading(heading, level=1)
        document.add_paragraph(str(section_data.get("narrative", "")))

    agents = report.get("agent_performance", {})
    document.add_heading("Agent performance", level=1)
    highest = agents.get("highest_performing_agent")
    lowest = agents.get("lowest_performing_agent")
    if highest is not None:
        document.add_paragraph(
            f"Highest-performing by success rate: {highest['agent_name']} "
            f"({_format_value(highest['success_rate_percent'], 'percent')}; "
            f"{highest['total_executions']} executions)."
        )
    if lowest is not None:
        document.add_paragraph(
            f"Lowest-performing by success rate: {lowest['agent_name']} "
            f"({_format_value(lowest['success_rate_percent'], 'percent')}; "
            f"{lowest['total_executions']} executions)."
        )
    add_table(
        [
            "Agent",
            "Current attempts",
            "Current success rate",
            "Current cost/success",
            "Prior attempts",
            "Prior success rate",
            "Prior cost/success",
        ],
        [
            [
                str(row["agent_name"]),
                _format_value(row["current_executions"]),
                _format_value(row["current_success_rate_percent"], "percent"),
                _format_value(
                    row["current_cost_per_successful_execution_usd"],
                    "USD/success",
                ),
                _format_value(row["comparison_executions"]),
                _format_value(row["comparison_success_rate_percent"], "percent"),
                _format_value(
                    row["comparison_cost_per_successful_execution_usd"],
                    "USD/success",
                ),
            ]
            for row in agents.get("agents", [])
        ],
    )

    document.add_heading("Risks and exceptions", level=1)
    relevant_findings = [
        item
        for item in report.get("risks_and_exceptions", [])
        if item.get("classification") != "Stable"
    ]
    if not relevant_findings:
        document.add_paragraph("No configured risk rules were triggered.")
    for item in relevant_findings:
        paragraph = document.add_paragraph(style="List Bullet")
        paragraph.add_run(
            f"{item.get('classification')}: {item.get('title')} — "
            f"{item.get('rationale')} "
        ).bold = True
        paragraph.add_run(
            f"Observed {_format_value(item.get('observed_value'), item.get('unit'))}; "
            f"comparison {_format_value(item.get('comparison_value'), item.get('unit'))}; "
            f"threshold {_format_value(item.get('threshold'), item.get('unit'))}."
        )
        if item.get("executive_commentary"):
            document.add_paragraph(item["executive_commentary"])

    document.add_heading("Opportunities for improvement", level=1)
    for item in report.get("opportunities_for_improvement", []):
        document.add_paragraph(
            f"{item.get('title')}: "
            f"{item.get('executive_commentary') or item.get('rationale')}",
            style="List Bullet",
        )

    document.add_heading("Recommended leadership actions", level=1)
    for item in report.get("recommended_leadership_actions", []):
        document.add_paragraph(
            f"{item.get('priority')}. {item.get('action')}", style="List Number"
        )
        document.add_paragraph(f"Rationale: {item.get('rationale')}")
        references = [
            *item.get("supporting_metric_ids", []),
            *item.get("supporting_finding_ids", []),
        ]
        if references:
            document.add_paragraph(
                "Supporting evidence: " + ", ".join(references)
            )

    document.add_heading("Decisions required", level=1)
    decisions = report.get("decisions_required") or []
    if not decisions:
        document.add_paragraph("No specific decision was identified.")
    for item in decisions:
        document.add_paragraph(item, style="List Bullet")

    document.add_heading("Data limitations and assumptions", level=1)
    for item in report.get("data_limitations_and_assumptions", []):
        document.add_paragraph(str(item), style="List Bullet")
    document.add_heading("Data quality and missing inputs", level=1)
    data_quality = report.get("data_quality", {})
    for label, key in (
        ("Current period", "current_period"),
        ("Comparison period", "comparison_period"),
    ):
        quality = data_quality.get(key, {})
        document.add_paragraph(
            f"{label}: {quality.get('execution_records', 'Unavailable')} filtered "
            f"executions; {quality.get('missing_execution_cost_records', 'Unavailable')} "
            "missing cost rows; "
            f"{quality.get('missing_manual_effort_records_on_successes', 'Unavailable')} "
            "missing manual-effort values on successful executions; "
            f"{quality.get('missing_review_time_records_on_successes', 'Unavailable')} "
            "missing review values on successful executions."
        )
    document.add_paragraph(
        "Missing cost and time input handling follows the documented dashboard definitions."
    )
    document.add_heading("Scenario assumptions", level=1)
    for name, value in report.get("scenario_assumptions", {}).items():
        document.add_paragraph(
            f"{name.replace('_', ' ').capitalize()}: {_format_value(value)}",
            style="List Bullet",
        )

    document.add_heading("Validation and review", level=1)
    validation = report.get("numerical_validation", {})
    document.add_paragraph(
        f"Validation status: {validation.get('validation_status', 'Unavailable')}"
    )
    document.add_paragraph(
        "Automated checks do not prove that narrative interpretations are factually accurate."
    )

    output = BytesIO()
    document.save(output)
    return output.getvalue()


__all__ = ["render_report_docx", "render_report_markdown"]
