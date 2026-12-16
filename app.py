from pathlib import Path
import textwrap

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from chat_interface import render_ask_ai_interface
from business_value_metrics import (
    SCENARIO_PRESETS,
    calculate_business_value_scenario,
    net_saved_minutes,
    safe_divide,
)
from insight_ui import render_ai_executive_insights
from leadership_reporting_ui import render_leadership_reports
from adoption_metrics import (
    AdoptionData,
    calculate_adoption_analytics,
    load_adoption_data,
)
from retention_metrics import calculate_retention_analytics


DATA_FILE = Path(__file__).resolve().parent / "usage_data.csv"

st.set_page_config(
    page_title="AI Platform Value Explorer",
    page_icon="AI",
    layout="wide",
)

J_AND_J_RED = "#D71920"
BLACK = "#111111"
DARK_GREY = "#4A4A4A"
MID_GREY = "#737373"
LIGHT_GREY = "#F3F4F6"
BORDER_GREY = "#D9D9D9"
WHITE = "#FFFFFF"


st.markdown(
    f"""
    <style>
    :root {{
        color-scheme: light;
    }}
    html, body, [class*="css"] {{
        font-family: "Segoe UI", Arial, sans-serif;
    }}
    .stApp {{
        background-color: {WHITE};
        color: {BLACK};
    }}
    .main .block-container {{
        max-width: 1600px;
        padding-top: 0.75rem;
        padding-left: 1rem;
        padding-right: 1rem;
        padding-bottom: 2rem;
    }}
    [data-testid="stSidebar"] {{
        background-color: {LIGHT_GREY};
        border-right: 1px solid {BORDER_GREY};
    }}
    [data-testid="stSidebar"] * {{
        color: {BLACK};
    }}
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {{
        color: {BLACK} !important;
        font-weight: 700 !important;
    }}
    [data-testid="stSidebar"] [data-baseweb="input"],
    [data-testid="stSidebar"] [data-baseweb="select"] {{
        background-color: {WHITE} !important;
        border-color: {BORDER_GREY} !important;
        color: {BLACK} !important;
    }}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
        color: {DARK_GREY} !important;
    }}
    .enterprise-header {{
        background: {WHITE};
        border: 1px solid {BORDER_GREY};
        border-top: 5px solid {J_AND_J_RED};
        border-radius: 12px;
        box-shadow: 0 4px 14px rgba(17, 17, 17, 0.07);
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
    }}
    .enterprise-header h1 {{
        color: {BLACK};
        font-size: 2rem;
        line-height: 1.15;
        margin: 0;
        font-weight: 760;
    }}
    .enterprise-subtitle {{
        color: {DARK_GREY};
        font-size: 1rem;
        margin-top: 0.35rem;
        margin-bottom: 0.55rem;
    }}
    .synthetic-badge {{
        display: inline-block;
        background: {J_AND_J_RED};
        color: {WHITE};
        border-radius: 999px;
        padding: 0.32rem 0.72rem;
        font-size: 0.78rem;
        font-weight: 750;
        letter-spacing: 0.02em;
    }}
    [data-testid="stMetric"] {{
        background: {WHITE};
        border: 1px solid {BORDER_GREY};
        border-radius: 10px;
        box-shadow: 0 3px 10px rgba(17, 17, 17, 0.06);
        min-height: 112px;
        height: auto;
        padding: 0.75rem 0.9rem;
        overflow: visible;
    }}
    [data-testid="stMetricLabel"] {{
        color: {DARK_GREY} !important;
        font-size: 0.78rem !important;
        font-weight: 700 !important;
        min-height: 2rem;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere;
    }}
    [data-testid="stMetricLabel"] * {{
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere;
    }}
    [data-testid="stMetricValue"] {{
        color: {BLACK} !important;
        font-size: 1.55rem !important;
        font-weight: 760 !important;
    }}
    [data-testid="stMetricDelta"] {{
        color: {DARK_GREY} !important;
    }}
    [data-testid="stTabs"] button {{
        color: {DARK_GREY};
        font-weight: 700;
    }}
    [data-testid="stTabs"] button[aria-selected="true"] {{
        color: {J_AND_J_RED};
        border-bottom-color: {J_AND_J_RED};
    }}
    .section-title {{
        color: {BLACK};
        font-size: 1.15rem;
        font-weight: 760;
        margin: 0.75rem 0 0.55rem;
    }}
    .assumption-box {{
        background: {LIGHT_GREY};
        border-left: 4px solid {J_AND_J_RED};
        border-radius: 8px;
        color: {DARK_GREY};
        padding: 0.65rem 0.8rem;
        margin: 0.15rem 0 0.8rem;
        font-size: 0.82rem;
    }}
    .sidebar-reset {{
        margin-top: 0.25rem;
    }}
    @media (max-width: 1100px) {{
        .main .block-container {{
            padding-left: 0.65rem;
            padding-right: 0.65rem;
        }}
        [data-testid="stHorizontalBlock"] {{
            flex-wrap: wrap !important;
        }}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
            flex: 1 1 100% !important;
            min-width: min(100%, 480px) !important;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    df["Execution Date"] = pd.to_datetime(df["Execution Date"], errors="coerce")

    numeric_columns = [
        "Input Tokens",
        "Output Tokens",
        "Execution Time in Seconds",
        "Estimated Manual Effort in Minutes",
        "Human Review Time in Minutes",
        "AI Execution Cost in USD",
        "User Satisfaction Rating",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


@st.cache_data
def load_adoption_inputs(data_dir: str) -> AdoptionData:
    return load_adoption_data(data_dir)


@st.cache_data
def load_retention_analytics(
    users: pd.DataFrame,
    executions: pd.DataFrame,
    start_date,
    end_date,
    departments: tuple[str, ...],
    therapeutic_areas: tuple[str, ...],
):
    return calculate_retention_analytics(
        users,
        executions,
        start_date,
        end_date,
        departments=list(departments) or None,
        therapeutic_areas=list(therapeutic_areas) or None,
    )


def format_count(value) -> str:
    return f"{value:,}" if value is not None else "N/A"


def format_percentage(value) -> str:
    return f"{value:.1f}%" if value is not None else "N/A"


def format_currency(value, minimum_four_decimals: bool = False) -> str:
    if value is None:
        return "N/A"
    if minimum_four_decimals or abs(value) < 1:
        return f"${value:,.4f}"
    return f"${value:,.2f}"


def plot_layout(fig, title: str, height: int = 390):
    wrapped_title = "<br>".join(textwrap.wrap(title, width=42))
    fig.update_traces(cliponaxis=False, selector={"type": "bar"})
    fig.update_layout(
        title={"text": wrapped_title, "x": 0.02, "xanchor": "left"},
        plot_bgcolor=WHITE,
        paper_bgcolor=WHITE,
        font={"family": "Segoe UI, Arial", "color": BLACK, "size": 13},
        title_font={"size": 18, "color": BLACK},
        height=height,
        margin={"l": 35, "r": 85, "t": 82, "b": 60},
        hoverlabel={"bgcolor": WHITE, "font": {"color": BLACK}},
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def empty_chart(message: str = "No data matches the current filters"):
    fig = px.scatter()
    fig.update_layout(
        plot_bgcolor=WHITE,
        paper_bgcolor=WHITE,
        xaxis={"visible": False},
        yaxis={"visible": False},
        annotations=[
            {
                "text": message,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"size": 16, "color": DARK_GREY},
            }
        ],
        height=390,
        margin={"l": 20, "r": 20, "t": 55, "b": 35},
    )
    return fig


try:
    df = load_data()
    adoption_data = load_adoption_inputs(str(DATA_FILE.parent))
except FileNotFoundError:
    st.error("A required CSV data file was not found beside app.py.")
    st.stop()
except Exception as exc:
    st.error(f"The dataset could not be loaded: {exc}")
    st.stop()

valid_dates = df["Execution Date"].dropna()
if valid_dates.empty:
    st.error("The dataset does not contain valid execution dates.")
    st.stop()

minimum_date = valid_dates.min().date()
maximum_date = valid_dates.max().date()

st.markdown(
    f"""
    <div class="enterprise-header">
        <h1>AI Platform Value Explorer</h1>
        <div class="enterprise-subtitle">
            Measuring Enterprise AI Adoption, Performance and Business Impact
        </div>
        <span class="synthetic-badge">SYNTHETIC DATA DEMONSTRATION</span>
    </div>
    """,
    unsafe_allow_html=True,
)


def reset_filters():
    st.session_state["date_range"] = (minimum_date, maximum_date)
    st.session_state["departments"] = []
    st.session_state["therapeutic_areas"] = []
    st.session_state["agent_names"] = []
    st.session_state["execution_statuses"] = []


def apply_scenario_preset():
    preset_name = st.session_state["business_value_preset"]
    if preset_name in SCENARIO_PRESETS:
        for key, value in SCENARIO_PRESETS[preset_name].items():
            st.session_state[key] = value
        st.session_state["business_value_applied_preset"] = preset_name


def reset_scenario_assumptions():
    st.session_state["business_value_preset"] = "Base Case"
    for key, value in SCENARIO_PRESETS["Base Case"].items():
        st.session_state[key] = value
    st.session_state["business_value_applied_preset"] = "Base Case"


def mark_scenario_custom():
    st.session_state["business_value_preset"] = "Custom"
    st.session_state["business_value_applied_preset"] = "Custom"


def format_scenario_currency(value) -> str:
    if value is None:
        return "N/A"
    if value < 0:
        return "-" + format_currency(abs(value))
    return format_currency(value)


st.sidebar.markdown("### Dashboard Filters")

date_range = st.sidebar.date_input(
    "Date Range",
    value=(minimum_date, maximum_date),
    min_value=minimum_date,
    max_value=maximum_date,
    key="date_range",
)
st.sidebar.caption("Choose a start and end date.")

departments = st.sidebar.multiselect(
    "Department",
    options=sorted(df["Department"].dropna().unique().tolist()),
    placeholder="Select departments",
    key="departments",
)
therapeutic_areas = st.sidebar.multiselect(
    "Therapeutic Area",
    options=sorted(df["Therapeutic Area"].dropna().unique().tolist()),
    placeholder="Select therapeutic areas",
    key="therapeutic_areas",
)
agent_names = st.sidebar.multiselect(
    "AI Agent",
    options=sorted(df["Agent Name"].dropna().unique().tolist()),
    placeholder="Select AI agents",
    key="agent_names",
)
execution_statuses = st.sidebar.multiselect(
    "Execution Status",
    options=sorted(df["Execution Status"].dropna().unique().tolist()),
    placeholder="Select execution statuses",
    key="execution_statuses",
)

st.sidebar.button(
    "Reset All Filters",
    on_click=reset_filters,
    width="stretch",
    key="reset_all_filters",
)


filtered = df.copy()

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date = pd.Timestamp(date_range[0])
    end_date = (
        pd.Timestamp(date_range[1])
        + pd.Timedelta(days=1)
        - pd.Timedelta(microseconds=1)
    )
    filtered = filtered[
        filtered["Execution Date"].between(start_date, end_date, inclusive="both")
    ]
elif isinstance(date_range, tuple) and len(date_range) == 1:
    start_date = pd.Timestamp(date_range[0])
    end_date = start_date + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    filtered = filtered[
        filtered["Execution Date"].between(start_date, end_date, inclusive="both")
    ]

if departments:
    filtered = filtered[filtered["Department"].isin(departments)]
if therapeutic_areas:
    filtered = filtered[filtered["Therapeutic Area"].isin(therapeutic_areas)]
if agent_names:
    filtered = filtered[filtered["Agent Name"].isin(agent_names)]
if execution_statuses:
    filtered = filtered[filtered["Execution Status"].isin(execution_statuses)]


row_count = len(filtered)
unique_users = filtered["User ID"].nunique() if row_count else None
successful = filtered[filtered["Execution Status"].eq("Successful")]
successful_count = len(successful)

if isinstance(date_range, tuple) and date_range:
    retention_start = date_range[0]
    retention_end = date_range[-1]
else:
    retention_start = minimum_date
    retention_end = maximum_date

try:
    retention_analysis = load_retention_analytics(
        adoption_data.users,
        adoption_data.executions,
        retention_start,
        retention_end,
        tuple(departments),
        tuple(therapeutic_areas),
    )
except Exception as exc:
    st.error(f"Retention analytics could not be calculated: {exc}")
    st.stop()

success_rate = (
    safe_divide(successful_count * 100, row_count)
    if row_count
    else None
)

total_cost = (
    filtered["AI Execution Cost in USD"].fillna(0).sum()
    if row_count
    else None
)
average_cost = (
    safe_divide(total_cost, row_count)
    if row_count and total_cost is not None
    else None
)

net_minutes = net_saved_minutes(successful).sum() if successful_count else None
net_human_hours_saved = net_minutes / 60 if net_minutes is not None else None
cost_per_success = (
    safe_divide(total_cost, successful_count)
    if successful_count and total_cost is not None
    else None
)


def render_kpis():
    with st.grid(4, min_column_width=190, gap="small"):
        st.metric(
            "Unique users",
            format_count(unique_users),
            help="Count of distinct User ID values in the filtered dataset.",
        )
        st.metric(
            "Total workflow executions",
            format_count(row_count),
            help="Number of filtered records, regardless of execution status.",
        )
        st.metric(
            "Successful executions",
            format_count(successful_count),
            help="Number of filtered records where Execution Status is Successful.",
        )
        st.metric(
            "Workflow success rate",
            format_percentage(success_rate),
            help="Successful executions divided by all filtered executions.",
        )

    with st.grid(4, min_column_width=190, gap="small"):
        st.metric(
            "Total AI execution cost",
            format_currency(total_cost),
            help="Sum of AI Execution Cost in USD across filtered executions.",
        )
        st.metric(
            "Average cost per execution",
            format_currency(average_cost, minimum_four_decimals=True),
            help="Total AI execution cost divided by all filtered executions.",
        )
        st.metric(
            "Estimated net human hours saved",
            (
                f"{net_human_hours_saved:,.1f}"
                if net_human_hours_saved is not None
                else "N/A"
            ),
            help=(
                "Successful executions only. For each row, Estimated Manual Effort "
                "minus Human Review Time is clipped at zero, summed, and divided by 60."
            ),
        )
        st.metric(
            "AI cost per successful execution",
            format_currency(cost_per_success, minimum_four_decimals=True),
            help="Total AI execution cost divided by successful executions.",
        )


def render_plotly_chart(fig, *, width="stretch", key: str):
    alt = (fig.layout.title.text or "No data matches the selected filters").replace(
        "<br>", " "
    )
    st.plotly_chart(fig, width=width, key=key, alt=alt)


def render_empty_or_chart(fig, key: str):
    if row_count == 0:
        render_plotly_chart(empty_chart(), key=key)
    else:
        render_plotly_chart(fig, key=key)


def build_monthly_chart():
    chart_df = filtered.copy()
    chart_df["Month"] = chart_df["Execution Date"].dt.to_period("M").astype(str)
    monthly = (
        chart_df.groupby("Month", as_index=False)
        .size()
        .rename(columns={"size": "Executions"})
        .sort_values("Month")
    )
    monthly["Month Label"] = pd.to_datetime(monthly["Month"]).dt.strftime("%b %Y")
    fig = px.line(
        monthly,
        x="Month Label",
        y="Executions",
        markers=True,
    )
    fig.update_traces(line_color=J_AND_J_RED, marker_color=J_AND_J_RED)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=BORDER_GREY, rangemode="tozero")
    return plot_layout(fig, "Monthly Workflow Execution Trend")


def build_agent_chart():
    agent_counts = (
        filtered.groupby("Agent Name", as_index=False)
        .size()
        .rename(columns={"size": "Executions"})
        .sort_values("Executions", ascending=True)
    )
    fig = px.bar(
        agent_counts,
        x="Executions",
        y="Agent Name",
        orientation="h",
        text="Executions",
    )
    fig.update_traces(marker_color=J_AND_J_RED, textposition="outside")
    fig.update_xaxes(gridcolor=BORDER_GREY, rangemode="tozero")
    fig.update_yaxes(showgrid=False)
    return plot_layout(fig, "Workflow Executions by AI Agent")


def build_status_chart():
    status_counts = (
        filtered.groupby("Execution Status", as_index=False)
        .size()
        .rename(columns={"size": "Executions"})
        .sort_values("Executions", ascending=False)
    )
    fig = px.pie(
        status_counts,
        names="Execution Status",
        values="Executions",
        hole=0.62,
        color="Execution Status",
        color_discrete_map={
            "Successful": BLACK,
            "Failed": J_AND_J_RED,
            "Timed Out": MID_GREY,
        },
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate="%{label}: %{value:,} executions (%{percent})<extra></extra>",
    )
    fig.update_layout(
        legend={"orientation": "h", "y": -0.12},
    )
    return plot_layout(fig, "Execution Status Distribution")


def build_department_cost_chart():
    department_cost = (
        filtered.groupby("Department", as_index=False)["AI Execution Cost in USD"]
        .sum(min_count=1)
        .rename(columns={"AI Execution Cost in USD": "Total Cost"})
        .fillna({"Total Cost": 0})
        .sort_values("Total Cost", ascending=True)
    )
    fig = px.bar(
        department_cost,
        x="Total Cost",
        y="Department",
        orientation="h",
        text="Total Cost",
    )
    fig.update_traces(
        marker_color=BLACK,
        texttemplate="$%{text:.4f}",
        textposition="outside",
    )
    fig.update_xaxes(gridcolor=BORDER_GREY, rangemode="tozero")
    fig.update_yaxes(showgrid=False)
    return plot_layout(fig, "Total AI Execution Cost by Department")


def render_retention_dashboard(retention):
    metadata = retention["metadata"]
    summary = retention["summary"]
    reference_label = metadata["reference_month_label"] or "Not available"
    st.markdown(
        f'<div class="section-title">Monthly retention reference: {reference_label}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Selected reporting period: {metadata['selected_start']:%b %d, %Y} to "
        f"{metadata['selected_end']:%b %d, %Y}. The reference month is the latest "
        "complete calendar month fully contained in that range."
    )
    st.caption(
        "Active users are distinct users with at least one workflow attempt. Retention "
        "uses all agents and execution statuses; department and therapeutic-area "
        "filters select users from the user master and do not change global acquisition "
        "dates. Successful completion is a workflow outcome, not proof of realized "
        "productivity or business value."
    )

    median_days = summary["median_days_to_first_success"]
    retention_kpis = [
        (
            "Monthly active workflow users",
            format_count(summary["monthly_active_workflow_users"]),
            "Distinct users with at least one attempted workflow in the reference month.",
        ),
        (
            "New users",
            format_count(summary["new_users"]),
            "Users whose first observed workflow month is the reference month.",
        ),
        (
            "Returning users",
            format_count(summary["returning_users"]),
            "Retained users plus reactivated users in the reference month.",
        ),
        (
            "Retained users",
            format_count(summary["retained_users"]),
            "Users active in both the reference month and the preceding calendar month.",
        ),
        (
            "Newly inactive users",
            format_count(summary["newly_inactive_users"]),
            "Users active in the preceding month but not the reference month.",
        ),
        (
            "Reactivated users",
            format_count(summary["reactivated_users"]),
            "Users active in the reference month, absent in the previous month, and active before it.",
        ),
        (
            "Monthly retention rate",
            format_percentage(summary["monthly_retention_rate"]),
            "Retained users divided by previous-month active users; N/A for incomplete comparisons or zero denominators.",
        ),
        (
            "Monthly inactivity rate",
            format_percentage(summary["monthly_inactivity_rate"]),
            "Newly inactive users divided by previous-month active users; N/A for incomplete comparisons or zero denominators.",
        ),
        (
            "Repeat usage rate",
            format_percentage(summary["repeat_usage_rate"]),
            f"{summary['repeat_users']:,} of {summary['period_active_users']:,} users active on at least two distinct days in the selected reporting period.",
        ),
        (
            "Median registration-to-success time",
            f"{median_days:,.1f} days" if median_days is not None else "N/A",
            f"Median across {summary['users_with_first_success']:,} users with a successful workflow by the reference month end.",
        ),
    ]
    with st.grid(5, min_column_width=190, gap="small"):
        for label, value, help_text in retention_kpis:
            st.metric(label, value, help=help_text)

    if metadata["comparison_complete"]:
        st.caption(
            "Reference and prior months are fully observed. Retention and inactivity "
            "rates use the same previous-month active-user denominator."
        )
    elif metadata["reference_month"] is not None:
        st.warning(
            "The reference month is complete, but the prior comparison month is "
            "incomplete. User counts are shown; monthly rates are N/A."
        )
    else:
        st.warning(
            "No fully observed calendar month falls within the selected reporting "
            "period. Monthly reference KPIs are N/A."
        )

    st.markdown(
        '<div class="section-title">Monthly user movement</div>',
        unsafe_allow_html=True,
    )
    monthly = retention["monthly_metrics"]
    chart_left, chart_right = st.columns(2)
    with chart_left:
        if not monthly.empty:
            movement = monthly.copy()
            movement["Month Display"] = movement.apply(
                lambda row: row["Month Label"]
                if row["Month Complete"]
                else f"{row['Month Label']} *",
                axis=1,
            )
            movement_long = movement.melt(
                id_vars=["Month Display", "Month Complete"],
                value_vars=["New Users", "Retained Users", "Reactivated Users"],
                var_name="User Movement",
                value_name="Users",
            )
            movement_fig = px.bar(
                movement_long,
                x="Month Display",
                y="Users",
                color="User Movement",
                barmode="stack",
                color_discrete_map={
                    "New Users": J_AND_J_RED,
                    "Retained Users": DARK_GREY,
                    "Reactivated Users": BLACK,
                },
                hover_data={"Month Complete": True, "Users": True},
            )
            movement_fig.update_yaxes(
                title="Distinct workflow users", rangemode="tozero"
            )
            movement_fig.update_layout(
                legend={"orientation": "h", "y": -0.22}
            )
            render_plotly_chart(
                plot_layout(
                    movement_fig,
                    "New, retained, and reactivated workflow users",
                ),
                key="retention_monthly_user_movements",
            )
        else:
            render_plotly_chart(
                empty_chart("No monthly user activity is available"),
                key="retention_monthly_user_movements",
            )

    with chart_right:
        complete_comparisons = monthly[
            monthly["Monthly Retention Rate (%)"].notna()
        ].copy()
        if not complete_comparisons.empty:
            trend_fig = go.Figure()
            trend_fig.add_scatter(
                name="Retention rate",
                x=complete_comparisons["Month Label"],
                y=complete_comparisons["Monthly Retention Rate (%)"],
                mode="lines+markers",
                line={"color": J_AND_J_RED},
            )
            trend_fig.add_scatter(
                name="Inactivity rate",
                x=complete_comparisons["Month Label"],
                y=complete_comparisons["Monthly Inactivity Rate (%)"],
                mode="lines+markers",
                line={"color": BLACK},
            )
            trend_fig.update_yaxes(
                title="Rate", range=[0, 100], ticksuffix="%", gridcolor=BORDER_GREY
            )
            trend_fig.update_layout(
                legend={"orientation": "h", "y": -0.22}
            )
            render_plotly_chart(
                plot_layout(trend_fig, "Monthly retention and inactivity rates"),
                key="retention_rate_trends",
            )
        else:
            render_plotly_chart(
                empty_chart("No complete month-to-month comparison is available"),
                key="retention_rate_trends",
            )

    st.caption(
        "* Partial month or selected-period boundary. Its counts reflect observed "
        "activity only and are not finalized month-over-month rates."
    )

    st.markdown(
        '<div class="section-title">Acquisition cohort retention</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        metadata["cohort_assignment_note"]
        + " "
        + metadata["observation_limitation"]
        + " Cohort history includes activity before the selected period start and "
        "continues only through the selected end date."
    )
    if metadata["first_observation_month_partial"]:
        st.caption(
            f"The earliest observed cohort month ({metadata['first_observation_month']}) "
            "is partial; users whose first-ever activity predates the source data may "
            "appear in a later cohort."
        )
    cohort_sizes = retention["cohort_sizes"]
    cohort_matrix = retention["cohort_matrix"]
    heatmap_fig = None
    if not cohort_matrix.empty:
        cohort_labels = cohort_sizes["Cohort Label"].tolist()
        offsets = sorted(cohort_matrix["Month Offset"].unique())
        month_labels = [f"Month {offset}" for offset in offsets]
        retention_values = cohort_matrix.pivot(
            index="Cohort Label",
            columns="Month Offset",
            values="Retention Rate (%)",
        ).reindex(index=cohort_labels, columns=offsets)
        status_values = cohort_matrix.pivot(
            index="Cohort Label",
            columns="Month Offset",
            values="Cell Status",
        ).reindex(index=cohort_labels, columns=offsets)
        retained_values = cohort_matrix.pivot(
            index="Cohort Label",
            columns="Month Offset",
            values="Retained Users",
        ).reindex(index=cohort_labels, columns=offsets)
        size_values = cohort_matrix.pivot(
            index="Cohort Label",
            columns="Month Offset",
            values="Cohort Size",
        ).reindex(index=cohort_labels, columns=offsets)
        z_values = retention_values.to_numpy(dtype=float, na_value=float("nan"))
        cell_text = []
        customdata = []
        incomplete_x, incomplete_y, future_x, future_y = [], [], [], []
        for row_index, cohort_label in enumerate(cohort_labels):
            text_row = []
            custom_row = []
            for col_index, offset in enumerate(offsets):
                status = status_values.iloc[row_index, col_index]
                rate = retention_values.iloc[row_index, col_index]
                retained_count = retained_values.iloc[row_index, col_index]
                size = size_values.iloc[row_index, col_index]
                if status == "incomplete":
                    incomplete_x.append(month_labels[col_index])
                    incomplete_y.append(cohort_label)
                    text_row.append("")
                elif status == "future":
                    future_x.append(month_labels[col_index])
                    future_y.append(cohort_label)
                    text_row.append("")
                else:
                    text_row.append(f"{rate:.1f}%" if pd.notna(rate) else "N/A")
                custom_row.append(
                    [
                        retained_count if pd.notna(retained_count) else "N/A",
                        int(size) if pd.notna(size) else "N/A",
                        f"{rate:.1f}%" if pd.notna(rate) else "N/A",
                        status,
                    ]
                )
            cell_text.append(text_row)
            customdata.append(custom_row)

        heatmap_fig = go.Figure(
            go.Heatmap(
                x=month_labels,
                y=cohort_labels,
                z=z_values,
                text=cell_text,
                texttemplate="%{text}",
                customdata=customdata,
                colorscale=[[0, WHITE], [1, J_AND_J_RED]],
                zmin=0,
                zmax=100,
                colorbar={"title": "Retention", "ticksuffix": "%"},
                hovertemplate=(
                    "<b>%{y}</b><br>%{x}<br>Retained users: %{customdata[0]}"
                    "<br>Cohort size: %{customdata[1]}"
                    "<br>Retention: %{customdata[2]}"
                    "<br>Cell: %{customdata[3]}<extra></extra>"
                ),
            )
        )
        if incomplete_x:
            heatmap_fig.add_scatter(
                x=incomplete_x,
                y=incomplete_y,
                text=["Partial"] * len(incomplete_x),
                mode="text",
                textfont={"color": DARK_GREY, "size": 10},
                hoverinfo="skip",
                showlegend=False,
            )
        if future_x:
            heatmap_fig.add_scatter(
                x=future_x,
                y=future_y,
                text=["Future"] * len(future_x),
                mode="text",
                textfont={"color": MID_GREY, "size": 10},
                hoverinfo="skip",
                showlegend=False,
            )
        heatmap_fig.update_yaxes(autorange="reversed")
        heatmap_fig.update_layout(
            xaxis={"title": "Months since first observed workflow", "side": "bottom"},
            yaxis={"title": "Acquisition cohort (original size)"},
        )
    else:
        heatmap_fig = empty_chart("No workflow acquisition cohorts match these filters")
        heatmap_fig.update_layout(title="Cohort retention heatmap")
    render_plotly_chart(
        plot_layout(
            heatmap_fig,
            "Cohort retention heatmap",
            height=max(390, 58 * len(cohort_sizes) + 145),
        ),
        key="retention_cohort_heatmap",
    )
    st.caption(
        "Cells show distinct retained users divided by the original filtered cohort "
        "size. Month 0 is 100% by cohort definition. Partial and Future cells are "
        "not zero-retention observations; a displayed 0.0% is a complete observed month."
    )

    chart_left, chart_right = st.columns(2)
    with chart_left:
        cohort_curves = retention["cohort_curves"]
        if not cohort_curves.empty:
            curve_fig = go.Figure()
            palette = [J_AND_J_RED, BLACK, DARK_GREY, MID_GREY]
            for index, (cohort_label, cohort_data) in enumerate(
                cohort_curves.groupby("Cohort Label", sort=False)
            ):
                curve_fig.add_scatter(
                    name=cohort_label,
                    x=cohort_data["Month Offset"],
                    y=cohort_data["Retention Rate (%)"],
                    mode="lines+markers",
                    line={"color": palette[index % len(palette)]},
                    customdata=cohort_data[["Retained Users", "Cohort Size"]],
                    hovertemplate=(
                        "%{fullData.name}<br>Month %{x}"
                        "<br>Retention: %{y:.1f}%"
                        "<br>Retained: %{customdata[0]} of %{customdata[1]}"
                        "<extra></extra>"
                    ),
                )
            curve_fig.update_yaxes(
                title="Retained users", range=[0, 100], ticksuffix="%"
            )
            curve_fig.update_xaxes(title="Months since acquisition")
            curve_fig.update_layout(
                legend={"orientation": "h", "y": -0.25}
            )
            render_plotly_chart(
                plot_layout(curve_fig, "Cohort retention curves"),
                key="retention_cohort_curves",
            )
        else:
            render_plotly_chart(
                empty_chart("No observed cohort retention curves are available"),
                key="retention_cohort_curves",
            )

    def render_category_retention(frame, category, chart_key):
        rates = pd.to_numeric(frame["Retention Rate (%)"], errors="coerce")
        if frame.empty or not rates.notna().any():
            render_plotly_chart(
                empty_chart(
                    "Retention is N/A because the comparison month is incomplete "
                    "or has no previous-month active users"
                ),
                key=chart_key,
            )
            return
        chart_data = frame.copy()
        chart_data["Retention Rate (%)"] = rates
        chart_data["Category Label"] = chart_data.apply(
            lambda row: (
                f"{row[category]} (n={int(row['Previous-Month Active Users'])})"
                + (" *" if row["Previous-Month Active Users"] < 10 else "")
            ),
            axis=1,
        )
        chart_fig = px.bar(
            chart_data,
            x="Retention Rate (%)",
            y="Category Label",
            orientation="h",
            text="Retention Rate (%)",
            hover_data={
                "Registered Users": True,
                "Previous-Month Active Users": True,
                "Retained Users": True,
                "Retention Rate (%)": ":.1f",
            },
            color_discrete_sequence=[J_AND_J_RED],
        )
        chart_fig.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside",
            cliponaxis=False,
        )
        chart_fig.update_xaxes(
            title="Monthly retention rate",
            range=[0, 100],
            ticksuffix="%",
            gridcolor=BORDER_GREY,
        )
        chart_fig.update_yaxes(showgrid=False)
        render_plotly_chart(
            plot_layout(chart_fig, f"Retention by {category.lower()}", height=440),
            key=chart_key,
        )

    with chart_right:
        render_category_retention(
            retention["retention_by_department"],
            "Department",
            "retention_by_department",
        )

    st.caption(
        "Category charts show the reference-month retention rate and registered-user "
        "population. Labels show previous-month active sample size; * marks fewer than "
        "10 previous-month active users and should be interpreted cautiously."
    )
    render_category_retention(
        retention["retention_by_therapeutic_area"],
        "Therapeutic Area",
        "retention_by_therapeutic_area",
    )

    time_to_success = retention["time_to_success"]
    if not time_to_success.empty:
        time_fig = px.histogram(
            time_to_success,
            x="Days to First Successful Workflow",
            nbins=15,
            color_discrete_sequence=[J_AND_J_RED],
        )
        time_fig.update_xaxes(title="Calendar days from registration to first success")
        time_fig.update_yaxes(title="Users", rangemode="tozero")
        median = summary["median_days_to_first_success"]
        if median is not None:
            time_fig.add_vline(
                x=median,
                line_color=BLACK,
                line_dash="dash",
            )
        time_fig.update_layout(
            bargap=0.08,
            annotations=[
                {
                    "text": f"n = {len(time_to_success):,}",
                    "xref": "paper",
                    "yref": "paper",
                    "x": 1,
                    "y": 1.12,
                    "showarrow": False,
                    "xanchor": "right",
                }
            ],
        )
        st.caption(
            f"Dashed line marks the median among {len(time_to_success):,} users "
            f"({median:.1f} days)."
        )
    else:
        time_fig = empty_chart(
            "No registration-to-success durations are available for this reference month"
        )
    render_plotly_chart(
        plot_layout(time_fig, "Time from registration to first successful workflow"),
        key="retention_time_to_success",
    )

    st.markdown(
        '<div class="section-title">Calculated business observations</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "These deterministic rule-based observations describe the data only. They do "
        "not establish causes or predict outcomes."
    )
    st.caption(
        "Cohort comparisons use the largest common observed age, exclude the partial "
        "first cohort, and require at least 10 users per cohort. Department "
        "opportunities require at least 10 registered users, adoption at or above the "
        "department median, and repeat usage below the selected population rate."
    )
    for insight in retention["insights"]:
        with st.container(border=True):
            st.markdown(f"**{insight['title']}**")
            st.write(insight["text"])

    with st.expander(
        "User lifecycle details and CSV export",
        expanded=False,
        key="retention_lifecycle_expander",
    ):
        lifecycle = retention["lifecycle"]
        st.caption(
            "The table is filtered by department and therapeutic area using the user "
            "master, and includes users registered by the selected end date. Activity "
            "totals use all observed workflow history through that end date, not just "
            "the selected period. Agent and status filters do not affect this table."
        )
        st.dataframe(
            lifecycle,
            width="stretch",
            hide_index=True,
            alt="Filtered synthetic user lifecycle dates, activity counts, and classifications",
        )
        st.download_button(
            "Download filtered lifecycle CSV",
            data=lifecycle.to_csv(index=False).encode("utf-8-sig"),
            file_name="user_lifecycle_retention.csv",
            mime="text/csv",
            width="stretch",
            key="retention_lifecycle_download",
        )


(
    tab_overview,
    tab_adoption,
    tab_retention,
    tab_performance,
    tab_value,
    tab_ai_insights,
    tab_ask_ai,
    tab_leadership_reports,
) = st.tabs(
    [
        "Executive Overview",
        "Adoption & Usage",
        "Retention & Cohorts",
        "Performance & Reliability",
        "Cost & Business Value",
        "AI Executive Insights",
        "Ask AI",
        "Leadership Reports",
    ],
    key="dashboard_tabs_v43",
)

with tab_overview:
    st.markdown('<div class="section-title">Executive KPI Summary</div>', unsafe_allow_html=True)
    render_kpis()
    st.markdown(
        '<div class="assumption-box">'
        "<strong>Hours saved assumption:</strong> successful executions only; "
        "estimated manual effort minus human review time, clipped at zero per execution, "
        "then divided by 60."
        "</div>",
        unsafe_allow_html=True,
    )

    chart_left, chart_right = st.columns(2)
    with chart_left:
        render_empty_or_chart(build_monthly_chart(), key="overview_monthly_executions")
    with chart_right:
        render_empty_or_chart(build_status_chart(), key="overview_execution_status")

with tab_adoption:
    adoption_start = date_range[0] if isinstance(date_range, tuple) and date_range else minimum_date
    adoption_end = (
        date_range[1]
        if isinstance(date_range, tuple) and len(date_range) == 2
        else adoption_start
        if isinstance(date_range, tuple) and len(date_range) == 1
        else maximum_date
    )
    adoption = calculate_adoption_analytics(
        adoption_data,
        adoption_start,
        adoption_end,
        departments=departments,
        therapeutic_areas=therapeutic_areas,
    )
    adoption_summary = adoption["summary"]

    average_period_executions = adoption_summary[
        "average_executions_per_workflow_user"
    ]
    adoption_kpis = [
        (
            "Total registered users",
            format_count(adoption_summary["registered_users"]),
            "Users registered on or before the selected end date, within the department and therapeutic-area filters.",
        ),
        (
            "Unique logged-in users",
            format_count(adoption_summary["logged_in_users"]),
            "Distinct registered users with at least one login on or before the selected end date.",
        ),
        (
            "Unique workflow users",
            format_count(adoption_summary["workflow_users"]),
            "Distinct registered users with at least one workflow execution on or before the selected end date, regardless of execution status or agent filter.",
        ),
        (
            "Users with successful executions",
            format_count(adoption_summary["successful_workflow_users"]),
            "Distinct registered users with at least one successful workflow execution on or before the selected end date.",
        ),
        (
            "Login penetration",
            format_percentage(adoption_summary["login_penetration_pct"]),
            "Unique logged-in users divided by registered users as of the selected end date.",
        ),
        (
            "Workflow adoption",
            format_percentage(adoption_summary["workflow_adoption_pct"]),
            "Unique workflow users divided by registered users as of the selected end date.",
        ),
        (
            "Login-to-execution conversion",
            format_percentage(
                adoption_summary["login_to_execution_conversion_pct"]
            ),
            "Logged-in users who have executed a workflow divided by all logged-in users, both measured through the selected end date.",
        ),
        (
            "Average executions per workflow user (period)",
            (
                f"{average_period_executions:,.2f}"
                if average_period_executions is not None
                else "N/A"
            ),
            "Workflow execution records during the selected reporting period divided by distinct workflow users during that period.",
        ),
    ]
    for metric_start in range(0, len(adoption_kpis), 4):
        metric_row = adoption_kpis[metric_start : metric_start + 4]
        for column, (label, value, help_text) in zip(st.columns(4), metric_row):
            with column:
                st.metric(label, value, help=help_text)

    st.caption(
        "Adoption counts are cumulative through the selected end date; the average "
        "execution and engagement trends use activity within the selected period. "
        "Department and therapeutic-area filters apply. Execution-status and AI-agent "
        "filters do not reduce registered-user or adoption counts."
    )

    st.markdown(
        '<div class="section-title">Adoption funnel</div>',
        unsafe_allow_html=True,
    )
    funnel_data = adoption["funnel"]
    funnel_notes = []
    for index, row in funnel_data.iterrows():
        if index == 0:
            drop_off = row["Drop-off to next stage"]
            funnel_notes.append(
                f"Baseline cohort; {int(drop_off):,} drop-off next"
                if pd.notna(drop_off)
                else "Baseline cohort"
            )
        else:
            conversion = row["Conversion from previous (%)"]
            drop_off = row["Drop-off to next stage"]
            note = (
                f"{conversion:.1f}% from previous stage"
                if pd.notna(conversion)
                else "No users in previous stage"
            )
            if pd.notna(drop_off):
                note += f"; {int(drop_off):,} drop-off next"
            funnel_notes.append(note)
    funnel_customdata = funnel_data[
        ["Conversion from previous (%)", "Drop-off to next stage"]
    ].to_numpy()
    funnel_fig = go.Figure(
        go.Funnel(
            y=funnel_data["Stage"],
            x=funnel_data["Users"],
            text=funnel_notes,
            texttemplate="%{x:,}<br>%{text}",
            textposition="inside",
            customdata=funnel_customdata,
            marker={
                "color": [
                    J_AND_J_RED,
                    DARK_GREY,
                    MID_GREY,
                    BLACK,
                ]
            },
            hovertemplate=(
                "<b>%{y}</b><br>Users: %{x:,}"
                "<br>Conversion from previous: %{customdata[0]:.1f}%"
                "<br>Drop-off to next: %{customdata[1]:,.0f}"
                "<extra></extra>"
            ),
        )
    )
    funnel_fig.update_layout(showlegend=False)
    render_plotly_chart(
        plot_layout(
            funnel_fig,
            "Registered users to successful workflow users",
            height=440,
        ),
        key="adoption_v42_funnel",
    )

    st.markdown(
        '<div class="section-title">Engagement as of selected end date</div>',
        unsafe_allow_html=True,
    )
    engagement_kpis = [
        (
            "DAU",
            format_count(adoption_summary["dau"]),
            "Distinct workflow users active on the selected end date.",
        ),
        (
            "WAU",
            format_count(adoption_summary["wau"]),
            "Distinct workflow users active during the inclusive seven-day window ending on the selected end date.",
        ),
        (
            "MAU",
            format_count(adoption_summary["mau"]),
            "Distinct workflow users active during the inclusive 30-day window ending on the selected end date.",
        ),
        (
            "DAU / MAU",
            format_percentage(adoption_summary["dau_mau_pct"]),
            "DAU divided by MAU; a simple measure of how often monthly active users return.",
        ),
        (
            "WAU / MAU",
            format_percentage(adoption_summary["wau_mau_pct"]),
            "WAU divided by MAU, using the same selected end date.",
        ),
    ]
    for column, (label, value, help_text) in zip(st.columns(5), engagement_kpis):
        with column:
            st.metric(label, value, help=help_text)

    registration_growth = adoption["registration_growth"]
    registration_fig = go.Figure()
    registration_fig.add_bar(
        name="New registrations",
        x=registration_growth["Month"],
        y=registration_growth["New Registrations"],
        marker_color=J_AND_J_RED,
    )
    registration_fig.add_scatter(
        name="Cumulative registered users",
        x=registration_growth["Month"],
        y=registration_growth["Cumulative Registered Users"],
        yaxis="y2",
        mode="lines+markers",
        line={"color": BLACK},
    )
    registration_fig.update_layout(
        yaxis={"title": "New registrations", "gridcolor": BORDER_GREY},
        yaxis2={
            "title": "Cumulative registered users",
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
        },
        legend={"orientation": "h", "y": -0.2},
    )
    chart_left, chart_right = st.columns(2)
    with chart_left:
        render_plotly_chart(
            plot_layout(registration_fig, "Monthly registration growth"),
            key="adoption_v42_registration_growth",
        )
    with chart_right:
        monthly_activity = adoption["monthly_activity"]
        monthly_activity_fig = go.Figure()
        monthly_activity_fig.add_scatter(
            name="Login users",
            x=monthly_activity["Month"],
            y=monthly_activity["Login Users"],
            mode="lines+markers",
            line={"color": J_AND_J_RED},
        )
        monthly_activity_fig.add_scatter(
            name="Workflow users",
            x=monthly_activity["Month"],
            y=monthly_activity["Workflow Users"],
            mode="lines+markers",
            line={"color": BLACK},
        )
        monthly_activity_fig.update_yaxes(
            title="Distinct users", gridcolor=BORDER_GREY, rangemode="tozero"
        )
        monthly_activity_fig.update_layout(
            legend={"orientation": "h", "y": -0.2}
        )
        render_plotly_chart(
            plot_layout(
                monthly_activity_fig,
                "Monthly login users versus workflow users",
            ),
            key="adoption_v42_monthly_users",
        )

    engagement = adoption["engagement"]
    chart_left, chart_right = st.columns(2)
    with chart_left:
        dau_fig = px.line(
            engagement,
            x="Date",
            y="DAU",
            markers=True,
            color_discrete_sequence=[J_AND_J_RED],
        )
        dau_fig.update_xaxes(gridcolor=BORDER_GREY)
        dau_fig.update_yaxes(title="Distinct workflow users", rangemode="tozero")
        render_plotly_chart(
            plot_layout(dau_fig, "Daily active workflow users"),
            key="adoption_v42_dau_trend",
        )
    with chart_right:
        rolling_fig = go.Figure()
        rolling_fig.add_scatter(
            name="WAU (7-day window)",
            x=engagement["Date"],
            y=engagement["WAU"],
            mode="lines",
            line={"color": J_AND_J_RED},
        )
        rolling_fig.add_scatter(
            name="MAU (30-day window)",
            x=engagement["Date"],
            y=engagement["MAU"],
            mode="lines",
            line={"color": BLACK},
        )
        rolling_fig.update_yaxes(
            title="Distinct workflow users", gridcolor=BORDER_GREY, rangemode="tozero"
        )
        rolling_fig.update_layout(
            legend={"orientation": "h", "y": -0.2}
        )
        render_plotly_chart(
            plot_layout(rolling_fig, "Rolling weekly and monthly active users"),
            key="adoption_v42_rolling_active_users",
        )

    for category, data_key, chart_key, title in (
        (
            "Department",
            "department_adoption",
            "adoption_v42_department_adoption",
            "Adoption percentage by department",
        ),
        (
            "Therapeutic Area",
            "therapeutic_area_adoption",
            "adoption_v42_therapeutic_area_adoption",
            "Adoption percentage by therapeutic area",
        ),
    ):
        category_data = adoption[data_key].melt(
            id_vars=[category, "Registered Users"],
            value_vars=["Login Penetration (%)", "Workflow Adoption (%)"],
            var_name="Measure",
            value_name="Adoption (%)",
        )
        category_fig = px.bar(
            category_data,
            x="Adoption (%)",
            y=category,
            color="Measure",
            barmode="group",
            orientation="h",
            color_discrete_map={
                "Login Penetration (%)": J_AND_J_RED,
                "Workflow Adoption (%)": BLACK,
            },
            hover_data={"Registered Users": True, "Adoption (%)": ":.1f"},
        )
        category_fig.update_xaxes(
            title="Registered users adopted (%)",
            range=[0, 100],
            gridcolor=BORDER_GREY,
        )
        category_fig.update_yaxes(showgrid=False)
        render_plotly_chart(
            plot_layout(category_fig, title, height=440),
            key=chart_key,
        )

    frequency_fig = px.bar(
        adoption["engagement_frequency"],
        x="Frequency",
        y="Users",
        text="Users",
        color_discrete_sequence=[J_AND_J_RED],
    )
    frequency_fig.update_traces(textposition="outside", cliponaxis=False)
    frequency_fig.update_yaxes(title="Registered users", rangemode="tozero")
    render_plotly_chart(
        plot_layout(
            frequency_fig,
            "Workflow engagement frequency during the selected period",
        ),
        key="adoption_v42_engagement_frequency",
    )

    with st.expander("Identify adoption opportunities", expanded=False):
        opportunity_tabs = st.tabs(
            [
                f"Never logged in ({len(adoption['never_logged_in'])})",
                f"Logged in, no workflow ({len(adoption['logged_in_no_workflow'])})",
                f"Only unsuccessful workflows ({len(adoption['unsuccessful_only'])})",
            ],
            key="adoption_opportunity_tabs",
        )
        with opportunity_tabs[0]:
            st.dataframe(
                adoption["never_logged_in"],
                width="stretch",
                hide_index=True,
                alt="Registered users with no login on or before the selected end date",
            )
        with opportunity_tabs[1]:
            st.dataframe(
                adoption["logged_in_no_workflow"],
                width="stretch",
                hide_index=True,
                alt="Users who logged in but have no workflow execution by the selected end date",
            )
        with opportunity_tabs[2]:
            st.dataframe(
                adoption["unsuccessful_only"],
                width="stretch",
                hide_index=True,
                alt="Users whose workflow attempts were all unsuccessful by the selected end date",
            )

    st.markdown(
        '<div class="section-title">Workflow usage charts</div>',
        unsafe_allow_html=True,
    )
    chart_left, chart_right = st.columns(2)
    with chart_left:
        render_empty_or_chart(build_monthly_chart(), key="adoption_monthly_executions")
    with chart_right:
        render_empty_or_chart(build_agent_chart(), key="adoption_executions_by_agent")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        if row_count:
            area_counts = (
                filtered.groupby("Therapeutic Area", as_index=False)
                .size()
                .rename(columns={"size": "Executions"})
                .sort_values("Executions", ascending=True)
            )
            fig = px.bar(
                area_counts,
                x="Executions",
                y="Therapeutic Area",
                orientation="h",
                text="Executions",
            )
            fig.update_traces(marker_color=DARK_GREY, textposition="outside")
            fig.update_xaxes(gridcolor=BORDER_GREY, rangemode="tozero")
            fig.update_yaxes(showgrid=False)
            render_plotly_chart(
                plot_layout(fig, "Executions by Therapeutic Area"),
                width="stretch",
                key="adoption_executions_by_therapeutic_area",
            )
        else:
            render_plotly_chart(
                empty_chart(),
                width="stretch",
                key="adoption_executions_by_therapeutic_area",
            )

    with chart_right:
        if row_count:
            user_counts = (
                filtered.groupby("User ID", as_index=False)
                .size()
                .rename(columns={"size": "Executions"})
                .sort_values("Executions", ascending=False)
                .head(15)
                .sort_values("Executions", ascending=True)
            )
            fig = px.bar(
                user_counts,
                x="Executions",
                y="User ID",
                orientation="h",
                text="Executions",
            )
            fig.update_traces(marker_color=J_AND_J_RED, textposition="outside")
            fig.update_xaxes(gridcolor=BORDER_GREY, rangemode="tozero")
            fig.update_yaxes(showgrid=False)
            render_plotly_chart(
                plot_layout(fig, "Top 15 Users by Executions"),
                width="stretch",
                key="adoption_top_users",
            )
        else:
            render_plotly_chart(
                empty_chart(),
                width="stretch",
                key="adoption_top_users",
            )

with tab_retention:
    render_retention_dashboard(retention_analysis)

with tab_performance:
    chart_left, chart_right = st.columns(2)
    with chart_left:
        render_empty_or_chart(build_status_chart(), key="performance_execution_status")
    with chart_right:
        if row_count:
            fig = px.histogram(
                filtered,
                x="Execution Time in Seconds",
                nbins=30,
                color_discrete_sequence=[J_AND_J_RED],
            )
            fig.update_xaxes(gridcolor=BORDER_GREY)
            fig.update_yaxes(gridcolor=BORDER_GREY)
            render_plotly_chart(
                plot_layout(fig, "Execution Time Distribution"),
                width="stretch",
                key="performance_execution_time_distribution",
            )
        else:
            render_plotly_chart(
                empty_chart(),
                width="stretch",
                key="performance_execution_time_distribution",
            )

    chart_left, chart_right = st.columns(2)
    with chart_left:
        if row_count:
            satisfaction = (
                filtered.dropna(subset=["User Satisfaction Rating"])
                .groupby("Agent Name", as_index=False)["User Satisfaction Rating"]
                .mean()
                .sort_values("User Satisfaction Rating", ascending=True)
            )
            if satisfaction.empty:
                render_plotly_chart(
                    empty_chart("No satisfaction ratings available"),
                    width="stretch",
                    key="performance_satisfaction_by_agent",
                )
            else:
                fig = px.bar(
                    satisfaction,
                    x="User Satisfaction Rating",
                    y="Agent Name",
                    orientation="h",
                    text="User Satisfaction Rating",
                )
                fig.update_traces(
                    marker_color=BLACK,
                    texttemplate="%{text:.1f}",
                    textposition="outside",
                )
                fig.update_xaxes(
                    range=[0, 5],
                    tick0=0,
                    dtick=1,
                    gridcolor=BORDER_GREY,
                )
                fig.update_yaxes(showgrid=False)
                render_plotly_chart(
                    plot_layout(fig, "Average Satisfaction Rating by AI Agent"),
                    width="stretch",
                    key="performance_satisfaction_by_agent",
                )
        else:
            render_plotly_chart(
                empty_chart(),
                width="stretch",
                key="performance_satisfaction_by_agent",
            )

    with chart_right:
        if row_count:
            agent_time = (
                filtered.groupby("Agent Name", as_index=False)["Execution Time in Seconds"]
                .mean()
                .sort_values("Execution Time in Seconds", ascending=True)
            )
            fig = px.bar(
                agent_time,
                x="Execution Time in Seconds",
                y="Agent Name",
                orientation="h",
                text="Execution Time in Seconds",
            )
            fig.update_traces(
                marker_color=DARK_GREY,
                texttemplate="%{text:.1f}",
                textposition="outside",
            )
            fig.update_xaxes(gridcolor=BORDER_GREY, rangemode="tozero")
            fig.update_yaxes(showgrid=False)
            render_plotly_chart(
                plot_layout(fig, "Average Execution Time by AI Agent"),
                width="stretch",
                key="performance_average_execution_time_by_agent",
            )
        else:
            render_plotly_chart(
                empty_chart(),
                width="stretch",
                key="performance_average_execution_time_by_agent",
            )

with tab_value:
    st.markdown(
        '<div class="section-title">Business Value Simulator</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Adjust the assumptions below to model a selected reporting period and "
        "the current sidebar filters."
    )

    st.session_state.setdefault("business_value_preset", "Base Case")
    st.session_state.setdefault("business_value_applied_preset", "Base Case")
    for key, value in SCENARIO_PRESETS["Base Case"].items():
        st.session_state.setdefault(key, value)

    preset_column, reset_column = st.columns([3, 1])
    with preset_column:
        selected_preset = st.selectbox(
            "Scenario preset",
            options=["Custom", *SCENARIO_PRESETS.keys()],
            help="Presets are illustrative starting points. Adjust any slider to create a custom scenario.",
            key="business_value_preset",
            on_change=apply_scenario_preset,
        )
        if (
            selected_preset in SCENARIO_PRESETS
            and st.session_state.get("business_value_applied_preset") != selected_preset
        ):
            apply_scenario_preset()
    with reset_column:
        st.markdown("<div style='height: 1.8rem'></div>", unsafe_allow_html=True)
        st.button(
            "Reset Assumptions",
            key="reset_scenario_assumptions",
            on_click=reset_scenario_assumptions,
            width="stretch",
        )

    assumption_row_one = st.columns(3)
    with assumption_row_one[0]:
        scenario_hourly_cost = st.slider(
            "Employee hourly cost (USD/hour)",
            min_value=25,
            max_value=250,
            step=5,
            format="$%d",
            help="Estimated fully loaded employee cost per hour.",
            key="scenario_hourly_cost",
            on_change=mark_scenario_custom,
        )
    with assumption_row_one[1]:
        scenario_realization = st.slider(
            "Productivity realization",
            min_value=0,
            max_value=100,
            step=5,
            format="%d%%",
            help="Share of the gross productivity opportunity assumed to be realized.",
            key="scenario_realization",
            on_change=mark_scenario_custom,
        )
    with assumption_row_one[2]:
        scenario_extra_review = st.slider(
            "Additional review effort (% of existing review time)",
            min_value=0,
            max_value=100,
            step=5,
            format="%d%%",
            help="Adds this percentage to existing human review time for successful executions.",
            key="scenario_extra_review",
            on_change=mark_scenario_custom,
        )

    assumption_row_two = st.columns(2)
    with assumption_row_two[0]:
        scenario_ai_cost_multiplier = st.slider(
            "AI execution cost multiplier",
            min_value=0.5,
            max_value=5.0,
            step=0.1,
            format="%.1fx",
            help="Scales the AI execution costs of all filtered attempts, including failed attempts.",
            key="scenario_ai_cost_multiplier",
            on_change=mark_scenario_custom,
        )
    with assumption_row_two[1]:
        scenario_platform_cost = st.slider(
            "Allocated platform operating cost (USD) for this reporting period and selected filters",
            min_value=0,
            max_value=500000,
            step=5000,
            format="$%d",
            help="Enter the platform cost allocated to the same period and scope as the filtered data.",
            key="scenario_platform_cost",
            on_change=mark_scenario_custom,
        )

    st.markdown(
        '<div class="assumption-box">'
        "<strong>Model assumptions:</strong> adjusted review time increases existing "
        "human review time for successful executions. Net hours are estimated manual "
        "effort minus adjusted review time, clipped at zero per execution. Gross productivity value is not the same "
        "as cash savings; realized value applies the realization percentage and is "
        "still an estimate. Allocate platform costs consistently with the reporting "
        "period and the active department, therapeutic area, agent and status filters."
        "</div>",
        unsafe_allow_html=True,
    )

    scenario = calculate_business_value_scenario(
        successful_executions=successful,
        total_ai_cost=total_cost,
        row_count=row_count,
        hourly_cost=scenario_hourly_cost,
        realization_percent=scenario_realization,
        additional_review_percent=scenario_extra_review,
        ai_cost_multiplier=scenario_ai_cost_multiplier,
        platform_cost=scenario_platform_cost,
    )
    scenario_net_hours = scenario["net_hours_saved"]
    scenario_gross_value = scenario["gross_productivity_value_usd"]
    scenario_realized_value = scenario["realized_productivity_value_usd"]
    scenario_adjusted_ai_cost = scenario["adjusted_ai_cost_usd"]
    scenario_total_modeled_cost = scenario["total_modeled_cost_usd"]
    scenario_net_business_value = scenario["net_business_value_usd"]
    scenario_roi = scenario["roi_percent"]
    scenario_break_even_hours = scenario["break_even_hours"]

    with st.grid(4, min_column_width=190, gap="small"):
        st.metric(
            "Estimated net hours saved",
            f"{scenario_net_hours:,.1f}" if scenario_net_hours is not None else "N/A",
            help="Successful executions only: sum of estimated manual effort minus review time increased by the selected review-effort assumption, clipped at zero per execution, divided by 60.",
        )
        st.metric(
            "Gross productivity opportunity",
            format_scenario_currency(scenario_gross_value),
            help="Estimated net hours saved multiplied by employee hourly cost, before applying productivity realization.",
        )
        st.metric(
            "Realized productivity value",
            format_scenario_currency(scenario_realized_value),
            help="Gross productivity opportunity multiplied by the productivity realization percentage. This is not necessarily cash savings.",
        )
        st.metric(
            "Total modeled cost",
            format_scenario_currency(scenario_total_modeled_cost),
            help="Filtered AI execution cost multiplied by its scenario factor, plus allocated platform operating cost.",
        )

    with st.grid(3, min_column_width=190, gap="small"):
        st.metric(
            "Net business value",
            format_scenario_currency(scenario_net_business_value),
            help="Realized productivity value minus total modeled cost. Negative values indicate modeled costs exceed realized productivity value.",
        )
        st.metric(
            "Estimated ROI",
            f"{scenario_roi:,.1f}%" if scenario_roi is not None else "N/A",
            help="Net business value divided by total modeled cost, multiplied by 100. N/A when modeled cost is zero or data is unavailable.",
        )
        st.metric(
            "Break-even hours",
            (
                f"{scenario_break_even_hours:,.1f}"
                if scenario_break_even_hours is not None
                else "N/A"
            ),
            help="Total modeled cost divided by employee hourly cost times the productivity realization fraction. N/A when that denominator is zero.",
        )

    st.markdown(
        '<div class="section-title">Scenario Value Visualizations</div>',
        unsafe_allow_html=True,
    )
    scenario_chart_left, scenario_chart_right = st.columns(2)

    with scenario_chart_left:
        if row_count and scenario_net_business_value is not None:
            unrealized_productivity = (
                scenario_realized_value - scenario_gross_value
            )
            waterfall = go.Figure(
                go.Waterfall(
                    name="Business value",
                    orientation="v",
                    measure=["relative", "relative", "relative", "relative", "total"],
                    x=[
                        "Productivity opportunity",
                        "Unrealized productivity",
                        "AI execution cost",
                        "Platform operating cost",
                        "Net business value",
                    ],
                    y=[
                        scenario_gross_value,
                        unrealized_productivity,
                        -scenario_adjusted_ai_cost,
                        -scenario_platform_cost,
                        scenario_net_business_value,
                    ],
                    texttemplate="$%{y:,.2f}",
                    textposition="outside",
                    cliponaxis=False,
                    connector={"line": {"color": BORDER_GREY}},
                    increasing={"marker": {"color": J_AND_J_RED}},
                    decreasing={"marker": {"color": MID_GREY}},
                    totals={"marker": {"color": BLACK}},
                    hovertemplate="%{x}<br>$%{y:,.2f}<extra></extra>",
                )
            )
            waterfall.update_yaxes(
                title="Modeled value (USD)",
                tickprefix="$",
                tickformat=",.2f",
                gridcolor=BORDER_GREY,
                zeroline=True,
                zerolinecolor=BLACK,
            )
            waterfall.update_xaxes(tickangle=-18)
            render_plotly_chart(
                plot_layout(
                    waterfall,
                    "Business Value Bridge",
                    height=440,
                ),
                width="stretch",
                key="simulator_business_value_waterfall",
            )
        else:
            render_plotly_chart(
                empty_chart("No execution data for the current filters"),
                width="stretch",
                key="simulator_business_value_waterfall",
            )

    with scenario_chart_right:
        if row_count and scenario_total_modeled_cost is not None:
            sensitivity = []
            for realization_percent in range(0, 101, 10):
                realized_value = (
                    scenario_gross_value * realization_percent / 100
                )
                net_value = realized_value - scenario_total_modeled_cost
                roi_ratio = safe_divide(
                    net_value,
                    scenario_total_modeled_cost,
                )
                sensitivity.append(
                    {
                        "Productivity realization": realization_percent,
                        "Estimated ROI": (
                            roi_ratio * 100 if roi_ratio is not None else None
                        ),
                    }
                )
            sensitivity_df = pd.DataFrame(sensitivity)
            if sensitivity_df["Estimated ROI"].notna().any():
                sensitivity_fig = px.line(
                    sensitivity_df,
                    x="Productivity realization",
                    y="Estimated ROI",
                    markers=True,
                )
                sensitivity_fig.update_traces(
                    line_color=J_AND_J_RED,
                    marker_color=J_AND_J_RED,
                    hovertemplate="%{x}% realization<br>%{y:.1f}% ROI<extra></extra>",
                )
                sensitivity_fig.update_xaxes(
                    title="Productivity realization (%)",
                    range=[0, 100],
                    dtick=10,
                    gridcolor=BORDER_GREY,
                )
                sensitivity_fig.update_yaxes(
                    title="Estimated ROI (%)",
                    ticksuffix="%",
                    gridcolor=BORDER_GREY,
                    zeroline=True,
                    zerolinecolor=BLACK,
                )
                render_plotly_chart(
                    plot_layout(
                        sensitivity_fig,
                        "ROI Sensitivity to Productivity Realization",
                        height=440,
                    ),
                    width="stretch",
                    key="simulator_roi_sensitivity",
                )
            else:
                render_plotly_chart(
                    empty_chart("ROI unavailable when total modeled cost is zero"),
                    width="stretch",
                    key="simulator_roi_sensitivity",
                )
        else:
            render_plotly_chart(
                empty_chart("No execution data for the current filters"),
                width="stretch",
                key="simulator_roi_sensitivity",
            )

    agent_value_column, _ = st.columns(2)
    with agent_value_column:
        if row_count and successful_count:
            agent_value_data = successful.copy()
            agent_value_data["Net Saved Minutes"] = net_saved_minutes(
                successful, scenario_extra_review
            )
            agent_productivity = (
                agent_value_data.groupby("Agent Name", as_index=False)[
                    "Net Saved Minutes"
                ]
                .sum()
                .assign(
                    **{
                        "Estimated Productivity Value": lambda group: (
                            group["Net Saved Minutes"]
                            / 60
                            * scenario_hourly_cost
                            * scenario_realization
                            / 100
                        )
                    }
                )
                .drop(columns=["Net Saved Minutes"])
                .sort_values("Estimated Productivity Value", ascending=True)
            )
            agent_value_fig = px.bar(
                agent_productivity,
                x="Estimated Productivity Value",
                y="Agent Name",
                orientation="h",
                text="Estimated Productivity Value",
            )
            agent_value_fig.update_traces(
                marker_color=J_AND_J_RED,
                texttemplate="$%{text:,.2f}",
                textposition="outside",
            )
            agent_value_fig.update_xaxes(
                title="Estimated productivity value (USD)",
                tickprefix="$",
                tickformat=",.2f",
                gridcolor=BORDER_GREY,
                zeroline=True,
                zerolinecolor=BLACK,
            )
            agent_value_fig.update_yaxes(showgrid=False)
            render_plotly_chart(
                plot_layout(
                    agent_value_fig,
                    "Productivity Value by AI Agent Before Shared Platform Costs",
                    height=440,
                ),
                width="stretch",
                key="simulator_productivity_value_by_agent",
            )
            st.caption(
                "Values show realized estimated productivity for successful "
                "executions. They do not subtract direct AI usage costs or shared "
                "platform operating costs, and are not cash savings."
            )
        elif row_count:
            render_plotly_chart(
                empty_chart("No successful executions for the current filters"),
                width="stretch",
                key="simulator_productivity_value_by_agent",
            )
        else:
            render_plotly_chart(
                empty_chart("No execution data for the current filters"),
                width="stretch",
                key="simulator_productivity_value_by_agent",
            )

    chart_left, chart_right = st.columns(2)
    with chart_left:
        render_empty_or_chart(build_department_cost_chart(), key="value_cost_by_department")
    with chart_right:
        if row_count:
            agent_cost = (
                filtered.groupby("Agent Name", as_index=False)["AI Execution Cost in USD"]
                .sum(min_count=1)
                .rename(columns={"AI Execution Cost in USD": "Total Cost"})
                .sort_values("Total Cost", ascending=True)
            )
            fig = px.bar(
                agent_cost,
                x="Total Cost",
                y="Agent Name",
                orientation="h",
                text="Total Cost",
            )
            fig.update_traces(
                marker_color=J_AND_J_RED,
                texttemplate="$%{text:.4f}",
                textposition="outside",
            )
            fig.update_xaxes(gridcolor=BORDER_GREY, rangemode="tozero")
            fig.update_yaxes(showgrid=False)
            render_plotly_chart(
                plot_layout(fig, "Total AI Execution Cost by AI Agent"),
                width="stretch",
                key="value_cost_by_agent",
            )
        else:
            render_plotly_chart(
                empty_chart(),
                width="stretch",
                key="value_cost_by_agent",
            )

    chart_left, chart_right = st.columns(2)
    with chart_left:
        if successful_count:
            savings = (
                successful.assign(
                    **{
                        "Net Saved Minutes": net_saved_minutes(successful)
                    }
                )
                .groupby("Department", as_index=False)["Net Saved Minutes"]
                .sum()
                .assign(**{"Net Saved Hours": lambda x: x["Net Saved Minutes"] / 60})
                .sort_values("Net Saved Hours", ascending=True)
            )
            fig = px.bar(
                savings,
                x="Net Saved Hours",
                y="Department",
                orientation="h",
                text="Net Saved Hours",
            )
            fig.update_traces(
                marker_color=BLACK,
                texttemplate="%{text:.1f}",
                textposition="outside",
            )
            fig.update_xaxes(gridcolor=BORDER_GREY, rangemode="tozero")
            fig.update_yaxes(showgrid=False)
            render_plotly_chart(
                plot_layout(fig, "Estimated Net Human Hours Saved by Department"),
                width="stretch",
                key="value_hours_saved_by_department",
            )
        else:
            render_plotly_chart(
                empty_chart("No successful executions available"),
                width="stretch",
                key="value_hours_saved_by_department",
            )

    with chart_right:
        if row_count:
            cost_distribution = filtered["AI Execution Cost in USD"].dropna()
            if cost_distribution.empty:
                render_plotly_chart(
                    empty_chart("No execution cost values available"),
                    width="stretch",
                    key="value_execution_cost_distribution",
                )
            else:
                fig = px.histogram(
                    cost_distribution,
                    nbins=30,
                    color_discrete_sequence=[DARK_GREY],
                )
                fig.update_xaxes(
                    title="Execution cost (USD)",
                    gridcolor=BORDER_GREY,
                    tickformat="$,.4f",
                )
                fig.update_yaxes(title="Executions", gridcolor=BORDER_GREY)
                render_plotly_chart(
                    plot_layout(fig, "AI Execution Cost Distribution"),
                    width="stretch",
                    key="value_execution_cost_distribution",
                )
        else:
            render_plotly_chart(
                empty_chart(),
                width="stretch",
                key="value_execution_cost_distribution",
            )

with tab_ai_insights:
    if isinstance(date_range, tuple) and len(date_range) == 2:
        insights_start_date, insights_end_date = date_range
    elif isinstance(date_range, tuple) and len(date_range) == 1:
        insights_start_date = insights_end_date = date_range[0]
    else:
        insights_start_date, insights_end_date = minimum_date, maximum_date

    render_ai_executive_insights(
        filters={
            "start_date": insights_start_date,
            "end_date": insights_end_date,
            "departments": departments,
            "therapeutic_areas": therapeutic_areas,
            "agents": agent_names,
            "execution_statuses": execution_statuses,
        },
        scenario_assumptions={
            "hourly_cost_usd": scenario_hourly_cost,
            "productivity_realization_percent": scenario_realization,
            "additional_review_percent": scenario_extra_review,
            "ai_cost_multiplier": scenario_ai_cost_multiplier,
            "platform_cost_usd": scenario_platform_cost,
        },
    )

with tab_ask_ai:
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        ask_ai_start_date, ask_ai_end_date = date_range
    elif isinstance(date_range, (tuple, list)) and len(date_range) == 1:
        ask_ai_start_date = ask_ai_end_date = date_range[0]
    else:
        ask_ai_start_date, ask_ai_end_date = minimum_date, maximum_date

    render_ask_ai_interface(
        dashboard_filters={
            "start_date": ask_ai_start_date,
            "end_date": ask_ai_end_date,
            "departments": departments,
            "therapeutic_areas": therapeutic_areas,
            "agents": agent_names,
            "execution_statuses": execution_statuses,
        }
    )

with tab_leadership_reports:
    render_leadership_reports(
        filters={
            "departments": departments,
            "therapeutic_areas": therapeutic_areas,
            "agents": agent_names,
            "execution_statuses": execution_statuses,
        },
        scenario_assumptions={
            "hourly_cost_usd": scenario_hourly_cost,
            "productivity_realization_percent": scenario_realization,
            "additional_review_percent": scenario_extra_review,
            "ai_cost_multiplier": scenario_ai_cost_multiplier,
            "platform_cost_usd": scenario_platform_cost,
        },
        data_dir=Path(__file__).resolve().parent,
    )


st.markdown('<div class="section-title">Detailed Data</div>', unsafe_allow_html=True)
with st.expander("View filtered dataset", expanded=False):
    st.write(f"Showing {len(filtered):,} of {len(df):,} records.")
    st.dataframe(filtered, width="stretch", hide_index=True, key="filtered_dataset_table")

    csv_download = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered CSV",
        data=csv_download,
        file_name="ai_platform_value_explorer_filtered.csv",
        mime="text/csv",
        width="stretch",
        key="filtered_dataset_download",
    )
