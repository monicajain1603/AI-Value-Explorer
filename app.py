from pathlib import Path
import textwrap

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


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


def safe_divide(numerator: float, denominator: float):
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
except FileNotFoundError:
    st.error("usage_data.csv was not found beside app.py.")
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


SCENARIO_PRESETS = {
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


tab_overview, tab_adoption, tab_performance, tab_value = st.tabs(
    [
        "Executive Overview",
        "Adoption & Usage",
        "Performance & Reliability",
        "Cost & Business Value",
    ]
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

    if row_count:
        scenario_net_hours = net_saved_minutes(
            successful, scenario_extra_review
        ).sum() / 60
        scenario_gross_value = scenario_net_hours * scenario_hourly_cost
        scenario_realized_value = scenario_gross_value * scenario_realization / 100
        scenario_adjusted_ai_cost = total_cost * scenario_ai_cost_multiplier
        scenario_total_modeled_cost = (
            scenario_adjusted_ai_cost + scenario_platform_cost
        )
        scenario_net_business_value = (
            scenario_realized_value - scenario_total_modeled_cost
        )
        scenario_roi_ratio = safe_divide(
            scenario_net_business_value,
            scenario_total_modeled_cost,
        )
        scenario_roi = (
            scenario_roi_ratio * 100 if scenario_roi_ratio is not None else None
        )
        break_even_denominator = (
            scenario_hourly_cost * scenario_realization / 100
        )
        scenario_break_even_hours = safe_divide(
            scenario_total_modeled_cost,
            break_even_denominator,
        )
    else:
        scenario_net_hours = None
        scenario_gross_value = None
        scenario_realized_value = None
        scenario_adjusted_ai_cost = None
        scenario_total_modeled_cost = None
        scenario_net_business_value = None
        scenario_roi = None
        scenario_break_even_hours = None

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
