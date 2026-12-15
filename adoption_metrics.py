from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


USER_COLUMNS = {
    "User ID",
    "Department",
    "Therapeutic Area",
    "Registration Date",
}
LOGIN_COLUMNS = {"User ID", "Login Timestamp"}
EXECUTION_COLUMNS = {
    "Execution ID",
    "User ID",
    "Execution Date",
    "Execution Status",
    "Agent Name",
}


@dataclass(frozen=True)
class AdoptionData:
    users: pd.DataFrame
    login_events: pd.DataFrame
    executions: pd.DataFrame


def load_adoption_data(data_dir: str | Path) -> AdoptionData:
    data_path = Path(data_dir)
    users = pd.read_csv(data_path / "users.csv", dtype={"User ID": "string"})
    login_events = pd.read_csv(
        data_path / "login_events.csv",
        dtype={"Login ID": "string", "User ID": "string", "Session ID": "string"},
    )
    executions = pd.read_csv(
        data_path / "usage_data.csv",
        dtype={"Execution ID": "string", "User ID": "string"},
    )

    for frame, required, file_name in (
        (users, USER_COLUMNS, "users.csv"),
        (login_events, LOGIN_COLUMNS, "login_events.csv"),
        (executions, EXECUTION_COLUMNS, "usage_data.csv"),
    ):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{file_name} is missing columns: {sorted(missing)}")

    users["Registration Date"] = pd.to_datetime(
        users["Registration Date"], errors="coerce"
    )
    login_events["Login Timestamp"] = pd.to_datetime(
        login_events["Login Timestamp"], errors="coerce"
    )
    executions["Execution Date"] = pd.to_datetime(
        executions["Execution Date"], errors="coerce"
    )
    if users["User ID"].isna().any() or users["Registration Date"].isna().any():
        raise ValueError("users.csv contains an invalid user ID or registration date.")
    if login_events["User ID"].isna().any() or login_events[
        "Login Timestamp"
    ].isna().any():
        raise ValueError("login_events.csv contains an invalid user ID or timestamp.")
    if executions["User ID"].isna().any() or executions[
        "Execution Date"
    ].isna().any():
        raise ValueError("usage_data.csv contains an invalid user ID or execution date.")
    if users["User ID"].duplicated().any():
        raise ValueError("users.csv must contain one row per user ID.")

    registered_ids = set(users["User ID"])
    unknown_login_ids = set(login_events["User ID"]) - registered_ids
    unknown_execution_ids = set(executions["User ID"]) - registered_ids
    if unknown_login_ids or unknown_execution_ids:
        raise ValueError(
            "Activity data references users missing from users.csv "
            f"(login IDs: {len(unknown_login_ids)}, "
            f"execution IDs: {len(unknown_execution_ids)})."
        )

    return AdoptionData(users, login_events, executions)


def _percentage(numerator: int | float, denominator: int | float) -> float | None:
    if not denominator:
        return None
    return numerator / denominator * 100


def _as_of(events: pd.DataFrame, date_column: str, end_exclusive: pd.Timestamp):
    return events[events[date_column] < end_exclusive]


def _category_adoption(
    registered_users: pd.DataFrame,
    category: str,
    logged_user_ids: set[str],
    workflow_user_ids: set[str],
    successful_user_ids: set[str],
) -> pd.DataFrame:
    flags = registered_users[["User ID", category]].copy()
    flags["Logged-in Users"] = flags["User ID"].isin(logged_user_ids)
    flags["Workflow Users"] = flags["User ID"].isin(workflow_user_ids)
    flags["Successful Workflow Users"] = flags["User ID"].isin(successful_user_ids)

    result = (
        flags.groupby(category, as_index=False)
        .agg(
            **{
                "Registered Users": ("User ID", "nunique"),
                "Logged-in Users": ("Logged-in Users", "sum"),
                "Workflow Users": ("Workflow Users", "sum"),
                "Successful Workflow Users": (
                    "Successful Workflow Users",
                    "sum",
                ),
            }
        )
        .sort_values(category)
    )
    for count_column, rate_column in (
        ("Logged-in Users", "Login Penetration (%)"),
        ("Workflow Users", "Workflow Adoption (%)"),
        ("Successful Workflow Users", "Successful Workflow Adoption (%)"),
    ):
        result[rate_column] = (
            result[count_column] / result["Registered Users"] * 100
        ).round(2)
    return result.reset_index(drop=True)


def calculate_adoption_analytics(
    data: AdoptionData,
    start_date,
    end_date,
    departments: list[str] | None = None,
    therapeutic_areas: list[str] | None = None,
) -> dict[str, Any]:
    """Build cumulative adoption and selected-period engagement summaries."""
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    if start > end:
        raise ValueError("The selected reporting period starts after it ends.")
    end_exclusive = end + pd.Timedelta(days=1)

    users = data.users
    eligible = users[users["Registration Date"] < end_exclusive].copy()
    if departments:
        eligible = eligible[eligible["Department"].isin(departments)]
    if therapeutic_areas:
        eligible = eligible[eligible["Therapeutic Area"].isin(therapeutic_areas)]
    eligible_ids = set(eligible["User ID"])

    # Aggregate each event source independently before calculating user-level rates.
    login_as_of = _as_of(data.login_events, "Login Timestamp", end_exclusive)
    login_as_of = login_as_of[login_as_of["User ID"].isin(eligible_ids)]
    execution_as_of = _as_of(data.executions, "Execution Date", end_exclusive)
    execution_as_of = execution_as_of[
        execution_as_of["User ID"].isin(eligible_ids)
    ]
    successful_as_of = execution_as_of[
        execution_as_of["Execution Status"].eq("Successful")
    ]

    logged_user_ids = set(login_as_of["User ID"].unique())
    workflow_user_ids = set(execution_as_of["User ID"].unique())
    successful_user_ids = set(successful_as_of["User ID"].unique())
    registered_count = len(eligible_ids)
    logged_count = len(logged_user_ids)
    workflow_count = len(workflow_user_ids)
    successful_count = len(successful_user_ids)

    selected_executions = data.executions[
        data.executions["Execution Date"].between(
            start, end_exclusive, inclusive="left"
        )
        & data.executions["User ID"].isin(eligible_ids)
    ]
    period_execution_counts = selected_executions.groupby("User ID").size()
    period_workflow_users = int(period_execution_counts.size)
    average_executions = (
        float(period_execution_counts.mean()) if period_workflow_users else None
    )

    summary = {
        "registered_users": registered_count,
        "logged_in_users": logged_count,
        "workflow_users": workflow_count,
        "successful_workflow_users": successful_count,
        "login_penetration_pct": _percentage(logged_count, registered_count),
        "workflow_adoption_pct": _percentage(workflow_count, registered_count),
        "login_to_execution_conversion_pct": _percentage(
            len(logged_user_ids & workflow_user_ids), logged_count
        ),
        "average_executions_per_workflow_user": average_executions,
        "period_executions": int(len(selected_executions)),
        "period_workflow_users": period_workflow_users,
    }

    funnel_counts = [
        ("Registered users", registered_count),
        ("Logged-in users", logged_count),
        ("Workflow users", workflow_count),
        ("Successful workflow users", successful_count),
    ]
    funnel_rows = []
    for index, (stage, count) in enumerate(funnel_counts):
        previous_count = funnel_counts[index - 1][1] if index else None
        next_count = (
            funnel_counts[index + 1][1]
            if index < len(funnel_counts) - 1
            else None
        )
        funnel_rows.append(
            {
                "Stage": stage,
                "Users": count,
                "Conversion from previous (%)": (
                    _percentage(count, previous_count) if previous_count else None
                ),
                "Drop-off to next stage": (
                    count - next_count if next_count is not None else None
                ),
            }
        )
    funnel = pd.DataFrame(funnel_rows)

    first_month = start.to_period("M")
    last_month = end.to_period("M")
    months = pd.period_range(first_month, last_month, freq="M")
    period_registrations = eligible[
        eligible["Registration Date"].between(
            start, end_exclusive, inclusive="left"
        )
    ]
    registrations = period_registrations.assign(
        Month=period_registrations["Registration Date"].dt.to_period("M")
    )
    new_registrations = (
        registrations.groupby("Month").size().reindex(months, fill_value=0)
    )
    registered_before_period = int((eligible["Registration Date"] < start).sum())
    registration_growth = pd.DataFrame(
        {
            "Month": months.astype(str),
            "New Registrations": new_registrations.to_numpy(),
            "Cumulative Registered Users": (
                registered_before_period + new_registrations.cumsum()
            ).to_numpy(),
        }
    )

    monthly_logins = login_as_of[
        login_as_of["Login Timestamp"].between(
            start, end_exclusive, inclusive="left"
        )
    ].assign(Month=lambda frame: frame["Login Timestamp"].dt.to_period("M"))
    monthly_executions = selected_executions.assign(
        Month=lambda frame: frame["Execution Date"].dt.to_period("M")
    )
    login_month_counts = (
        monthly_logins.groupby("Month")["User ID"].nunique().reindex(months, fill_value=0)
    )
    workflow_month_counts = (
        monthly_executions.groupby("Month")["User ID"]
        .nunique()
        .reindex(months, fill_value=0)
    )
    monthly_activity = pd.DataFrame(
        {
            "Month": months.astype(str),
            "Login Users": login_month_counts.to_numpy(),
            "Workflow Users": workflow_month_counts.to_numpy(),
        }
    )

    execution_dates = execution_as_of.assign(
        **{"Activity Date": execution_as_of["Execution Date"].dt.normalize()}
    )
    active_users_by_day = (
        execution_dates.groupby("Activity Date")["User ID"].agg(lambda values: set(values))
    )
    calendar_days = pd.date_range(start, end, freq="D")
    engagement_rows = []
    for day in calendar_days:
        daily_users = active_users_by_day.get(day, set())
        weekly_users = set().union(
            *(
                active_users_by_day.get(day - pd.Timedelta(days=offset), set())
                for offset in range(7)
            )
        )
        monthly_users = set().union(
            *(
                active_users_by_day.get(day - pd.Timedelta(days=offset), set())
                for offset in range(30)
            )
        )
        engagement_rows.append(
            {
                "Date": day,
                "DAU": len(daily_users),
                "WAU": len(weekly_users),
                "MAU": len(monthly_users),
            }
        )
    engagement = pd.DataFrame(engagement_rows)
    reference = engagement.iloc[-1] if not engagement.empty else None
    if reference is not None:
        summary.update(
            {
                "dau": int(reference["DAU"]),
                "wau": int(reference["WAU"]),
                "mau": int(reference["MAU"]),
                "dau_mau_pct": _percentage(reference["DAU"], reference["MAU"]),
                "wau_mau_pct": _percentage(reference["WAU"], reference["MAU"]),
            }
        )
    else:
        summary.update(
            {
                "dau": 0,
                "wau": 0,
                "mau": 0,
                "dau_mau_pct": None,
                "wau_mau_pct": None,
            }
        )

    department_adoption = _category_adoption(
        eligible,
        "Department",
        logged_user_ids,
        workflow_user_ids,
        successful_user_ids,
    )
    therapeutic_area_adoption = _category_adoption(
        eligible,
        "Therapeutic Area",
        logged_user_ids,
        workflow_user_ids,
        successful_user_ids,
    )

    engagement_counts = eligible[["User ID"]].copy()
    engagement_counts["Executions"] = (
        engagement_counts["User ID"]
        .map(period_execution_counts)
        .fillna(0)
        .astype(int)
    )
    engagement_counts["Frequency"] = pd.cut(
        engagement_counts["Executions"],
        bins=[-1, 0, 1, 4, 9, float("inf")],
        labels=["No executions", "1", "2-4", "5-9", "10+"],
    )
    frequency_order = ["No executions", "1", "2-4", "5-9", "10+"]
    engagement_frequency = (
        engagement_counts.groupby("Frequency", observed=False)
        .size()
        .reindex(frequency_order, fill_value=0)
        .rename_axis("Frequency")
        .reset_index(name="Users")
    )

    user_details = eligible.copy()
    as_of_execution_counts = execution_as_of.groupby("User ID").size()
    as_of_success_counts = successful_as_of.groupby("User ID").size()
    user_details["Workflow Attempts"] = (
        user_details["User ID"].map(as_of_execution_counts).fillna(0).astype(int)
    )
    user_details["Successful Attempts"] = (
        user_details["User ID"].map(as_of_success_counts).fillna(0).astype(int)
    )
    opportunity_columns = [
        "User ID",
        "Department",
        "Therapeutic Area",
        "Registration Date",
        "User Role",
    ]
    never_logged_in = (
        user_details[~user_details["User ID"].isin(logged_user_ids)]
        .loc[:, opportunity_columns]
        .sort_values("User ID")
        .reset_index(drop=True)
    )
    logged_in_no_workflow = (
        user_details[
            user_details["User ID"].isin(logged_user_ids)
            & ~user_details["User ID"].isin(workflow_user_ids)
        ]
        .loc[:, opportunity_columns]
        .sort_values("User ID")
        .reset_index(drop=True)
    )
    unsuccessful_only = (
        user_details[
            user_details["User ID"].isin(workflow_user_ids)
            & ~user_details["User ID"].isin(successful_user_ids)
        ]
        .loc[:, opportunity_columns + ["Workflow Attempts"]]
        .sort_values("User ID")
        .reset_index(drop=True)
    )

    return {
        "summary": summary,
        "funnel": funnel,
        "registration_growth": registration_growth,
        "monthly_activity": monthly_activity,
        "engagement": engagement,
        "department_adoption": department_adoption,
        "therapeutic_area_adoption": therapeutic_area_adoption,
        "engagement_frequency": engagement_frequency,
        "never_logged_in": never_logged_in,
        "logged_in_no_workflow": logged_in_no_workflow,
        "unsuccessful_only": unsuccessful_only,
    }
