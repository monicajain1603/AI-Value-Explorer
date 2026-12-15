"""Reusable user-retention and acquisition-cohort calculations."""

from __future__ import annotations

from typing import Any

import pandas as pd


USER_COLUMNS = {
    "User ID",
    "Department",
    "Therapeutic Area",
    "Registration Date",
}
EXECUTION_COLUMNS = {"User ID", "Execution Date", "Execution Status"}


def _month_start(month: pd.Period) -> pd.Timestamp:
    return month.start_time.normalize()


def _month_end(month: pd.Period) -> pd.Timestamp:
    return (month + 1).start_time.normalize() - pd.Timedelta(days=1)


def _percent(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator * 100


def _active_sets_by_month(executions: pd.DataFrame) -> dict[pd.Period, set[str]]:
    if executions.empty:
        return {}
    monthly = executions.assign(
        Month=executions["Execution Date"].dt.to_period("M")
    )
    return {
        month: set(group["User ID"])
        for month, group in monthly.groupby("Month", sort=True)
    }


def _month_is_source_complete(
    month: pd.Period,
    observation_start: pd.Timestamp,
    observation_end: pd.Timestamp,
) -> bool:
    return (
        observation_start <= _month_start(month)
        and observation_end >= _month_end(month)
    )


def _month_is_selected_complete(
    month: pd.Period,
    selected_start: pd.Timestamp,
    selected_end: pd.Timestamp,
) -> bool:
    return (
        selected_start <= _month_start(month)
        and selected_end >= _month_end(month)
    )


def _selected_users(
    users: pd.DataFrame,
    departments: list[str] | None,
    therapeutic_areas: list[str] | None,
) -> pd.DataFrame:
    selected = users.copy()
    if departments:
        selected = selected[selected["Department"].isin(departments)]
    if therapeutic_areas:
        selected = selected[selected["Therapeutic Area"].isin(therapeutic_areas)]
    return selected


def _category_retention(
    users: pd.DataFrame,
    category: str,
    previous_active: set[str],
    current_active: set[str],
    comparison_complete: bool,
) -> pd.DataFrame:
    rows = []
    for value, group in users.groupby(category, dropna=False, sort=True):
        user_ids = set(group["User ID"])
        previous_ids = user_ids & previous_active
        retained_ids = previous_ids & current_active
        previous_count = len(previous_ids)
        rows.append(
            {
                category: "Unknown" if pd.isna(value) else value,
                "Registered Users": len(user_ids),
                "Previous-Month Active Users": previous_count,
                "Retained Users": len(retained_ids),
                "Retention Rate (%)": (
                    _percent(len(retained_ids), previous_count)
                    if comparison_complete
                    else None
                ),
            }
        )
    columns = [
        category,
        "Registered Users",
        "Previous-Month Active Users",
        "Retained Users",
        "Retention Rate (%)",
    ]
    return pd.DataFrame(rows, columns=columns)


def _cohort_tables(
    first_activity: pd.Series,
    active_by_month: dict[pd.Period, set[str]],
    end_period: pd.Period,
    observation_start: pd.Timestamp,
    observation_end: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assignments = (
        pd.DataFrame(
            {
                "User ID": first_activity.index,
                "Cohort Month": first_activity.to_numpy(),
            }
        )
        .dropna(subset=["Cohort Month"])
        .sort_values(["Cohort Month", "User ID"])
        .reset_index(drop=True)
    )
    if assignments.empty:
        empty_sizes = pd.DataFrame(
            columns=[
                "Cohort Month",
                "Cohort Label",
                "Cohort Size",
                "Partial Observation Cohort",
            ]
        )
        empty_matrix = pd.DataFrame(
            columns=[
                "Cohort Month",
                "Cohort Label",
                "Month Offset",
                "Month Label",
                "Retained Users",
                "Cohort Size",
                "Retention Rate (%)",
                "Cell Status",
            ]
        )
        return assignments, empty_sizes, empty_matrix, empty_matrix.copy()

    sizes = (
        assignments.groupby("Cohort Month", as_index=False)
        .size()
        .rename(columns={"size": "Cohort Size"})
        .sort_values("Cohort Month")
    )
    earliest_observed_month = observation_start.to_period("M")
    sizes["Cohort Month"] = sizes["Cohort Month"].astype(str)
    sizes["Cohort Label"] = sizes["Cohort Month"].map(
        lambda value: pd.Period(value, freq="M").strftime("%b %Y")
    )
    sizes["Partial Observation Cohort"] = (
        sizes["Cohort Month"].eq(str(earliest_observed_month))
        & (observation_start > _month_start(earliest_observed_month))
    )
    sizes.loc[sizes["Partial Observation Cohort"], "Cohort Label"] += " (partial)"
    sizes["Cohort Label"] += " | n=" + sizes["Cohort Size"].astype(str)

    assignments["Cohort Month"] = assignments["Cohort Month"].astype(str)
    cohort_months = [pd.Period(value, freq="M") for value in sizes["Cohort Month"]]
    max_offset = max((end_period - month).n for month in cohort_months)
    size_by_month = sizes.set_index("Cohort Month")["Cohort Size"].to_dict()
    label_by_month = sizes.set_index("Cohort Month")["Cohort Label"].to_dict()
    cohort_users = {
        str(month): set(assignments.loc[
            assignments["Cohort Month"].eq(str(month)), "User ID"
        ])
        for month in cohort_months
    }

    rows = []
    for cohort_month in cohort_months:
        cohort_key = str(cohort_month)
        members = cohort_users[cohort_key]
        cohort_size = size_by_month[cohort_key]
        for offset in range(max_offset + 1):
            observed_month = cohort_month + offset
            if observed_month > end_period:
                status = "future"
                retained_count = None
                retention = None
            elif offset == 0:
                status = "observed"
                retained_count = cohort_size
                retention = 100.0 if cohort_size else None
            elif not _month_is_source_complete(
                observed_month, observation_start, observation_end
            ):
                status = "incomplete"
                retained_count = None
                retention = None
            else:
                retained_count = len(members & active_by_month.get(observed_month, set()))
                retention = _percent(retained_count, cohort_size)
                status = "observed"
            rows.append(
                {
                    "Cohort Month": cohort_key,
                    "Cohort Label": label_by_month[cohort_key],
                    "Month Offset": offset,
                    "Month Label": f"Month {offset}",
                    "Observed Month": str(observed_month),
                    "Retained Users": retained_count,
                    "Cohort Size": cohort_size,
                    "Retention Rate (%)": retention,
                    "Cell Status": status,
                }
            )
    matrix = pd.DataFrame(rows)
    curves = matrix[matrix["Cell Status"].eq("observed")].copy()
    return assignments, sizes, matrix, curves


def _lifecycle_table(
    users: pd.DataFrame,
    events_as_of_end: pd.DataFrame,
    first_activity: pd.Series,
    first_success: pd.Series,
    reference_month: pd.Period | None,
    active_by_month: dict[pd.Period, set[str]],
    end_period: pd.Period,
    observation_start: pd.Timestamp,
    observation_end: pd.Timestamp,
) -> pd.DataFrame:
    event_user_ids = set(events_as_of_end["User ID"])
    event_summary = (
        events_as_of_end.groupby("User ID")
        .agg(
            **{
                "Most Recent Workflow Date": ("Execution Date", "max"),
                "Total Workflow Executions": ("Execution Date", "size"),
                "Distinct Active Days": ("Execution Date", "nunique"),
            }
        )
    )
    event_month_counts = (
        events_as_of_end.assign(
            _Month=events_as_of_end["Execution Date"].dt.to_period("M")
        )
        .groupby("User ID")["_Month"]
        .nunique()
    )
    event_summary["Distinct Active Months"] = event_month_counts

    lifecycle = users.copy()
    lifecycle["First Observed Workflow Date"] = lifecycle["User ID"].map(
        first_activity.to_dict()
    )
    lifecycle["First Successful Workflow Date"] = lifecycle["User ID"].map(
        first_success.to_dict()
    )
    for column in (
        "Most Recent Workflow Date",
        "Total Workflow Executions",
        "Distinct Active Days",
        "Distinct Active Months",
    ):
        lifecycle[column] = lifecycle["User ID"].map(
            event_summary[column].to_dict()
        )
    lifecycle[
        ["Total Workflow Executions", "Distinct Active Days", "Distinct Active Months"]
    ] = lifecycle[
        ["Total Workflow Executions", "Distinct Active Days", "Distinct Active Months"]
    ].fillna(0).astype(int)

    previous_month = reference_month - 1 if reference_month is not None else None
    previous_active = (
        active_by_month.get(previous_month, set())
        if previous_month is not None
        else set()
    )
    current_active = (
        active_by_month.get(reference_month, set())
        if reference_month is not None
        else set()
    )
    previous_history = set()
    if previous_month is not None:
        for month, active_users in active_by_month.items():
            if month < previous_month:
                previous_history.update(active_users)

    current_month_incomplete = not _month_is_source_complete(
        end_period, observation_start, observation_end
    )
    labels = []
    for user_id in lifecycle["User ID"]:
        first_month = first_activity.get(user_id)
        if pd.notna(first_month):
            first_month = pd.Timestamp(first_month).to_period("M")
        if user_id not in event_user_ids:
            label = "Registered - no workflow yet"
        elif current_month_incomplete and user_id in active_by_month.get(
            end_period, set()
        ):
            label = "Active in incomplete month"
        elif reference_month is None:
            label = "No finalized reference month"
        elif user_id in current_active:
            if first_month == reference_month:
                label = "Newly active"
            elif user_id in previous_active:
                label = "Retained"
            elif user_id in previous_history:
                label = "Reactivated"
            else:
                label = "Active; prior period unavailable"
        elif user_id in previous_active:
            label = "Newly inactive"
        else:
            label = "Inactive"
        labels.append(label)
    lifecycle["Current Lifecycle Classification"] = labels

    return (
        lifecycle.rename(
            columns={
                "User ID": "Fictional User ID",
                "Registration Date": "Registration Date",
            }
        )
        .loc[
            :,
            [
                "Fictional User ID",
                "Department",
                "Therapeutic Area",
                "Registration Date",
                "First Observed Workflow Date",
                "First Successful Workflow Date",
                "Most Recent Workflow Date",
                "Total Workflow Executions",
                "Distinct Active Days",
                "Distinct Active Months",
                "Current Lifecycle Classification",
            ],
        ]
        .sort_values("Fictional User ID")
        .reset_index(drop=True)
    )


def _business_insights(
    users_as_of_end: pd.DataFrame,
    eligible_users: pd.DataFrame,
    summary: dict[str, Any],
    monthly_metrics: pd.DataFrame,
    cohort_matrix: pd.DataFrame,
    cohort_sizes: pd.DataFrame,
    reference_month: pd.Period | None,
    previous_month: pd.Period | None,
    active_by_month: dict[pd.Period, set[str]],
    first_activity_dates: pd.Series,
    selected_period_active_days: pd.DataFrame,
    selected_end: pd.Timestamp,
) -> list[dict[str, str]]:
    insights: list[dict[str, str]] = []
    min_cohort_size = 10

    comparable = cohort_matrix[
        cohort_matrix["Cell Status"].eq("observed")
        & cohort_matrix["Month Offset"].gt(0)
        & cohort_matrix["Retention Rate (%)"].notna()
    ].merge(
        cohort_sizes[["Cohort Month", "Cohort Size", "Partial Observation Cohort"]],
        on="Cohort Month",
        how="left",
        suffixes=("", "_size"),
    )
    comparable = comparable[
        comparable["Cohort Size_size"].ge(min_cohort_size)
        & ~comparable["Partial Observation Cohort"]
    ]
    comparable_ages = (
        comparable.groupby("Month Offset")["Cohort Month"].nunique()
        if not comparable.empty
        else pd.Series(dtype=int)
    )
    eligible_ages = comparable_ages[comparable_ages >= 2]
    if not eligible_ages.empty:
        comparable_age = int(eligible_ages.index.max())
        age_data = comparable[comparable["Month Offset"].eq(comparable_age)]
        strongest = age_data.sort_values(
            ["Retention Rate (%)", "Cohort Month"], ascending=[False, True]
        ).iloc[0]
        weakest = age_data.sort_values(
            ["Retention Rate (%)", "Cohort Month"], ascending=[True, True]
        ).iloc[0]
        insights.append(
            {
                "title": f"Comparable cohort retention at Month {comparable_age}",
                "text": (
                    f"{strongest['Cohort Label']} has the highest observed retention "
                    f"({strongest['Retention Rate (%)']:.1f}%, "
                    f"{int(strongest['Retained Users'])}/{int(strongest['Cohort Size'])} users); "
                    f"{weakest['Cohort Label']} has the lowest "
                    f"({weakest['Retention Rate (%)']:.1f}%, "
                    f"{int(weakest['Retained Users'])}/{int(weakest['Cohort Size'])}). "
                    "Only complete, non-partial cohorts with at least 10 users are compared."
                ),
            }
        )
    else:
        insights.append(
            {
                "title": "Cohort comparison",
                "text": (
                    "There are not yet two complete, non-partial cohorts with at least "
                    "10 users observed at the same age; no strongest/weakest comparison is shown."
                ),
            }
        )

    if summary["repeat_usage_rate"] is not None and not eligible_users.empty:
        user_activity = selected_period_active_days.groupby("User ID")[
            "Active Date"
        ].nunique()
        workflow_users_as_of_end = set(
            first_activity_dates[
                first_activity_dates <= selected_end + pd.Timedelta(days=1)
            ].index
        )
        period_active_ids = set(user_activity.index)
        eligible_users = eligible_users.copy()
        eligible_users["Active Days"] = (
            eligible_users["User ID"].map(user_activity).fillna(0).astype(int)
        )
        eligible_users["Repeated"] = eligible_users["Active Days"] >= 2
        eligible_users["Ever Workflow Users"] = eligible_users["User ID"].isin(
            workflow_users_as_of_end
        )
        eligible_users["Period Active Users"] = eligible_users["User ID"].isin(
            period_active_ids
        )
        overall_repeat_rate = summary["repeat_usage_rate"]
        department_rows = []
        for department, group in eligible_users.groupby(
            "Department", dropna=False, sort=True
        ):
            adoption_denominator = int(group["Ever Workflow Users"].sum())
            repeat_denominator = int(group["Period Active Users"].sum())
            repeated = int(
                (group["Period Active Users"] & group["Repeated"]).sum()
            )
            repeat_rate = _percent(repeated, repeat_denominator)
            adoption_rate = _percent(adoption_denominator, len(group))
            if adoption_rate is not None and repeat_rate is not None:
                department_rows.append(
                    (department, len(group), adoption_rate, repeat_rate)
                )
        if department_rows:
            adoption_median = pd.Series(
                [row[2] for row in department_rows], dtype=float
            ).median()
            opportunities = [
                row
                for row in department_rows
                if row[1] >= min_cohort_size
                and row[2] >= adoption_median
                and row[3] < overall_repeat_rate
            ]
            for department, population, adoption_rate, repeat_rate in opportunities:
                insights.append(
                    {
                        "title": f"High adoption, lower repeat engagement: {department}",
                        "text": (
                            f"Among {population} registered users, workflow adoption is "
                            f"{adoption_rate:.1f}% while repeat usage is {repeat_rate:.1f}% "
                            f"(overall repeat usage: {overall_repeat_rate:.1f}%). "
                            "This is a descriptive opportunity, not a causal finding."
                        ),
                    }
                )
            if not opportunities:
                insights.append(
                    {
                        "title": "Department repeat engagement",
                        "text": (
                            "No department with at least 10 registered users met both "
                            "the relative high-adoption and below-overall-repeat rules."
                        ),
                    }
                )
    else:
        insights.append(
            {
                "title": "Department repeat engagement",
                "text": "Repeat usage is unavailable for the selected reporting period.",
            }
        )

    if reference_month is not None and previous_month is not None:
        newly_inactive = active_by_month.get(previous_month, set()) - active_by_month.get(
            reference_month, set()
        )
        period_row = monthly_metrics[
            monthly_metrics["Month"].eq(str(reference_month))
        ]
        comparison_complete = bool(
            not period_row.empty and period_row.iloc[0]["Comparison Complete"]
        )
        inactive_ids = sorted(newly_inactive)
        if comparison_complete:
            names = ", ".join(inactive_ids[:5])
            suffix = f" Example user IDs: {names}." if names else ""
            insights.append(
                {
                    "title": f"{len(inactive_ids)} users became inactive",
                    "text": (
                        f"These users were active in {previous_month.strftime('%b %Y')} "
                        f"but not in {reference_month.strftime('%b %Y')}.{suffix}"
                    ),
                }
            )
        else:
            insights.append(
                {
                    "title": "Potentially inactive users",
                    "text": (
                        f"{len(inactive_ids)} users were active in "
                        f"{previous_month.strftime('%b %Y')} but not in "
                        f"{reference_month.strftime('%b %Y')}; at least one comparison "
                        "month is incomplete, so this is not a finalized rate."
                    ),
                }
            )
    else:
        insights.append(
            {
                "title": "Potentially inactive users",
                "text": "No finalized reference month is available for this date selection.",
            }
        )

    complete_month_rows = monthly_metrics[
        monthly_metrics["Month Complete"]
    ].sort_values("Month")
    if len(complete_month_rows) >= 2:
        earlier = complete_month_rows.iloc[-2]
        latest = complete_month_rows.iloc[-1]
        change = int(latest["Reactivated Users"]) - int(earlier["Reactivated Users"])
        if change:
            direction = "increased" if change > 0 else "decreased"
            trend_text = (
                f"Reactivated users {direction} by {abs(change)} from "
                f"{earlier['Month Label']} ({int(earlier['Reactivated Users'])}) "
                f"to {latest['Month Label']} ({int(latest['Reactivated Users'])})."
            )
        else:
            trend_text = (
                f"Reactivated users did not change between {earlier['Month Label']} "
                f"and {latest['Month Label']} "
                f"({int(latest['Reactivated Users'])} in each month)."
            )
        insights.append({"title": "Reactivation trend", "text": trend_text})
    else:
        insights.append(
            {
                "title": "Reactivation trend",
                "text": "At least two complete months are needed to describe a reactivation trend.",
            }
        )

    if reference_month is not None:
        reference_end = _month_end(reference_month)
        registered_as_of_reference = users_as_of_end[
            users_as_of_end["Registration Date"].isna()
            | (users_as_of_end["Registration Date"] <= reference_end)
        ]
        acquired = set(
            first_activity_dates[
                first_activity_dates <= reference_end + pd.Timedelta(days=1)
            ].index
        )
        onboarding_ids = sorted(
            set(registered_as_of_reference["User ID"]) - acquired
        )
        sample = ", ".join(onboarding_ids[:5])
        suffix = f" Example user IDs: {sample}." if sample else ""
        insights.append(
            {
                "title": f"{len(onboarding_ids)} registered users have no observed workflow",
                "text": (
                    f"As of {reference_month.strftime('%b %Y')}, these users were "
                    f"registered in the selected master cohort but had no workflow "
                    f"execution recorded by the reference month.{suffix}"
                ),
            }
        )
    else:
        insights.append(
            {
                "title": "Onboarding opportunities",
                "text": "No finalized reference month is available to define the onboarding cohort.",
            }
        )

    return insights


def calculate_retention_analytics(
    users: pd.DataFrame,
    executions: pd.DataFrame,
    start_date,
    end_date,
    departments: list[str] | None = None,
    therapeutic_areas: list[str] | None = None,
) -> dict[str, Any]:
    """Calculate calendar-month retention and cohort metrics from workflow attempts."""
    missing_users = USER_COLUMNS.difference(users.columns)
    missing_executions = EXECUTION_COLUMNS.difference(executions.columns)
    if missing_users:
        raise ValueError(f"users is missing columns: {sorted(missing_users)}")
    if missing_executions:
        raise ValueError(
            f"executions is missing columns: {sorted(missing_executions)}"
        )

    user_data = users.loc[:, sorted(USER_COLUMNS)].copy()
    execution_data = executions.loc[:, sorted(EXECUTION_COLUMNS)].copy()
    user_data["User ID"] = user_data["User ID"].astype("string")
    execution_data["User ID"] = execution_data["User ID"].astype("string")
    user_data["Registration Date"] = pd.to_datetime(
        user_data["Registration Date"], errors="coerce"
    ).dt.normalize()
    execution_data["Execution Date"] = pd.to_datetime(
        execution_data["Execution Date"], errors="coerce"
    )
    if user_data["User ID"].isna().any():
        raise ValueError("users contains a missing User ID.")
    if user_data["User ID"].duplicated().any():
        raise ValueError("users must contain one row per User ID.")

    execution_data = execution_data.dropna(subset=["User ID", "Execution Date"])
    execution_data["Execution Date"] = execution_data["Execution Date"].dt.normalize()
    unknown_ids = set(execution_data["User ID"]) - set(user_data["User ID"])
    if unknown_ids:
        raise ValueError(
            f"executions contains {len(unknown_ids)} User ID value(s) missing from users."
        )

    selected_start = pd.Timestamp(start_date).normalize()
    selected_end = pd.Timestamp(end_date).normalize()
    if selected_start > selected_end:
        raise ValueError("The selected reporting period starts after it ends.")

    selected_users = _selected_users(user_data, departments, therapeutic_areas)
    selected_ids = set(selected_users["User ID"])
    if execution_data.empty:
        return _empty_result(
            selected_users,
            selected_start,
            selected_end,
        )

    observation_start = execution_data["Execution Date"].min().normalize()
    observation_end = execution_data["Execution Date"].max().normalize()
    first_activity_dates = execution_data.groupby("User ID")["Execution Date"].min()
    first_success_dates = (
        execution_data[execution_data["Execution Status"].eq("Successful")]
        .groupby("User ID")["Execution Date"]
        .min()
    )
    all_first_activity = first_activity_dates.dt.to_period("M")
    execution_data = execution_data[
        execution_data["User ID"].isin(selected_ids)
    ].copy()
    events_as_of_end = execution_data[
        execution_data["Execution Date"] < selected_end + pd.Timedelta(days=1)
    ].copy()
    selected_events = execution_data[
        execution_data["Execution Date"].between(
            selected_start,
            selected_end + pd.Timedelta(days=1),
            inclusive="left",
        )
    ].copy()

    all_first_activity = all_first_activity[
        all_first_activity.index.isin(selected_ids)
    ]
    first_activity_dates = first_activity_dates[
        first_activity_dates.index.isin(selected_ids)
    ]
    first_success_dates = first_success_dates[
        first_success_dates.index.isin(selected_ids)
    ]
    active_by_month = _active_sets_by_month(events_as_of_end)

    start_month = selected_start.to_period("M")
    end_month = selected_end.to_period("M")
    selected_months = pd.period_range(start_month, end_month, freq="M")
    reference_month = None
    for month in reversed(selected_months):
        if (
            _month_is_selected_complete(month, selected_start, selected_end)
            and _month_is_source_complete(
                month, observation_start, observation_end
            )
        ):
            reference_month = month
            break
    previous_month = reference_month - 1 if reference_month is not None else None
    reference_complete = reference_month is not None
    previous_complete = (
        previous_month is not None
        and _month_is_source_complete(
            previous_month, observation_start, observation_end
        )
    )
    comparison_complete = bool(reference_complete and previous_complete)

    month_rows = []
    selected_active_by_month = _active_sets_by_month(selected_events)
    for month in selected_months:
        current_active = selected_active_by_month.get(month, set())
        prior_month = month - 1
        prior_active = active_by_month.get(prior_month, set())
        historical_before_prior: set[str] = set()
        for activity_month, activity_users in active_by_month.items():
            if activity_month < prior_month:
                historical_before_prior.update(activity_users)
        new_users = {
            user_id
            for user_id in current_active
            if all_first_activity.get(user_id) == month
        }
        retained_users = current_active & prior_active
        reactivated_users = (
            current_active - prior_active - new_users
        ) & historical_before_prior
        newly_inactive_users = prior_active - current_active

        month_complete = (
            _month_is_selected_complete(month, selected_start, selected_end)
            and _month_is_source_complete(month, observation_start, observation_end)
        )
        prior_source_complete = _month_is_source_complete(
            prior_month, observation_start, observation_end
        )
        month_comparison_complete = bool(month_complete and prior_source_complete)
        previous_count = len(prior_active)
        month_rows.append(
            {
                "Month": str(month),
                "Month Label": month.strftime("%b %Y"),
                "Active Users": len(current_active),
                "New Users": len(new_users),
                "Retained Users": len(retained_users),
                "Reactivated Users": len(reactivated_users),
                "Newly Inactive Users": len(newly_inactive_users),
                "Monthly Retention Rate (%)": (
                    _percent(len(retained_users), previous_count)
                    if month_comparison_complete
                    else None
                ),
                "Monthly Inactivity Rate (%)": (
                    _percent(len(newly_inactive_users), previous_count)
                    if month_comparison_complete
                    else None
                ),
                "Month Complete": month_complete,
                "Comparison Complete": month_comparison_complete,
            }
        )
    monthly_metrics = pd.DataFrame(month_rows)

    if reference_month is None:
        reference_active: set[str] = set()
        prior_active = set()
        new_users = set()
        retained_users = set()
        reactivated_users = set()
        newly_inactive_users = set()
    else:
        reference_active = active_by_month.get(reference_month, set())
        prior_active = active_by_month.get(previous_month, set())
        historical_before_prior: set[str] = set()
        for activity_month, activity_users in active_by_month.items():
            if activity_month < previous_month:
                historical_before_prior.update(activity_users)
        new_users = {
            user_id
            for user_id in reference_active
            if all_first_activity.get(user_id) == reference_month
        }
        retained_users = reference_active & prior_active
        reactivated_users = (
            reference_active - prior_active - new_users
        ) & historical_before_prior
        newly_inactive_users = prior_active - reference_active

    reference_previous_count = len(prior_active)
    summary: dict[str, Any] = {
        "monthly_active_workflow_users": (
            len(reference_active) if reference_month is not None else None
        ),
        "new_users": len(new_users) if reference_month is not None else None,
        "returning_users": (
            len(retained_users | reactivated_users)
            if reference_month is not None
            else None
        ),
        "retained_users": len(retained_users) if reference_month is not None else None,
        "newly_inactive_users": (
            len(newly_inactive_users) if reference_month is not None else None
        ),
        "reactivated_users": (
            len(reactivated_users) if reference_month is not None else None
        ),
        "monthly_retention_rate": (
            _percent(len(retained_users), reference_previous_count)
            if comparison_complete
            else None
        ),
        "monthly_inactivity_rate": (
            _percent(len(newly_inactive_users), reference_previous_count)
            if comparison_complete
            else None
        ),
        "reference_comparison_complete": comparison_complete,
    }

    selected_period_activity = selected_events.assign(
        **{"Active Date": selected_events["Execution Date"].dt.normalize()}
    )
    active_days = selected_period_activity.groupby("User ID")[
        "Active Date"
    ].nunique()
    repeat_users = set(active_days[active_days >= 2].index)
    period_active_users = set(active_days.index)
    summary.update(
        {
            "repeat_users": len(repeat_users),
            "period_active_users": len(period_active_users),
            "repeat_usage_rate": _percent(
                len(repeat_users), len(period_active_users)
            ),
        }
    )

    reference_end = (
        _month_end(reference_month) if reference_month is not None else selected_end
    )
    registered_by_reference = selected_users[
        selected_users["Registration Date"].isna()
        | (selected_users["Registration Date"] <= reference_end)
    ]
    success_by_reference = first_success_dates[
        first_success_dates <= reference_end
    ]
    reference_user_lookup = registered_by_reference.set_index("User ID")
    time_to_success_rows = []
    for user_id, success_date in success_by_reference.items():
        registration_date = reference_user_lookup["Registration Date"].get(user_id)
        if pd.notna(registration_date):
            elapsed_days = (success_date.normalize() - registration_date).days
            if elapsed_days >= 0:
                time_to_success_rows.append(
                    {
                        "User ID": user_id,
                        "Department": reference_user_lookup.at[user_id, "Department"],
                        "Therapeutic Area": reference_user_lookup.at[
                            user_id, "Therapeutic Area"
                        ],
                        "Days to First Successful Workflow": elapsed_days,
                    }
                )
    time_to_success = pd.DataFrame(
        time_to_success_rows,
        columns=[
            "User ID",
            "Department",
            "Therapeutic Area",
            "Days to First Successful Workflow",
        ],
    )
    summary["median_days_to_first_success"] = (
        float(time_to_success["Days to First Successful Workflow"].median())
        if not time_to_success.empty
        else None
    )
    summary["users_with_first_success"] = len(time_to_success)

    reference_users = registered_by_reference
    department_retention = _category_retention(
        reference_users,
        "Department",
        prior_active,
        reference_active,
        comparison_complete,
    )
    therapeutic_area_retention = _category_retention(
        reference_users,
        "Therapeutic Area",
        prior_active,
        reference_active,
        comparison_complete,
    )

    cohort_execution_users = set(all_first_activity.index) & selected_ids
    cohort_first_activity = all_first_activity[
        all_first_activity.index.isin(cohort_execution_users)
        & (all_first_activity <= end_month)
    ]
    cohort_assignments, cohort_sizes, cohort_matrix, cohort_curves = _cohort_tables(
        cohort_first_activity,
        active_by_month,
        end_month,
        observation_start,
        min(observation_end, selected_end),
    )

    lifecycle_users = selected_users[
        selected_users["Registration Date"].isna()
        | (selected_users["Registration Date"] <= selected_end)
    ]
    # Keep first-use dates global: department/area filters select users, not acquisition dates.
    lifecycle_first_activity = first_activity_dates[
        first_activity_dates.index.isin(selected_ids)
        & (first_activity_dates <= selected_end + pd.Timedelta(days=1))
    ]
    lifecycle_first_success = first_success_dates[
        first_success_dates.index.isin(selected_ids)
        & (first_success_dates <= selected_end + pd.Timedelta(days=1))
    ]
    lifecycle = _lifecycle_table(
        lifecycle_users,
        events_as_of_end,
        lifecycle_first_activity,
        lifecycle_first_success,
        reference_month,
        active_by_month,
        end_month,
        observation_start,
        min(observation_end, selected_end),
    )

    users_as_of_end = lifecycle_users
    eligible_users = users_as_of_end[
        users_as_of_end["Registration Date"].isna()
        | (users_as_of_end["Registration Date"] <= selected_end)
    ].copy()
    insights = _business_insights(
        users_as_of_end,
        eligible_users,
        summary,
        monthly_metrics,
        cohort_matrix,
        cohort_sizes,
        reference_month,
        previous_month,
        active_by_month,
        first_activity_dates,
        selected_period_activity,
        selected_end,
    )

    first_month = observation_start.to_period("M")
    first_month_partial = observation_start > _month_start(first_month)
    last_month = min(observation_end, selected_end).to_period("M")
    last_month_partial = min(observation_end, selected_end) < _month_end(last_month)
    metadata = {
        "selected_start": selected_start.date(),
        "selected_end": selected_end.date(),
        "observation_start": observation_start.date(),
        "observation_end": observation_end.date(),
        "reference_month": str(reference_month) if reference_month is not None else None,
        "reference_month_label": (
            reference_month.strftime("%B %Y") if reference_month is not None else None
        ),
        "previous_month": str(previous_month) if previous_month is not None else None,
        "previous_month_complete": bool(previous_complete),
        "reference_month_complete": bool(reference_complete),
        "comparison_complete": comparison_complete,
        "first_observation_month": str(first_month),
        "first_observation_month_partial": bool(first_month_partial),
        "last_observed_month": str(last_month),
        "last_observed_month_partial": bool(last_month_partial),
        "cohort_assignment_note": (
            "Cohorts use each filtered user's first observed workflow month in the "
            "complete source history; filters do not recalculate acquisition dates."
        ),
        "observation_limitation": (
            "First observed workflow activity is a proxy for first-ever use; activity "
            "before the source observation start is not available."
        ),
        "active_user_definition": (
            "A distinct user with at least one workflow attempt, regardless of "
            "execution status or agent."
        ),
        "success_value_note": (
            "Successful status means the workflow completed successfully; it does not "
            "by itself prove realized productivity or business value."
        ),
    }

    return {
        "metadata": metadata,
        "summary": summary,
        "monthly_metrics": monthly_metrics,
        "cohort_assignments": cohort_assignments,
        "cohort_sizes": cohort_sizes,
        "cohort_matrix": cohort_matrix,
        "cohort_curves": cohort_curves,
        "retention_by_department": department_retention,
        "retention_by_therapeutic_area": therapeutic_area_retention,
        "time_to_success": time_to_success,
        "lifecycle": lifecycle,
        "insights": insights,
    }


def _empty_result(
    selected_users: pd.DataFrame,
    selected_start: pd.Timestamp,
    selected_end: pd.Timestamp,
) -> dict[str, Any]:
    """Return a shape-stable result when filters leave no valid workflow events."""
    monthly = pd.DataFrame(
        columns=[
            "Month",
            "Month Label",
            "Active Users",
            "New Users",
            "Retained Users",
            "Reactivated Users",
            "Newly Inactive Users",
            "Monthly Retention Rate (%)",
            "Monthly Inactivity Rate (%)",
            "Month Complete",
            "Comparison Complete",
        ]
    )
    empty = pd.DataFrame()
    lifecycle_users = selected_users[
        selected_users["Registration Date"].isna()
        | (selected_users["Registration Date"] <= selected_end)
    ].copy()
    lifecycle_users["First Observed Workflow Date"] = pd.NaT
    lifecycle_users["First Successful Workflow Date"] = pd.NaT
    lifecycle_users["Most Recent Workflow Date"] = pd.NaT
    lifecycle_users["Total Workflow Executions"] = 0
    lifecycle_users["Distinct Active Days"] = 0
    lifecycle_users["Distinct Active Months"] = 0
    lifecycle_users["Current Lifecycle Classification"] = (
        "Registered - no workflow yet"
    )
    lifecycle = lifecycle_users.rename(columns={"User ID": "Fictional User ID"}).loc[
        :,
        [
            "Fictional User ID",
            "Department",
            "Therapeutic Area",
            "Registration Date",
            "First Observed Workflow Date",
            "First Successful Workflow Date",
            "Most Recent Workflow Date",
            "Total Workflow Executions",
            "Distinct Active Days",
            "Distinct Active Months",
            "Current Lifecycle Classification",
        ],
    ]
    return {
        "metadata": {
            "selected_start": selected_start.date(),
            "selected_end": selected_end.date(),
            "observation_start": None,
            "observation_end": None,
            "reference_month": None,
            "reference_month_label": None,
            "previous_month": None,
            "previous_month_complete": False,
            "reference_month_complete": False,
            "comparison_complete": False,
            "first_observation_month": None,
            "first_observation_month_partial": False,
            "last_observed_month": None,
            "last_observed_month_partial": False,
            "cohort_assignment_note": "No valid workflow events are available.",
            "observation_limitation": (
                "First observed workflow activity is a proxy for first-ever use; "
                "activity before the source observation start is not available."
            ),
            "active_user_definition": (
                "A distinct user with at least one workflow attempt, regardless of "
                "execution status or agent."
            ),
            "success_value_note": (
                "Successful status means the workflow completed successfully; it does "
                "not by itself prove realized productivity or business value."
            ),
        },
        "summary": {
            "monthly_active_workflow_users": None,
            "new_users": None,
            "returning_users": None,
            "retained_users": None,
            "newly_inactive_users": None,
            "reactivated_users": None,
            "monthly_retention_rate": None,
            "monthly_inactivity_rate": None,
            "reference_comparison_complete": False,
            "repeat_users": 0,
            "period_active_users": 0,
            "repeat_usage_rate": None,
            "median_days_to_first_success": None,
            "users_with_first_success": 0,
        },
        "monthly_metrics": monthly,
        "cohort_assignments": pd.DataFrame(columns=["User ID", "Cohort Month"]),
        "cohort_sizes": pd.DataFrame(
            columns=[
                "Cohort Month",
                "Cohort Label",
                "Cohort Size",
                "Partial Observation Cohort",
            ]
        ),
        "cohort_matrix": pd.DataFrame(
            columns=[
                "Cohort Month",
                "Cohort Label",
                "Month Offset",
                "Month Label",
                "Observed Month",
                "Retained Users",
                "Cohort Size",
                "Retention Rate (%)",
                "Cell Status",
            ]
        ),
        "cohort_curves": empty.copy(),
        "retention_by_department": pd.DataFrame(
            columns=[
                "Department",
                "Registered Users",
                "Previous-Month Active Users",
                "Retained Users",
                "Retention Rate (%)",
            ]
        ),
        "retention_by_therapeutic_area": pd.DataFrame(
            columns=[
                "Therapeutic Area",
                "Registered Users",
                "Previous-Month Active Users",
                "Retained Users",
                "Retention Rate (%)",
            ]
        ),
        "time_to_success": pd.DataFrame(
            columns=[
                "User ID",
                "Department",
                "Therapeutic Area",
                "Days to First Successful Workflow",
            ]
        ),
        "lifecycle": lifecycle.reset_index(drop=True),
        "insights": [
            {
                "title": "No retention observations",
                "text": (
                    f"No valid workflow attempts are available. "
                    f"{len(lifecycle)} registered users have no observed workflow."
                ),
            }
        ],
    }
