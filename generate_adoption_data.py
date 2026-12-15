import calendar
import hashlib
import random
from collections import Counter
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd


SEED = 42
REGISTERED_USER_COUNT = 500
LOGIN_USER_COUNT = 420
LOGIN_ONLY_USER_COUNT = 120
WORKFLOW_USER_COUNT = 300

PROJECT_DIR = Path(__file__).resolve().parent
EXECUTION_FILE = PROJECT_DIR / "usage_data.csv"
USERS_FILE = PROJECT_DIR / "users.csv"
LOGIN_EVENTS_FILE = PROJECT_DIR / "login_events.csv"

USER_COLUMNS = [
    "User ID",
    "Department",
    "Therapeutic Area",
    "Registration Date",
    "User Role",
    "Region",
    "Access Status",
]
LOGIN_COLUMNS = [
    "Login ID",
    "User ID",
    "Login Timestamp",
    "Session ID",
    "Session Duration Minutes",
    "Device Type",
]

USER_ROLES = [
    "Research Scientist",
    "Clinical Research Associate",
    "Clinical Data Manager",
    "Medicinal Chemist",
    "Regulatory Affairs Specialist",
    "Medical Writer",
    "Biostatistician",
    "Pharmacovigilance Scientist",
    "Research Data Scientist",
    "Principal Investigator",
]
REGIONS = ["North America", "Europe", "Asia-Pacific"]
DEVICES = ["Desktop", "Laptop", "Mobile", "Tablet"]


def _stable_mode(values: pd.Series) -> str:
    counts = Counter(values.dropna().astype(str))
    if not counts:
        raise ValueError("An existing user has no department or therapeutic area.")
    highest_count = max(counts.values())
    return min(value for value, count in counts.items() if count == highest_count)


def _datetime_between(rng: random.Random, start: datetime, end: datetime) -> datetime:
    seconds = int((end - start).total_seconds())
    if seconds < 0:
        raise ValueError("Cannot generate a timestamp outside the reporting period.")
    return start + timedelta(seconds=rng.randint(0, seconds))


def _month_intervals(start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
    intervals = []
    current_month = date(start.year, start.month, 1)
    last_month = date(end.year, end.month, 1)
    while current_month <= last_month:
        month_start = datetime.combine(current_month, time.min)
        month_end = datetime.combine(current_month, time.max).replace(microsecond=0)
        lower = max(start, month_start)
        upper = min(end, month_end)
        if lower <= upper:
            intervals.append((lower, upper))
        current_month = (
            date(current_month.year + 1, 1, 1)
            if current_month.month == 12
            else date(current_month.year, current_month.month + 1, 1)
        )
    return intervals


def _make_login_schedule(
    rng: random.Random,
    first_login: datetime,
    report_end: datetime,
    frequency: str,
) -> list[datetime]:
    if frequency == "One-time":
        return [first_login]

    desired_count = (
        rng.randint(8, 14) if frequency == "Frequent" else rng.randint(2, 5)
    )
    month_intervals = _month_intervals(first_login, report_end)
    schedule = [first_login]
    used = {first_login}

    if frequency == "Frequent":
        for lower, upper in month_intervals:
            if len(schedule) >= desired_count:
                break
            if lower <= first_login <= upper:
                continue
            event_time = _datetime_between(rng, lower, upper)
            if event_time not in used:
                schedule.append(event_time)
                used.add(event_time)
    elif len(month_intervals) > 1:
        eligible_intervals = [
            interval
            for interval in month_intervals
            if not interval[0] <= first_login <= interval[1]
        ]
        rng.shuffle(eligible_intervals)
        for lower, upper in eligible_intervals[: desired_count - 1]:
            event_time = _datetime_between(rng, lower, upper)
            if event_time not in used:
                schedule.append(event_time)
                used.add(event_time)

    while len(schedule) < desired_count:
        event_time = _datetime_between(rng, first_login, report_end)
        if event_time not in used:
            schedule.append(event_time)
            used.add(event_time)
        elif first_login == report_end:
            break

    return sorted(schedule)


def _new_user_ids(existing_ids: set[str], count: int) -> list[str]:
    candidates = []
    number = 1
    while len(candidates) < count:
        user_id = f"USER-{number:04d}"
        if user_id not in existing_ids:
            candidates.append(user_id)
        number += 1
    return candidates


def _build_datasets(
    executions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, datetime, datetime, dict[str, int]]:
    rng = random.Random(SEED)
    required_columns = {
        "Execution ID",
        "Execution Date",
        "User ID",
        "Department",
        "Therapeutic Area",
    }
    missing_columns = required_columns.difference(executions.columns)
    if missing_columns:
        raise ValueError(f"Execution data is missing columns: {sorted(missing_columns)}")

    executions = executions.copy()
    executions["Execution Date"] = pd.to_datetime(
        executions["Execution Date"], errors="coerce"
    )
    if executions["Execution Date"].isna().any():
        raise ValueError("Execution data contains missing or invalid execution dates.")
    if executions["User ID"].isna().any():
        raise ValueError("Execution data contains missing user identifiers.")

    workflow_users = sorted(executions["User ID"].astype(str).unique())
    if len(workflow_users) != WORKFLOW_USER_COUNT:
        raise ValueError(
            f"Expected {WORKFLOW_USER_COUNT} workflow users; found {len(workflow_users)}."
        )
    if executions["Execution ID"].isna().any() or not executions[
        "Execution ID"
    ].is_unique:
        raise ValueError("Execution IDs must be unique and non-null.")

    report_start = executions["Execution Date"].min().to_pydatetime()
    report_end = executions["Execution Date"].max().to_pydatetime()
    report_start_date = report_start.date()
    report_end_date = report_end.date()

    existing_departments = {}
    existing_therapeutic_areas = {}
    department_conflicts = {}
    therapeutic_area_conflicts = {}
    for user_id, group in executions.groupby("User ID", sort=True):
        department_values = group["Department"].dropna().astype(str)
        area_values = group["Therapeutic Area"].dropna().astype(str)
        if department_values.nunique() > 1:
            department_conflicts[str(user_id)] = sorted(department_values.unique())
        if area_values.nunique() > 1:
            therapeutic_area_conflicts[str(user_id)] = sorted(area_values.unique())
        existing_departments[str(user_id)] = _stable_mode(group["Department"])
        existing_therapeutic_areas[str(user_id)] = _stable_mode(
            group["Therapeutic Area"]
        )

    if department_conflicts or therapeutic_area_conflicts:
        print("Conflicting existing user assignments found.")
        print(
            "Deterministic mapping: use the most frequent value per user; "
            "break ties by choosing the alphabetically first value."
        )
        for user_id in sorted(department_conflicts):
            print(
                f"Department conflict for {user_id}: "
                f"{department_conflicts[user_id]} -> {existing_departments[user_id]}"
            )
        for user_id in sorted(therapeutic_area_conflicts):
            print(
                f"Therapeutic Area conflict for {user_id}: "
                f"{therapeutic_area_conflicts[user_id]} -> "
                f"{existing_therapeutic_areas[user_id]}"
            )
    else:
        print("Existing users have consistent department and therapeutic-area values.")

    all_existing_ids = set(workflow_users)
    additional_ids = _new_user_ids(
        all_existing_ids, REGISTERED_USER_COUNT - len(all_existing_ids)
    )
    user_ids = workflow_users + additional_ids

    login_only_ids = additional_ids[:LOGIN_ONLY_USER_COUNT]
    logged_in_ids = set(workflow_users).union(login_only_ids)
    login_only_months = _month_intervals(report_start, report_end)
    if not login_only_months:
        raise ValueError("The execution dataset has no valid reporting months.")

    # Distribute new users' first logins across the available reporting months.
    login_only_first_login = {}
    for index, user_id in enumerate(login_only_ids):
        lower, upper = login_only_months[index % len(login_only_months)]
        login_only_first_login[user_id] = _datetime_between(rng, lower, upper)

    first_execution = (
        executions.assign(**{"User ID": executions["User ID"].astype(str)})
        .groupby("User ID")["Execution Date"]
        .min()
        .to_dict()
    )
    first_login = {
        user_id: _datetime_between(
            rng, report_start, timestamp.to_pydatetime()
        )
        for user_id, timestamp in first_execution.items()
    }
    first_login.update(login_only_first_login)

    registered_users = []
    for user_id in user_ids:
        if user_id in all_existing_ids:
            department = existing_departments[user_id]
            therapeutic_area = existing_therapeutic_areas[user_id]
        else:
            department = rng.choice(list(existing_departments.values()))
            therapeutic_area = rng.choice(list(existing_therapeutic_areas.values()))

        if user_id in logged_in_ids:
            registration_end = first_login[user_id].date()
        else:
            registration_end = report_end_date
        registration_date = report_start_date + timedelta(
            days=rng.randint(0, max(0, (registration_end - report_start_date).days))
        )
        registered_users.append(
            {
                "User ID": user_id,
                "Department": department,
                "Therapeutic Area": therapeutic_area,
                "Registration Date": registration_date,
                "User Role": rng.choice(USER_ROLES),
                "Region": rng.choice(REGIONS),
                "Access Status": (
                    "Active" if user_id in logged_in_ids else "Pending"
                ),
            }
        )
    users = pd.DataFrame(registered_users, columns=USER_COLUMNS)

    shuffled_logged_users = sorted(logged_in_ids)
    rng.shuffle(shuffled_logged_users)
    profiles = {}
    profile_labels = (
        ["Frequent"] * 100 + ["Occasional"] * 200 + ["One-time"] * 120
    )
    rng.shuffle(profile_labels)
    profiles.update(zip(shuffled_logged_users, profile_labels))

    login_rows = []
    for user_id in shuffled_logged_users:
        schedule = _make_login_schedule(
            rng,
            first_login[user_id],
            report_end,
            profiles[user_id],
        )
        for login_time in schedule:
            sequence = len(login_rows) + 1
            login_rows.append(
                {
                    "Login ID": f"LOGIN-{sequence:06d}",
                    "User ID": user_id,
                    "Login Timestamp": login_time,
                    "Session ID": f"SESSION-{sequence:06d}",
                    "Session Duration Minutes": rng.randint(5, 180),
                    "Device Type": rng.choices(
                        DEVICES, weights=[20, 45, 25, 10], k=1
                    )[0],
                }
            )
    login_events = pd.DataFrame(login_rows, columns=LOGIN_COLUMNS).sort_values(
        ["Login Timestamp", "Login ID"], ignore_index=True
    )

    summary = {
        "department_conflicts": len(department_conflicts),
        "therapeutic_area_conflicts": len(therapeutic_area_conflicts),
        "workflow_users": len(workflow_users),
        "login_users": len(logged_in_ids),
        "login_only_users": len(login_only_ids),
        "never_logged_in_users": REGISTERED_USER_COUNT - len(logged_in_ids),
    }
    return users, login_events, report_start, report_end, summary


def _validate(
    executions: pd.DataFrame,
    users: pd.DataFrame,
    login_events: pd.DataFrame,
    report_start: datetime,
    report_end: datetime,
    original_execution_hash: str,
) -> None:
    workflow_user_ids = set(executions["User ID"].astype(str))
    registered_user_ids = set(users["User ID"].astype(str))
    logged_in_user_ids = set(login_events["User ID"].astype(str))

    assert len(users) == REGISTERED_USER_COUNT
    assert users["User ID"].nunique() == REGISTERED_USER_COUNT
    assert len(login_events) > 0
    assert login_events["User ID"].nunique() == LOGIN_USER_COUNT
    assert len(workflow_user_ids) == WORKFLOW_USER_COUNT
    assert len(registered_user_ids - logged_in_user_ids) == 80
    assert len(logged_in_user_ids - workflow_user_ids) == LOGIN_ONLY_USER_COUNT
    assert workflow_user_ids.issubset(registered_user_ids)
    assert logged_in_user_ids.issubset(registered_user_ids)

    for frame, primary_keys in (
        (users, ["User ID"]),
        (login_events, ["Login ID", "Session ID"]),
        (executions, ["Execution ID"]),
    ):
        for key in primary_keys:
            assert frame[key].notna().all(), f"{key} contains null values."
            assert frame[key].is_unique, f"{key} must be unique."
    assert users.notna().all().all(), "The users dataset contains null values."
    assert login_events.notna().all().all(), "The login-events dataset contains null values."

    registration_dates = users.set_index("User ID")["Registration Date"]
    login_events = login_events.copy()
    login_events["Login Timestamp"] = pd.to_datetime(
        login_events["Login Timestamp"], errors="coerce"
    )
    assert login_events["Login Timestamp"].notna().all()
    assert login_events["Login Timestamp"].between(report_start, report_end).all()
    login_registration_dates = login_events["User ID"].map(registration_dates)
    assert (
        login_events["Login Timestamp"].dt.date >= login_registration_dates
    ).all()

    earliest_login = login_events.groupby("User ID")["Login Timestamp"].min()
    execution_timestamps = pd.to_datetime(executions["Execution Date"])
    execution_login_times = executions["User ID"].astype(str).map(earliest_login)
    assert execution_login_times.notna().all()
    assert (execution_login_times <= execution_timestamps).all()

    assert report_start <= login_events["Login Timestamp"].min().to_pydatetime()
    assert login_events["Login Timestamp"].max().to_pydatetime() <= report_end
    current_hash = hashlib.sha256(EXECUTION_FILE.read_bytes()).hexdigest()
    assert current_hash == original_execution_hash, "usage_data.csv was modified."


def _print_summary(
    executions: pd.DataFrame,
    users: pd.DataFrame,
    login_events: pd.DataFrame,
    report_start: datetime,
    report_end: datetime,
    summary: dict[str, int],
) -> None:
    print("\nValidation summary")
    print(f"Workflow execution records: {len(executions):,}")
    print(f"Workflow execution users: {executions['User ID'].nunique():,}")
    print(f"Registered users: {len(users):,}")
    print(f"Users with login activity: {login_events['User ID'].nunique():,}")
    print(
        "Registered users who never logged in: "
        f"{users['User ID'].nunique() - login_events['User ID'].nunique():,}"
    )
    print(
        "Users who logged in but never executed a workflow: "
        f"{summary['login_only_users']:,}"
    )
    print(f"Department assignment conflicts: {summary['department_conflicts']}")
    print(
        "Therapeutic-area assignment conflicts: "
        f"{summary['therapeutic_area_conflicts']}"
    )
    print(f"Reporting period: {report_start} through {report_end}")
    print(f"Login date range: {login_events['Login Timestamp'].min()} through "
          f"{login_events['Login Timestamp'].max()}")
    print("\nUsers — first five rows")
    print(users.head(5).to_string(index=False))
    print("\nLogin events — first five rows")
    print(login_events.head(5).to_string(index=False))
    print("\nMonthly login distribution")
    monthly = (
        login_events.assign(
            Month=pd.to_datetime(login_events["Login Timestamp"]).dt.to_period("M")
        )
        .groupby("Month")
        .size()
    )
    print(monthly.to_string())
    print(f"\nLogin event records: {len(login_events):,}")
    print(f"users.csv: {USERS_FILE}")
    print(f"login_events.csv: {LOGIN_EVENTS_FILE}")


def main() -> None:
    original_execution_hash = hashlib.sha256(EXECUTION_FILE.read_bytes()).hexdigest()
    executions = pd.read_csv(EXECUTION_FILE)
    users, login_events, report_start, report_end, summary = _build_datasets(
        executions
    )

    _validate(
        executions,
        users,
        login_events,
        report_start,
        report_end,
        original_execution_hash,
    )

    users.to_csv(USERS_FILE, index=False, date_format="%Y-%m-%d")
    login_events.to_csv(
        LOGIN_EVENTS_FILE,
        index=False,
        date_format="%Y-%m-%d %H:%M:%S",
    )

    _print_summary(
        executions,
        users,
        login_events,
        report_start,
        report_end,
        summary,
    )


if __name__ == "__main__":
    main()
