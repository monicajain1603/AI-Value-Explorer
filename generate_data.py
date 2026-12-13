import csv
import random
from datetime import datetime, timedelta
from pathlib import Path


SEED = 42
RECORD_COUNT = 2000
USER_COUNT = 300
random.seed(SEED)

today = datetime(2026, 12, 13)
start_date = today - timedelta(days=182)
end_date = today

departments = [
    "Discovery Biology",
    "Medicinal Chemistry",
    "Clinical Development",
    "Medical Writing",
    "Regulatory Affairs",
    "Drug Safety",
    "Biostatistics",
    "Data Science",
]

therapeutic_areas = [
    "Oncology",
    "Cardiology",
    "Neurology",
    "Immunology",
    "Infectious Diseases",
    "Rare Diseases",
    "Respiratory",
]

agent_workflows = {
    "Scientific Research Agent": [
        "Target Hypothesis Generation",
        "Experimental Design Summary",
    ],
    "Document Authoring Agent": [
        "Clinical Study Protocol Draft",
        "Scientific Manuscript Draft",
    ],
    "Regulatory Intelligence Agent": [
        "Guideline Requirement Review",
        "Submission Gap Analysis",
    ],
    "Document Quality Control Agent": [
        "Scientific Document Consistency Check",
        "Medical Writing Quality Review",
    ],
    "Literature Review Agent": [
        "Systematic Literature Search",
        "Evidence Table Generation",
    ],
    "Clinical Data Analysis Agent": [
        "Clinical Cohort Analysis",
        "Safety Data Summary",
    ],
}

users = [f"USER-{index:04d}" for index in range(1, USER_COUNT + 1)]

columns = [
    "Execution ID",
    "Execution Date",
    "User ID",
    "Department",
    "Therapeutic Area",
    "Agent Name",
    "Workflow Name",
    "Execution Status",
    "Input Tokens",
    "Output Tokens",
    "Execution Time in Seconds",
    "Estimated Manual Effort in Minutes",
    "Human Review Time in Minutes",
    "AI Execution Cost in USD",
    "User Satisfaction Rating",
]


def random_timestamp():
    seconds_in_range = int((end_date - start_date).total_seconds())
    generated = start_date + timedelta(
        seconds=random.randint(0, seconds_in_range)
    )
    return generated.replace(
        hour=random.randint(8, 18),
        minute=random.randint(0, 59),
        second=random.randint(0, 59),
    ).strftime("%Y-%m-%d %H:%M:%S")


# Give each fictional user a realistic frequency profile.
user_weights = []
for index in range(USER_COUNT):
    if index < 60:
        user_weights.append(random.randint(8, 12))  # Frequent users
    elif index < 210:
        user_weights.append(random.randint(4, 7))   # Regular users
    else:
        user_weights.append(random.randint(1, 3))   # Occasional users

# Start with one guaranteed execution per user, then add weighted usage
# so frequent users receive more executions overall.
weighted_users = users.copy()
weighted_users.extend(
    random.choices(
        users,
        weights=user_weights,
        k=RECORD_COUNT - len(users),
    )
)
random.shuffle(weighted_users)

rows = []
for index in range(1, RECORD_COUNT + 1):
    execution_user = weighted_users[index - 1]
    agent_name = random.choice(list(agent_workflows))
    workflow_name = random.choice(agent_workflows[agent_name])
    status_roll = random.random()

    if status_roll < 0.88:
        status = "Successful"
        satisfaction = round(random.uniform(3.2, 5.0), 1)
    elif status_roll < 0.96:
        status = "Failed"
        satisfaction = round(random.uniform(1.0, 3.0), 1)
    else:
        status = "Timed Out"
        satisfaction = ""

    input_tokens = random.randint(500, 12000)
    if status == "Successful":
        output_tokens = random.randint(300, 8000)
        execution_seconds = random.randint(20, 360)
    elif status == "Failed":
        output_tokens = random.randint(0, 1200)
        execution_seconds = random.randint(30, 600)
    else:
        output_tokens = random.randint(0, 800)
        execution_seconds = random.randint(300, 900)

    manual_effort = random.randint(30, 480)
    review_time = (
        random.randint(10, 120)
        if status == "Successful"
        else random.randint(5, 60)
    )

    execution_cost = (
        0.012
        + input_tokens * 0.000003
        + output_tokens * 0.000006
    )

    rows.append([
        f"EXEC-{index:05d}",
        random_timestamp(),
        execution_user,
        random.choice(departments),
        random.choice(therapeutic_areas),
        agent_name,
        workflow_name,
        status,
        input_tokens,
        output_tokens,
        execution_seconds,
        manual_effort,
        review_time,
        round(execution_cost, 4),
        satisfaction,
    ])

output_path = Path(__file__).resolve().parent / "usage_data.csv"

with output_path.open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(columns)
    writer.writerows(rows)

unique_users = {row[2] for row in rows}
statuses = {row[7] for row in rows}
agent_names = {row[5] for row in rows}

dates = [
    datetime.strptime(row[1], "%Y-%m-%d %H:%M:%S")
    for row in rows
]

assert len(rows) == RECORD_COUNT
assert len(unique_users) == USER_COUNT
assert len(columns) == 15
assert len(agent_names) == 6
assert {"Successful", "Failed", "Timed Out"} == statuses
assert start_date <= min(dates) <= max(dates) <= end_date
assert len({row[0] for row in rows}) == RECORD_COUNT

print("Created:", output_path)
print("Records:", len(rows))
print("Unique users:", len(unique_users))
print("Successful executions:", sum(row[7] == "Successful" for row in rows))
print("Failed executions:", sum(row[7] == "Failed" for row in rows))
print("Timed-out executions:", sum(row[7] == "Timed Out" for row in rows))
print("Agents:", len(agent_names))
print("Columns:", len(columns))
print("Date range:", min(dates).date(), "to", max(dates).date())
