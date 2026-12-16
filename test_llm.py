"""Manual single-request OpenAI smoke test; importing this file is side-effect free."""

import json


def main() -> int:
    from getpass import getpass

    from openai import OpenAI

    api_key = getpass("Enter your OpenAI API key: ")
    if not api_key.strip():
        print("No API key was entered; no request was made.")
        return 1

    client = OpenAI(api_key=api_key, max_retries=0)
    metrics = {
        "registered_users": 500,
        "logged_in_users": 420,
        "workflow_users": 300,
        "total_executions": 2000,
        "successful_executions": 1728,
        "failed_executions": 176,
        "timed_out_executions": 96,
        "total_ai_cost_usd": 103.25,
    }

    try:
        response = client.responses.create(
            model="gpt-6-luna",
            instructions=(
                "You are an enterprise AI Value Architect. Analyze the supplied "
                "synthetic business metrics only. Do not invent historical trends "
                "or financial savings. Distinguish observations from hypotheses."
            ),
            input=(
                "Analyze these AI platform metrics:\n"
                f"{json.dumps(metrics, indent=2)}\n\n"
                "Provide a concise executive summary, three business observations, "
                "two recommendations, and missing information required to assess ROI."
            ),
            reasoning={"effort": "none"},
            max_output_tokens=500,
            store=False,
        )
    finally:
        client.close()
        api_key = ""

    print("\n--- AI EXECUTIVE INSIGHTS ---\n")
    print(response.output_text)
    print("\n--- TOKEN USAGE ---")
    print("Input tokens:", response.usage.input_tokens)
    print("Output tokens:", response.usage.output_tokens)
    print("Total tokens:", response.usage.total_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
