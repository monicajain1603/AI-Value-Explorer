"""Build context and manually request one executive analysis."""

from getpass import getpass
import json
from typing import Any

from context_builder import build_executive_context
from llm_service import LLMServiceError, generate_executive_insights


def _context_preview(context: dict[str, Any]) -> dict[str, Any]:
    return {
        "reporting_metadata": context.get("reporting_metadata"),
        "adoption_metrics": context.get("adoption_metrics"),
        "engagement_metrics": context.get("engagement_metrics"),
        "performance_metrics": context.get("performance_metrics"),
        "business_value_metrics": {
            "observed": context.get("business_value_metrics", {}).get("observed")
        },
    }


def main() -> int:
    context = build_executive_context()
    print("--- AGGREGATED BUSINESS CONTEXT PREVIEW ---")
    print(json.dumps(_context_preview(context), indent=2, allow_nan=False))

    api_key = getpass("Enter your OpenAI API key: ")
    if not api_key.strip():
        print("No API key was entered; no request was made.")
        return 1

    try:
        result = generate_executive_insights(context, api_key)
    except (LLMServiceError, ValueError) as exc:
        print(f"Executive insight request failed: {exc}")
        return 1
    finally:
        api_key = ""

    print("\n--- EXECUTIVE REPORT ---\n")
    if result["completion_status"] == "incomplete":
        print("NOTICE: The model response is incomplete.")
        if result.get("incomplete_reason"):
            print("Reason:", result["incomplete_reason"])
    print(result["executive_report"])

    print("\n--- TECHNICAL TELEMETRY ---")
    print("Model:", result["model_name"])
    print("Input tokens:", result["input_tokens"])
    print("Output tokens:", result["output_tokens"])
    print("Total tokens:", result["total_tokens"])
    print("Completion status:", result["completion_status"])
    print("Response time (seconds):", result["response_time_seconds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
