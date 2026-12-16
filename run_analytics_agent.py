"""Interactive terminal entry point for the V6A conversational analytics agent."""

from __future__ import annotations

from getpass import getpass
import json
import os
from typing import Any

from analytics_agent import AnalyticsAgentError, run_analytics_agent
from llm_service import DEFAULT_MODEL


def _print_result(result: dict[str, Any]) -> None:
    print("\n--- EXECUTION TRACE ---")
    if not result["trace"]:
        print("No analytical tools were needed or executed.")
    for entry in result["trace"]:
        print(f"Tool selected: {entry['tool'] or 'unknown'}")
        print("Validated tool parameters:")
        print(json.dumps(entry["parameters"], indent=2, ensure_ascii=False))
        print("Tool execution status:", entry["status"])
        print("Aggregate results:")
        print(json.dumps(entry["aggregate_results"], indent=2, ensure_ascii=False, allow_nan=False))

    print("\n--- FINAL BUSINESS ANSWER ---")
    print(result["answer"])
    print("\n--- TECHNICAL TELEMETRY ---")
    print("Model name:", result["model_name"])
    print("Model requests:", result["model_request_count"])
    print("Tools executed:", result["tools_executed"])
    print("Tool calls processed:", result["tool_calls_processed"])
    print("Input tokens:", result["total_input_tokens"])
    print("Output tokens:", result["total_output_tokens"])
    print("Total tokens:", result["total_tokens"])
    if not result["token_usage_complete"]:
        print("Token usage note: one or more responses did not include complete usage.")
    print("End-to-end response time (seconds):", result["response_time_seconds"])
    print("Completion status:", result["completion_status"])


def main() -> int:
    print("AI PLATFORM VALUE EXPLORER")
    print("Conversational Analytics Agent — V6A")
    print("Type 'exit' or 'quit' to leave. Questions are handled independently.\n")
    print("Ask about aggregate metrics only; do not enter identifiers, credentials, or sensitive records.")

    api_key = os.getenv("OPENAI_API_KEY") or getpass("Enter your OpenAI API key: ")
    if not api_key.strip():
        print("No API key was provided; no requests were made.")
        return 1

    try:
        while True:
            try:
                question = input("\nBusiness question> ")
            except EOFError:
                print()
                break
            if question.strip().lower() in {"exit", "quit"}:
                break
            if not question.strip():
                print("Enter a business question, or type 'exit' to leave.")
                continue
            try:
                result = run_analytics_agent(
                    question,
                    api_key,
                    model=os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
                )
            except (AnalyticsAgentError, ValueError) as exc:
                print(f"Analytics request failed: {exc}")
                continue
            _print_result(result)
    finally:
        api_key = ""
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
