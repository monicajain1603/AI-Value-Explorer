# AI-Value-Explorer
Interactive enterprise AI adoption, performance and business value analytics platform built using Python, Streamlit and plotly.

## Executive context

`context_builder.py` provides `build_executive_context()` to prepare aggregated,
JSON-serializable dashboard metrics for downstream use. It reads the existing
`users.csv`, `login_events.csv`, and `usage_data.csv` datasets and reuses the
dashboard adoption, retention, saved-time, and scenario calculations. Optional
date, department, therapeutic-area, and agent filters can be supplied; agent
filters affect execution performance and business-value metrics, consistent with
the dashboard's user-level adoption and retention definitions.

Run `.venv\Scripts\python.exe context_builder.py` to print the formatted context,
or call the function from Python. The returned object labels the current data as
synthetic, separates observed metrics from modeled business assumptions, and
contains aggregate data only. It does not make LLM API requests.

## Executive insights service

`prompt_templates.py` contains the executive-analysis instructions, while
`llm_service.py` validates and serializes a context and sends one request using
the OpenAI Responses API. Run
`.venv\Scripts\python.exe run_executive_insights.py` to preview aggregates, enter
an API key securely, and print the report and token/latency telemetry. Importing
these modules does not make API requests. The model can be changed through the
`model` argument to `generate_executive_insights()`. Offline service tests run
with `.venv\Scripts\python.exe -m unittest test_llm_service`.

## Dashboard AI Executive Insights

The **AI Executive Insights** tab is opt-in and cloud analysis is disabled by
default. Set `OPENAI_API_KEY` in the process environment or configure it in
Streamlit secrets, then enable **Enable live cloud analysis for this session**
and click **Generate Executive Insights**. The tab sends one request per
generation, with a configurable output limit (up to 1,000 tokens). Filter and
business-value assumption changes mark an existing report as outdated; they do
not trigger a request. Clear the report before generating another report for
the same filters. If no key is configured, the dashboard and its other tabs
remain available.

Set `OPENAI_MODEL` to choose a model; otherwise the service's configured
default is used. Optional model pricing is supplied as JSON in
`AI_VALUE_EXPLORER_MODEL_PRICING_JSON`, keyed by model name. Provide all three
rates in USD per million tokens; cached input is priced separately:

```json
{
  "your-model-name": {
    "input_usd_per_million_tokens": 0.0,
    "cached_input_usd_per_million_tokens": 0.0,
    "output_usd_per_million_tokens": 0.0
  }
}
```

Replace the example rates with current rates for the selected model. The UI
labels the resulting inference amount as an estimate and reports
**Not configured** when rates or token usage are unavailable. This inference
estimate is separate from modeled business value. API usage counts come from
the response and distinguish cached input tokens when available.

The structured report schema and deterministic checks are implemented in
`insight_schemas.py` and `insight_validation.py`. Checks verify the report
shape, metric references, and cited numeric values when comparable; they do not
prove that every narrative statement is factually accurate. Reports distinguish
observations, hypotheses, and modeled estimates. Only aggregated context is
sent, never user-level records or raw execution data.

Run the complete offline test suite (mocked API responses; no cloud requests)
with:

```powershell
.\.venv\Scripts\python.exe -m unittest test_llm_service test_context_builder test_insight_validation test_llm_pricing test_insight_ui test_retention_metrics
```

## Conversational Analytics Agent (V6A)

`analytics_tools.py` exposes aggregate, read-only calculations that reuse the
dashboard's adoption and business-value definitions. `tool_registry.py` gives
the model strict Responses API function schemas and routes calls through an
explicit six-function allowlist; it does not support arbitrary code, SQL, shell,
or file operations. `analytics_agent.py` runs a bounded function-calling loop,
preserves Responses API output items between tool calls, and aggregates
per-request token usage. Each question is independent; no conversation history
is retained.

The agent can make at most five model requests and six tool-call attempts per
question. Agent comparisons report execution-level cost and modeled productivity
but deliberately do not assign platform operating cost to each agent, so they
do not report per-agent net business value or ROI. All returned metrics are
aggregates from the synthetic demonstration datasets. Existing `test_llm.py`
remains available as a manual smoke test, but its API request now runs only
when the file is executed directly, not when it is imported.

Launch the interactive terminal agent from PowerShell:

```powershell
.\.venv\Scripts\python.exe run_analytics_agent.py
```

The script uses `OPENAI_API_KEY` from the process environment when configured;
otherwise it prompts with hidden terminal input. `OPENAI_MODEL` can override the
existing default model. Questions containing recognizable personal identifiers
or credential patterns are rejected locally before an API request. To run the
V6A tests offline alongside the earlier regression suites:

```powershell
.\.venv\Scripts\python.exe -m unittest test_analytics_agent test_llm_service test_context_builder test_insight_validation test_llm_pricing test_insight_ui test_retention_metrics
```

## Conversational Analytics Dashboard (V6B)

The final **Ask AI** tab uses `chat_interface.py` to render a native Streamlit
chat, six suggested questions, per-answer activity telemetry, and browser-session
history. It calls the V6A `run_analytics_agent()` only after a chat submission
or suggested-question click. Earlier chat messages are rendered from session
state but are not included in subsequent model requests. Each turn stores the
dashboard filter scope that was active when the question was submitted; those
filters are enforced by the agent for every analytical tool call.

Conversational AI is disabled unless the local launcher sets
`AI_VALUE_EXPLORER_LOCAL_AI_ENABLED=1` in its child process and provides
`OPENAI_API_KEY`. The launcher prompts with hidden terminal input, passes the
key through the child process environment (not command-line arguments or a
file), and binds Streamlit to `127.0.0.1`. Normal Streamlit and Community Cloud
runs do not set the local enablement flag. The existing dashboard and its
non-chat tabs remain usable without a key.

Start the local dashboard in PowerShell:

```powershell
.\.venv\Scripts\python.exe run_local_dashboard.py
```

Run all offline tests, including the dashboard AppTests, without making model
requests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover
```

## Leadership Reports (V7A)

The final **Leadership Reports** tab compares weekly, monthly, or custom
reporting periods with an equivalent preceding period. The default weekly
period is the latest fully covered Monday-to-Sunday week inferred from source
dates, rather than the machine's current date. `reporting_metrics.py` reuses
dashboard adoption, execution, retention, and business-value definitions;
`risk_detection.py` applies deterministic, configurable demonstration
thresholds with minimum sample guards. Risk thresholds are illustrative and
are not enterprise-approved targets.

**Generate Metrics Preview** runs locally in Python and does not call an LLM.
**Generate AI Leadership Report** makes one Responses API request only after
the explicit click and only when local AI is enabled. The model receives
aggregated period metrics and deterministic findings—not raw datasets or
individual records. Its numerical references are checked against the supplied
context; unsupported claims are flagged for human review. Reports always remain
**DRAFT — HUMAN REVIEW REQUIRED** and are never automatically approved or
distributed.

Reports include period comparisons, scorecards, agent-level performance,
findings, recommendations, assumptions, and counts of missing cost and time
inputs. Missing-input handling matches the dashboard calculations and is
disclosed in previews and exports. Markdown and Word (.docx) downloads are
generated in memory. `python-docx` is used for Word export.

Launch using the existing secure local dashboard launcher:

```powershell
.\.venv\Scripts\python.exe run_local_dashboard.py
```

The offline V7A tests (including period calculations, risk rules, mocked
narrative generation, export formatting, and dashboard rerun behavior) run
with:

```powershell
.\.venv\Scripts\python.exe -m unittest test_reporting_metrics test_risk_detection test_leadership_reporting_agent test_reporting_exports test_leadership_reporting_ui
```
