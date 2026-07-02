# InsightAgent

### Autonomous AI Agent for Venture Capital Market Research

InsightAgent is an autonomous AI agent that performs preliminary venture
capital due diligence by planning its own workflow, selecting the required
tools, recovering from tool failures, and generating an evidence-based
investment risk report.

The project is built directly on Anthropic's native tool-use API without
high-level agent frameworks such as LangGraph or CrewAI, making the entire
reasoning loop transparent and easy to inspect.

## Features

- Autonomous multi-step reasoning
- Dynamic tool selection
- Conversation state management
- Self-correcting tool execution
- Infinite loop prevention
- Token and cost tracking
- Offline demo mode
- Markdown investment report generation

## Architecture

```text
                User Objective
                       │
                       ▼
              InsightAgent Planner
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
    Company Overview      Financial Metrics
             │                   │
             └─────────┬─────────┘
                       ▼
            Competitor Research
                       ▼
              Investment Analysis
                       ▼
             Markdown Report
```

## 1. Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # your Anthropic API key
python main.py "Run a comprehensive investment risk report on Notion."
```

If `ANTHROPIC_API_KEY` is **not** set, `main.py` automatically falls back to
an offline scripted `FakeAnthropicClient` (`fake_client.py`) so the entire
pipeline — tool dispatch, error handling, loop guards, self-correction, cost
accounting — can still be run and inspected without any API key. This is
what was used to generate the `report.md` included in this repo. Swapping
in the real client requires **zero changes** to `agent.py`, since the fake
client implements the same `client.messages.create(...) -> response`
interface (`.content` blocks, `.usage`) as the real SDK.

Companies known to the mock tools: `Notion`, `Figma`, `Stripe`, `Ramp`,
`Airtable` (see `tools.py` — trivial to extend).

Run the eval suite:
```bash
python test_eval.py
```

## 2. Agent Architecture

A custom **ReAct loop** built directly on the Anthropic Messages API's
native tool-use feature (`agent.py`, class `InsightAgent`):

1. The system prompt (in `agent.py`) gives the model the objective, the
   tool descriptions (via `tools=TOOL_SCHEMAS`), and instructs it to reason
   step-by-step and call tools as needed — it does **not** hardcode which
   tool to call when.
2. Each turn, the model's response is inspected for `tool_use` blocks:
   - If present, each requested tool is executed locally via a dispatch
     table (`TOOL_DISPATCH`), and the JSON result is appended back to the
     conversation as a `tool_result` block. The loop continues.
   - If absent, the model's text is treated as the final report and the
     loop stops.
3. State/memory: the full conversation (every tool call + tool result) is
   carried forward in the `messages` list, so by the time the model writes
   the final report it has all prior findings in context to synthesize —
   there is no separate hand-off step.

The model dynamically determines the research plan: it first inspects the company
overview to learn the industry, *then* decides to look up financials, and
only afterwards uses the industry it discovered to look up competitors —
each step depends on the outcome of the previous one rather than a fixed
script.

## 3. Preventing Infinite Loop Conditions

Two independent guards in `agent.py`:

- **`MAX_ITERATIONS` (hard cap, default 8):** the loop unconditionally
  exits after this many round-trips, even if the model keeps requesting
  tools, and returns a clearly-labeled partial/fallback report rather than
  hanging forever.
- **Repeated-identical-call guard (`MAX_REPEATED_CALLS`, default 2):** every
  `(tool_name, arguments)` pair is fingerprinted (`json.dumps(sorted args)`).
  If the model calls the *exact same* tool with the *exact same* arguments
  more than twice — the classic "stuck retry" failure mode — the agent
  stops executing that call, and instead feeds back a synthetic tool result
  telling the model the call is being blocked and it must either change
  its approach or finalize the report with what it already has. This was
  stress-tested with a client that always requests the same failing call
  (see the "Stress-test the loop guard" step in the build transcript) —
  the agent aborts cleanly at iteration 8 instead of looping forever or
  crashing.

Additionally, **any exception raised while executing a tool** (bad
argument, unexpected type, etc.) is caught and turned into a `{"error": ...}`
tool result rather than crashing the process — the agent always gets a
chance to react to failures instead of the script dying.

## 4. Bonus: Self-Correction

`tools.py`'s mock functions do fuzzy name-matching and return a structured
`{"error": ..., "known_companies": [...]}` payload on a miss instead of
silently failing. The included `report.md` was generated from a run where
the agent's *first* `get_financial_metrics` call used a garbled company
name, got that error back (with the list of valid names), and — without any
special-casing in the agent code — used the corrected name from its own
earlier `get_company_overview` result on the very next turn. See the run
log below.

## 5. Bonus: Cost / Token Tracking

`RunStats` (in `agent.py`) accumulates `input_tokens` / `output_tokens` from
`response.usage` on every API turn. At the end of `main.py`, total tokens
and an estimated dollar cost (using the per-token pricing table in
`_PRICING`) are printed. In offline demo mode this prints `$0.0000` since no
real API tokens are billed, but the same code path computes a real dollar
figure once a live `ANTHROPIC_API_KEY` is used.

## 6. Bonus: Evaluation Tests

`test_eval.py` runs the agent against three different companies and asserts
the generated report actually contains every essential fact returned by the
tools (company name, industry, revenue, growth rate, funding stage, at
least one named competitor, a risk-rating section, and no leaked error
payloads). All checks currently pass — see output below.

```
=== Summary ===
Notion: PASS
Stripe: PASS
Figma: PASS

All evaluations passed.
```

## 7. Sample Run Log (offline demo mode)

```
[iter 1] CALL get_company_overview({'company_name': 'Notion'}) -> {...industry: "productivity software"...}
[iter 2] CALL get_financial_metrics({'company_name': 'Nozzqxn'}) -> {"error": "No financial data found for 'Nozzqxn'.", "known_companies": [...]}
[iter 3] CALL get_financial_metrics({'company_name': 'Notion'}) -> {...revenue_usd: 400000000, yoy_growth_pct: 40...}
[iter 4] CALL search_competitors({'industry': 'productivity software'}) -> {...competitors: [...]}
[iter 5] Final answer produced (no further tool calls).

Iterations:    5
Tool calls:    4
Input tokens:  2480
Output tokens: 580
```

Note iteration 2's failed call and iteration 3's self-corrected retry.

## 8. Files

| File | Purpose |
|---|---|
| `tools.py` | 3 mock local tools + Anthropic tool schemas + dispatch table |
| `agent.py` | Core ReAct loop, loop guards, error handling, cost tracking |
| `fake_client.py` | Offline scripted stand-in for `anthropic.Anthropic()` |
| `main.py` | CLI entry point, writes `report.md` |
| `test_eval.py` | Assertion-based eval suite (bonus) |
| `report.md` | Sample generated report (Notion) |
| `run_log.txt` | Captured stdout of the run that produced `report.md` |


## Future Improvements

Potential enhancements include:

- Integration with live financial data sources
- Web search for real-time company research
- Multi-agent collaboration for specialized analysis
- Portfolio comparison across multiple companies
- Automated investment risk scoring using external datasets