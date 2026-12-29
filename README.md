# InsightAgent

### Provider-Agnostic Autonomous AI Agent for Venture Capital Market Research

InsightAgent is an autonomous AI agent that performs preliminary venture
capital due diligence by planning its own workflow, selecting the required
tools, recovering from tool failures, and generating an evidence-based
investment risk report.

The project is **provider-agnostic, uses native tool calling, and has no
agent frameworks** (no LangChain, LangGraph, or CrewAI), keeping the entire
reasoning loop transparent and easy to inspect.

## Features

- Provider-agnostic ReAct loop (`FakeProvider`, Groq, Gemini, Ollama, OpenRouter, custom OpenAI-compatible endpoints, or optional Anthropic)
- Native function/tool calling with low-temperature deterministic defaults
- Automatic retry with exponential backoff + `Retry-After` handling for HTTP 429/5xx
- Safe malformed-JSON tool argument recovery (`is_error` feedback)
- Infinite loop prevention (`MAX_ITERATIONS` + `MAX_REPEATED_CALLS`)
- Plain-text no-tools iteration-cap fallback synthesis
- Token and cost tracking (`$0.00 (free tier)` for free providers)
- Offline scripted demo mode (default when no provider is configured)

## Architecture

```text
                User Objective
                       │
                       ▼
           InsightAgent (agent.py)
                       │
                       ▼
        LLMProvider interface (providers.py)
         ├── FakeProvider (offline scripted)
         ├── OpenAICompatProvider (Groq / Gemini / Ollama / OpenRouter)
         └── AnthropicProvider (optional)
                       │
                       ▼
           Tool Dispatch (tools.py)
         ├── get_company_overview
         ├── get_financial_metrics
         └── search_competitors
                       │
                       ▼
              Markdown Report
```

## 1. Setup

```powershell
pip install -r requirements.txt
python main.py "Run a comprehensive investment risk report on Notion."
```

Run the eval suite:

```powershell
python test_eval.py
```

## 2. Offline vs Live Mode

- **Offline mode (default):** When `INSIGHT_PROVIDER` (and `INSIGHT_BASE_URL`) is not set, `InsightAgent` defaults to `FakeProvider` in `providers.py`. It requires no API key and runs the full tool-dispatch, error-handling, and reporting pipeline locally. Note that in offline mode, the tool selections and the single typo/self-correction turn are **scripted** in Python (`FakeProvider`), not autonomous LLM reasoning.
- **Live mode:** Set `INSIGHT_PROVIDER` (or pass `--provider`) to run against a real model with native tool calling:
  ```powershell
  python main.py --provider groq "Run a comprehensive investment risk report on Notion."
  python test_eval.py --live --provider groq
  ```

## 3. Free Providers (PowerShell Setup)

InsightAgent works out of the box with free-tier LLM providers via `OpenAICompatProvider`:

### Groq (`llama-3.3-70b-versatile`)

```powershell
$env:INSIGHT_PROVIDER = "groq"
$env:GROQ_API_KEY = "gsk_your_key_here"
python main.py "Run a comprehensive investment risk report on Notion."
```

### Google Gemini (`gemini-2.5-flash`)

```powershell
$env:INSIGHT_PROVIDER = "gemini"
$env:GEMINI_API_KEY = "your_gemini_key_here"
python main.py "Run a comprehensive investment risk report on Notion."
```

### Local Ollama (`llama3.1`, no API key required)

```powershell
ollama pull llama3.1
$env:INSIGHT_PROVIDER = "ollama"
python main.py "Run a comprehensive investment risk report on Notion."
```

### OpenRouter (`meta-llama/llama-3.3-70b-instruct:free`)

```powershell
$env:INSIGHT_PROVIDER = "openrouter"
$env:OPENROUTER_API_KEY = "sk-or-your_key_here"
python main.py "Run a comprehensive investment risk report on Notion."
```

See `.env.example` for all supported environment variables (`INSIGHT_PROVIDER`, `INSIGHT_MODEL`, `INSIGHT_BASE_URL`, `INSIGHT_API_KEY`).

## 4. Resilience & Loop Guards

Two independent guards in `agent.py`:

- **`MAX_ITERATIONS` (default 8):** If the loop reaches the cap without finishing, `InsightAgent._fallback_report` makes one final call **without tools** using plain-text gathered evidence so the model produces a best-effort report listing any missing data.
- **Repeated-identical-call guard (`MAX_REPEATED_CALLS`, default 2):** Identical `(tool_name, args)` calls beyond 2 are blocked (`stats.blocked_calls`) and return an `is_error` tool result.
- **Malformed tool JSON & exceptions:** Invalid JSON arguments from smaller/free models or exceptions inside tools are returned as `is_error` tool results so the model can recover instead of crashing.

## 5. Sample Run Log (scripted offline demo mode)

```text
[iter 1] CALL get_company_overview({'company_name': 'Notion'}) -> {...industry: "productivity software"...}
[iter 2] CALL get_financial_metrics({'company_name': 'zzqx_n_invalid'}) -> {"error": "No financial data found for 'zzqx_n_invalid'.", "known_companies": [...]}
[iter 3] CALL get_financial_metrics({'company_name': 'Notion'}) -> {...revenue_usd: 400000000, yoy_growth_pct: 40...}
[iter 4] CALL search_competitors({'industry': 'productivity software'}) -> {...competitors: [...]}
[iter 5] Final answer produced (no further tool calls).
```

Note that iteration 2's failed call and iteration 3's retry are **scripted** in `FakeProvider` to exercise the offline `is_error` plumbing.

## 6. Files

| File | Purpose |
|---|---|
| `providers.py` | Neutral `LLMProvider` interface, `OpenAICompatProvider`, `FakeProvider`, optional `AnthropicProvider` |
| `agent.py` | Provider-agnostic ReAct loop, loop guards, fallback synthesis, token/cost stats |
| `tools.py` | 3 mock local tools + tool schemas + dispatch table |
| `main.py` | CLI entry point (`--provider`, `--model`), writes `report.md` |
| `test_eval.py` | Unit tests (mocked HTTP, loop guard, fallback, hallucination check) + offline/`--live` eval |
| `fake_client.py` | Legacy Anthropic-shaped offline stub retained for reference |
| `.env.example` | Environment variable template for free and optional paid providers |
| `report.md` | Sample generated report |
| `run_log.txt` | Sample stdout log |
