"""
providers.py
------------
Provider-agnostic LLM interface and concrete backends using native tool calling.

`agent.py` talks ONLY to `LLMProvider.generate(...)` and receives a neutral
`ProviderResponse`, keeping the ReAct loop decoupled from any vendor SDK.

Supported providers:
  - fake          : Offline scripted FakeProvider (default when nothing is configured)
  - groq          : Groq OpenAI-compatible endpoint (free tier, GROQ_API_KEY)
  - gemini        : Google Gemini OpenAI-compatible endpoint (free tier, GEMINI_API_KEY)
  - ollama        : Local Ollama OpenAI-compatible endpoint (free, no key)
  - openrouter    : OpenRouter OpenAI-compatible endpoint (:free models, OPENROUTER_API_KEY)
  - openai_compat : Custom OpenAI-compatible endpoint via INSIGHT_BASE_URL / INSIGHT_API_KEY
  - anthropic     : Optional Anthropic Messages API backend (only when INSIGHT_PROVIDER=anthropic)
"""

from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
import json
import os
import re
import time
from typing import Callable

import requests


PROVIDER_CONFIG = {
    "default_provider": "fake",
    "max_tokens": 4000,
    "temperature": 0.1,
    "timeout_sec": 60,
    "retry": {
        "max_retries": 3,
        "base_delay_sec": 1.0,
        "max_delay_sec": 16.0,
        "max_retry_after_sec": 70.0,
    },
    "presets": {
        "groq": {
            "base_url": "https://api.groq.com/openai/v1",
            "api_key_env": "GROQ_API_KEY",
            "default_model": "llama-3.3-70b-versatile",
            "is_free": True,
        },
        "gemini": {
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "api_key_env": "GEMINI_API_KEY",
            "default_model": "gemini-2.5-flash",
            "is_free": True,
        },
        "ollama": {
            "base_url": "http://localhost:11434/v1",
            "api_key_env": None,
            "default_model": "llama3.1",
            "is_free": True,
        },
        "openrouter": {
            "base_url": "https://openrouter.ai/api/v1",
            "api_key_env": "OPENROUTER_API_KEY",
            "default_model": "meta-llama/llama-3.3-70b-instruct:free",
            "is_free": True,
        },
        "openai_compat": {
            "base_url": None,
            "api_key_env": "INSIGHT_API_KEY",
            "default_model": "llama-3.3-70b-versatile",
            "is_free": True,
        },
    },
    "anthropic": {
        "api_key_env": "ANTHROPIC_API_KEY",
        "default_model": "claude-sonnet-4-6",
        "is_free": False,
        "pricing": {
            "claude-sonnet-4-6": {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000},
            "claude-haiku-4-5": {"input": 0.80 / 1_000_000, "output": 4.00 / 1_000_000},
            "claude-opus-4-6": {"input": 15.00 / 1_000_000, "output": 75.00 / 1_000_000},
            "default": {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000},
        },
    },
    "fake": {
        "default_model": "fake-demo-model",
        "is_free": True,
    },
}


class ProviderError(Exception):
    """Non-fatal provider failure surfaced as a concise one-line error."""

    def __init__(self, message: str, retry_logs: list[str] | None = None):
        super().__init__(message)
        self.retry_logs = list(retry_logs or [])


class ProviderAuthError(ProviderError):
    """Authentication or missing API key failure."""


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict = field(default_factory=dict)
    parse_error: str | None = None


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class ProviderResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end"  # "end" | "tool_use" | "max_tokens"
    usage: TokenUsage = field(default_factory=TokenUsage)
    model: str = ""
    retry_logs: list[str] = field(default_factory=list)


class LLMProvider:
    """Minimal neutral LLM interface used by InsightAgent."""

    provider_name: str = "base"
    model: str = ""
    is_free: bool = True

    def generate(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 4000,
    ) -> ProviderResponse:
        raise NotImplementedError

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return 0.0


def _sanitize_error_text(text: str, secret: str | None) -> str:
    """Ensure secret API keys never leak into error messages or logs."""
    cleaned = " ".join(str(text).split())
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned[:240]


def _parse_retry_after(header_value: str | None, max_delay: float) -> float | None:
    """Parse numeric or HTTP-date Retry-After headers into seconds (None if absent/invalid)."""
    if not header_value:
        return None
    raw = header_value.strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        return max(0.0, dt.timestamp() - time.time())
    except Exception:
        return None


def _to_openai_tools(tools: list[dict] | None) -> list[dict] | None:
    if not tools:
        return None
    converted = []
    for tool in tools:
        converted.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
            },
        })
    return converted


def _to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    out = [{"role": "system", "content": system}]
    for msg in messages:
        role = msg["role"]
        if role == "user":
            out.append({"role": "user", "content": msg["content"]})
        elif role == "assistant":
            entry: dict = {"role": "assistant", "content": msg.get("content") or None}
            tcs = msg.get("tool_calls") or []
            if tcs:
                entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.args),
                        },
                    }
                    for tc in tcs
                ]
            out.append(entry)
        elif role == "tool_results":
            for res in msg.get("results", []):
                out.append({
                    "role": "tool",
                    "tool_call_id": res["tool_call_id"],
                    "content": res["content"],
                })
            if msg.get("note"):
                out.append({"role": "user", "content": msg["note"]})
    return out


class OpenAICompatProvider(LLMProvider):
    """Provider for any OpenAI-compatible /chat/completions endpoint with tool calling."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        provider_name: str = "openai_compat",
        api_key_env: str = "INSIGHT_API_KEY",
        temperature: float | None = None,
        is_free: bool = True,
        fallback_model: str | None = None,
        min_seconds_between_calls: float | None = None,
        session=None,
        sleep_fn: Callable[[float], None] = time.sleep,
        time_fn: Callable[[], float] = time.monotonic,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.provider_name = provider_name
        self.api_key_env = api_key_env
        self.temperature = PROVIDER_CONFIG["temperature"] if temperature is None else temperature
        self.is_free = is_free
        env_fallback = os.environ.get("INSIGHT_FALLBACK_MODEL", "").strip()
        self.fallback_model = (fallback_model if fallback_model is not None else env_fallback).strip() or None
        if min_seconds_between_calls is not None:
            self.min_seconds_between_calls = max(0.0, float(min_seconds_between_calls))
        else:
            raw_min = os.environ.get("INSIGHT_MIN_SECONDS_BETWEEN_CALLS", "").strip()
            try:
                self.min_seconds_between_calls = max(0.0, float(raw_min)) if raw_min else 0.0
            except ValueError:
                self.min_seconds_between_calls = 0.0
        self._session = session or requests
        self._sleep = sleep_fn
        self._time = time_fn
        self._last_call_ts: float | None = None

    @staticmethod
    def _extract_error_detail(resp) -> str:
        try:
            err_body = resp.json()
            if isinstance(err_body, dict):
                err_obj = err_body.get("error")
                if isinstance(err_obj, dict) and err_obj.get("message"):
                    return str(err_obj["message"])
                if err_body.get("message"):
                    return str(err_body["message"])
        except Exception:
            pass
        return str(getattr(resp, "text", "") or "")

    @staticmethod
    def _is_tool_validation_400(status_code: int, detail: str) -> bool:
        if status_code != 400:
            return False
        lower = detail.lower()
        return ("tool call validation failed" in lower) or ("not in request.tools" in lower)

    @staticmethod
    def _extract_bad_tool_name(detail: str) -> str:
        m = re.search(r"attempted to call tool ['\"]([^'\"]+)['\"]", detail, re.IGNORECASE)
        return m.group(1) if m else "unknown"

    def _post_with_retries(
        self,
        payload: dict,
        tool_names: list[str] | None = None,
        retry_logs: list[str] | None = None,
    ) -> tuple[dict, str]:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        retry_cfg = PROVIDER_CONFIG["retry"]
        max_retries = retry_cfg["max_retries"]
        base_delay = retry_cfg["base_delay_sec"]
        max_delay = retry_cfg["max_delay_sec"]
        logs = retry_logs if retry_logs is not None else []

        allowed_str = ", ".join(tool_names) if tool_names else "(none)"
        nudge = (
            f"Call only these tools: {allowed_str}. "
            "Do not call any other tool. Write analysis as normal text."
        )

        models_to_try = [payload["model"]]
        if self.fallback_model and self.fallback_model != payload["model"]:
            models_to_try.append(self.fallback_model)

        for model_idx, active_model in enumerate(models_to_try):
            if model_idx > 0:
                logs.append(
                    f"[fallback-model] Switching from {models_to_try[0]} to "
                    f"INSIGHT_FALLBACK_MODEL={active_model} after {max_retries} retries."
                )
                self.model = active_model

            active_payload = {
                **payload,
                "model": active_model,
                "messages": list(payload["messages"]),
            }

            for attempt in range(max_retries + 1):
                if self.min_seconds_between_calls > 0 and self._last_call_ts is not None:
                    elapsed = self._time() - self._last_call_ts
                    if elapsed < self.min_seconds_between_calls:
                        self._sleep(self.min_seconds_between_calls - elapsed)
                self._last_call_ts = self._time()

                try:
                    resp = self._session.post(
                        url,
                        headers=headers,
                        json=active_payload,
                        timeout=PROVIDER_CONFIG["timeout_sec"],
                    )
                except requests.RequestException as exc:
                    if attempt < max_retries:
                        delay = min(base_delay * (2 ** attempt), max_delay)
                        logs.append(
                            f"[retry] {self.provider_name}/{active_model} connection error; "
                            f"retrying in {delay:.1f}s (retry {attempt + 1}/{max_retries})"
                        )
                        self._sleep(delay)
                        continue
                    raise ProviderError(
                        f"Connection error for {self.provider_name}: {_sanitize_error_text(exc, self._api_key)}",
                        retry_logs=logs,
                    ) from exc

                if resp.status_code in (401, 403):
                    raise ProviderAuthError(
                        f"Invalid key for {self.provider_name}, check {self.api_key_env}",
                        retry_logs=logs,
                    )

                if resp.status_code == 429 or 500 <= resp.status_code < 600:
                    max_ra = retry_cfg["max_retry_after_sec"]
                    retry_after = _parse_retry_after(resp.headers.get("Retry-After"), max_ra)
                    if retry_after is not None and retry_after > max_ra:
                        raise ProviderError(
                            f"Rate limit from {self.provider_name}: Retry-After ({retry_after:g}s) exceeds {max_ra:g}s wait cap.",
                            retry_logs=logs,
                        )
                    if attempt < max_retries:
                        delay = retry_after if retry_after is not None else min(base_delay * (2 ** attempt), max_delay)
                        if resp.status_code == 429:
                            logs.append(
                                f"[retry] {self.provider_name}/{active_model} rate limited, waiting {delay:g}s "
                                f"(retry {attempt + 1}/{max_retries})"
                            )
                        else:
                            logs.append(
                                f"[retry] {self.provider_name}/{active_model} HTTP {resp.status_code}; "
                                f"retrying in {delay:.1f}s (retry {attempt + 1}/{max_retries})"
                            )
                        self._sleep(delay)
                        continue
                    raise ProviderError(
                        f"Rate limit or server error from {self.provider_name} after "
                        f"{max_retries} retries (HTTP {resp.status_code}).",
                        retry_logs=logs,
                    )

                if resp.status_code >= 400:
                    detail = self._extract_error_detail(resp)
                    if self._is_tool_validation_400(resp.status_code, detail):
                        bad_tool = self._extract_bad_tool_name(detail)
                        if attempt < max_retries:
                            delay = min(base_delay * (2 ** attempt), max_delay)
                            logs.append(
                                f"[retry] {self.provider_name}/{active_model} HTTP 400 tool validation "
                                f"failed for '{bad_tool}'; nudging and retrying in {delay:.1f}s "
                                f"(retry {attempt + 1}/{max_retries})"
                            )
                            self._sleep(delay)
                            active_payload = {
                                **payload,
                                "model": active_model,
                                "messages": [*payload["messages"], {"role": "user", "content": nudge}],
                            }
                            continue

                        logs.append(
                            f"[retry] {self.provider_name}/{active_model} exhausted {max_retries} "
                            f"tool-validation retries for '{bad_tool}'"
                        )
                        # Try INSIGHT_FALLBACK_MODEL if configured; otherwise stop cleanly.
                        if model_idx + 1 < len(models_to_try):
                            break
                        raise ProviderError(
                            f"{self.provider_name} tool call validation failed for invalid tool "
                            f"'{bad_tool}' after {max_retries} retries.",
                            retry_logs=logs,
                        )

                    raise ProviderError(
                        f"{self.provider_name} request failed (HTTP {resp.status_code}): "
                        f"{_sanitize_error_text(detail, self._api_key)}",
                        retry_logs=logs,
                    )

                try:
                    return resp.json(), active_model
                except ValueError as exc:
                    raise ProviderError(
                        f"Invalid JSON response from {self.provider_name}.",
                        retry_logs=logs,
                    ) from exc

        raise ProviderError(f"Provider {self.provider_name} failed unexpectedly.", retry_logs=logs)

    def generate(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 4000,
    ) -> ProviderResponse:
        payload: dict = {
            "model": self.model,
            "messages": _to_openai_messages(system, messages),
            "max_tokens": max_tokens,
            "temperature": self.temperature,
        }
        openai_tools = _to_openai_tools(tools)
        if openai_tools:
            payload["tools"] = openai_tools
            payload["tool_choice"] = "auto"

        retry_logs: list[str] = []
        tool_names = [t["name"] for t in (tools or [])]
        data, used_model = self._post_with_retries(payload, tool_names=tool_names, retry_logs=retry_logs)
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(f"{self.provider_name} returned no choices.", retry_logs=retry_logs)

        choice = choices[0]
        msg = choice.get("message") or {}
        finish_reason = choice.get("finish_reason") or "stop"
        text = msg.get("content") or ""

        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            tc_id = tc.get("id") or f"call_{idx}"
            raw_args = fn.get("arguments", "{}")
            args: dict = {}
            parse_error: str | None = None

            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str):
                stripped = raw_args.strip() or "{}"
                try:
                    loaded = json.loads(stripped)
                    if isinstance(loaded, dict):
                        args = loaded
                    else:
                        parse_error = f"Tool '{name}' arguments must be a JSON object, got {type(loaded).__name__}."
                except json.JSONDecodeError as exc:
                    parse_error = f"Malformed JSON arguments for tool '{name}': {exc}."
            else:
                parse_error = f"Unsupported arguments type for tool '{name}': {type(raw_args).__name__}."

            parsed_calls.append(ToolCall(id=tc_id, name=name, args=args, parse_error=parse_error))

        if finish_reason == "length":
            stop_reason = "max_tokens"
        elif parsed_calls:
            stop_reason = "tool_use"
        else:
            stop_reason = "end"

        usage_raw = data.get("usage") or {}
        usage = TokenUsage(
            input_tokens=int(usage_raw.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage_raw.get("completion_tokens", 0) or 0),
        )
        return ProviderResponse(
            text=text,
            tool_calls=parsed_calls,
            stop_reason=stop_reason,
            usage=usage,
            model=used_model,
            retry_logs=retry_logs,
        )


class FakeProvider(LLMProvider):
    """Offline scripted provider ported to the neutral interface.

    Note: tool selections and the single typo/self-correction turn are
    SCRIPTED in Python to exercise error-handling plumbing offline; they
    do not represent autonomous LLM reasoning.
    """

    provider_name = "fake"
    is_free = True

    def __init__(self, model: str = "fake-demo-model"):
        self.model = model
        self._misspelled_once = False

    @staticmethod
    def _extract_company(objective: str) -> str:
        m = re.search(r"report on (.+?)\.?$", objective.strip(), re.IGNORECASE)
        return m.group(1).strip().rstrip(".") if m else objective.strip()

    @staticmethod
    def _gather_results(messages: list[dict]) -> tuple[dict, dict | None]:
        results = {}
        last_result = None
        pending_names: list[str] = []
        for msg in messages:
            if msg["role"] == "assistant":
                for tc in msg.get("tool_calls") or []:
                    pending_names.append(tc.name)
            elif msg["role"] == "tool_results":
                for res in msg.get("results", []):
                    name = res.get("name") or (pending_names.pop(0) if pending_names else None)
                    try:
                        payload = json.loads(res["content"])
                    except Exception:
                        payload = None
                    last_result = payload
                    if payload and "error" not in payload and name:
                        results[name] = payload
        return results, last_result

    def generate(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 4000,
    ) -> ProviderResponse:
        objective = messages[0]["content"] if messages and isinstance(messages[0].get("content"), str) else ""

        if not tools:
            report = (
                "## Executive Summary\n\n"
                "Partial research completed before reaching the maximum reasoning step limit.\n\n"
                "## Financial Health Analysis\n\n"
                "Available findings were constrained by incomplete tool execution.\n\n"
                "## Competitive Landscape & Risks\n\n"
                "See gathered tool outputs below for any partial competitor or industry data.\n\n"
                "## Investment Recommendation\n\n"
                "- **Overall Risk Rating:** **High** (incomplete due diligence)\n"
                "- **Missing Information:** Full verified tool outputs could not be completed within the iteration cap.\n\n"
                f"### Gathered Context\n\n{objective}"
            )
            return ProviderResponse(text=report, stop_reason="end", usage=TokenUsage(300, 180))

        results_so_far, last_result = self._gather_results(messages)

        if "get_company_overview" not in results_so_far:
            company = self._extract_company(objective)
            return ProviderResponse(
                tool_calls=[ToolCall(id="call_1", name="get_company_overview", args={"company_name": company})],
                stop_reason="tool_use",
                usage=TokenUsage(410, 55),
            )

        overview = results_so_far["get_company_overview"]
        industry = overview.get("industry")
        canonical = overview.get("company_name", "")

        # SCRIPTED typo turn to exercise is_error / retry plumbing offline.
        if "get_financial_metrics" not in results_so_far and not self._misspelled_once:
            self._misspelled_once = True
            typo = f"zzqx_{canonical[:1].lower()}_invalid"
            return ProviderResponse(
                tool_calls=[ToolCall(id="call_2a", name="get_financial_metrics", args={"company_name": typo})],
                stop_reason="tool_use",
                usage=TokenUsage(480, 60),
            )

        if last_result and "error" in last_result and "get_financial_metrics" not in results_so_far:
            return ProviderResponse(
                tool_calls=[ToolCall(id="call_2b", name="get_financial_metrics", args={"company_name": canonical})],
                stop_reason="tool_use",
                usage=TokenUsage(520, 60),
            )

        if "search_competitors" not in results_so_far:
            return ProviderResponse(
                tool_calls=[ToolCall(
                    id="call_3",
                    name="search_competitors",
                    args={"company_name": canonical, "industry": industry},
                )],
                stop_reason="tool_use",
                usage=TokenUsage(470, 55),
            )

        fin = results_so_far["get_financial_metrics"]
        comp = results_so_far["search_competitors"]
        growth = fin["yoy_growth_pct"]
        revenue_m = fin["revenue_usd"] / 1_000_000
        rivals = ", ".join(comp["competitors"])
        risk = "Low" if growth >= 40 else ("Medium" if growth >= 15 else "High")

        ov_id = overview.get("cite_id", 1)
        fin_id = fin.get("cite_id", 2)
        comp_id = comp.get("cite_id", 3)
        ov_text = overview.get("untrusted_text") or overview.get("overview", "")

        report = f"""## Executive Summary

{canonical} operates in the **{industry}** space [{ov_id}]. {ov_text} [{ov_id}]

## Financial Health Analysis

- **Revenue:** ~${revenue_m:,.0f}M [{fin_id}]
- **YoY Growth:** {growth}% [{fin_id}]
- **Funding Stage:** {fin['funding_stage']} [{fin_id}]
- **Last Known Valuation:** ${fin['last_valuation_usd']/1_000_000_000:,.1f}B [{fin_id}]

At {growth}% YoY growth and ${revenue_m:,.0f}M revenue at the {fin['funding_stage']} stage [{fin_id}], \
the company reports its current scale and growth rate from the retrieved metrics [{fin_id}]. Industry benchmark comparisons: no benchmark data available.

## Competitive Landscape & Risks

Primary competitors listed in {industry}: {rivals} ({len(comp['competitors'])} named competitors) [{comp_id}].

Competition among these {len(comp['competitors'])} named rivals creates product and pricing overlap in {industry} [{comp_id}].

## Investment Recommendation

- **Overall Risk Rating:** **{risk}**
- **Justification:** Based on {growth}% YoY growth [{fin_id}], {fin['funding_stage']} stage [{fin_id}], and {len(comp['competitors'])} named competitors in {industry} [{comp_id}].
"""
        return ProviderResponse(text=report, stop_reason="end", usage=TokenUsage(600, 350))


class AnthropicProvider(LLMProvider):
    """Optional Anthropic Messages API provider (only when INSIGHT_PROVIDER=anthropic)."""

    provider_name = "anthropic"
    is_free = False

    def __init__(self, api_key: str, model: str | None = None):
        import anthropic

        self._api_key = api_key
        self._client = anthropic.Anthropic(api_key=api_key)
        self._anthropic = anthropic
        self.model = model or PROVIDER_CONFIG["anthropic"]["default_model"]

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        pricing = PROVIDER_CONFIG["anthropic"]["pricing"]
        p = pricing.get(self.model, pricing["default"])
        return input_tokens * p["input"] + output_tokens * p["output"]

    @staticmethod
    def _to_anthropic_messages(messages: list[dict]) -> list[dict]:
        out = []
        for msg in messages:
            role = msg["role"]
            if role == "user":
                out.append({"role": "user", "content": msg["content"]})
            elif role == "assistant":
                blocks = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": msg["content"]})
                for tc in msg.get("tool_calls") or []:
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.args,
                    })
                out.append({"role": "assistant", "content": blocks or ""})
            elif role == "tool_results":
                blocks = []
                for res in msg.get("results", []):
                    item = {
                        "type": "tool_result",
                        "tool_use_id": res["tool_call_id"],
                        "content": res["content"],
                    }
                    if res.get("is_error"):
                        item["is_error"] = True
                    blocks.append(item)
                if msg.get("note"):
                    blocks.append({"type": "text", "text": msg["note"]})
                out.append({"role": "user", "content": blocks})
        return out

    def generate(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 4000,
    ) -> ProviderResponse:
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": self._to_anthropic_messages(messages),
        }
        if tools:
            kwargs["tools"] = tools

        try:
            resp = self._client.messages.create(**kwargs)
        except self._anthropic.AuthenticationError as exc:
            raise ProviderAuthError("Invalid key for anthropic, check ANTHROPIC_API_KEY") from exc
        except Exception as exc:
            raise ProviderError(
                f"anthropic request failed: {_sanitize_error_text(exc, self._api_key)}"
            ) from exc

        text_parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
        calls = [
            ToolCall(id=b.id, name=b.name, args=b.input if isinstance(b.input, dict) else {})
            for b in resp.content
            if getattr(b, "type", None) == "tool_use"
        ]
        raw_stop = getattr(resp, "stop_reason", "end_turn")
        if raw_stop == "max_tokens":
            stop_reason = "max_tokens"
        elif calls or raw_stop == "tool_use":
            stop_reason = "tool_use"
        else:
            stop_reason = "end"

        usage_obj = getattr(resp, "usage", None)
        usage = TokenUsage(
            input_tokens=getattr(usage_obj, "input_tokens", 0) if usage_obj else 0,
            output_tokens=getattr(usage_obj, "output_tokens", 0) if usage_obj else 0,
        )
        return ProviderResponse(
            text="\n".join(text_parts),
            tool_calls=calls,
            stop_reason=stop_reason,
            usage=usage,
        )


def build_provider(
    provider_name: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> LLMProvider:
    """Resolve provider from CLI args and environment variables; defaults to FakeProvider."""
    from tools import load_dotenv_if_present
    load_dotenv_if_present()
    env_provider = os.environ.get("INSIGHT_PROVIDER", "").strip().lower()
    env_base_url = os.environ.get("INSIGHT_BASE_URL", "").strip()
    env_model = os.environ.get("INSIGHT_MODEL", "").strip()

    chosen = (provider_name or env_provider).strip().lower()
    if not chosen:
        chosen = "openai_compat" if (base_url or env_base_url) else PROVIDER_CONFIG["default_provider"]

    if chosen == "fake":
        return FakeProvider(model=model or env_model or PROVIDER_CONFIG["fake"]["default_model"])

    if chosen == "anthropic":
        cfg = PROVIDER_CONFIG["anthropic"]
        resolved_key = api_key or os.environ.get("INSIGHT_API_KEY") or os.environ.get(cfg["api_key_env"])
        if not resolved_key:
            raise ProviderAuthError(
                f"Invalid key for anthropic, check {cfg['api_key_env']}"
            )
        return AnthropicProvider(api_key=resolved_key, model=model or env_model or cfg["default_model"])

    presets = PROVIDER_CONFIG["presets"]
    if chosen not in presets:
        known = ", ".join(["fake", *presets.keys(), "anthropic"])
        raise ProviderError(f"Unknown provider '{chosen}'. Supported providers: {known}")

    preset = presets[chosen]
    resolved_base_url = (base_url or env_base_url or preset["base_url"] or "").strip()
    if not resolved_base_url:
        raise ProviderError(f"Provider '{chosen}' requires INSIGHT_BASE_URL to be set.")

    key_env = preset["api_key_env"]
    resolved_key = (
        api_key
        or os.environ.get("INSIGHT_API_KEY")
        or (os.environ.get(key_env) if key_env else None)
    )
    if key_env and chosen != "openai_compat" and not resolved_key:
        raise ProviderAuthError(f"Invalid key for {chosen}, check {key_env}")

    resolved_model = model or env_model or preset["default_model"]
    return OpenAICompatProvider(
        base_url=resolved_base_url,
        model=resolved_model,
        api_key=resolved_key,
        provider_name=chosen,
        api_key_env=key_env or "INSIGHT_API_KEY",
        is_free=preset["is_free"],
    )
