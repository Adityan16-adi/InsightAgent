"""
fake_client.py
---------------
Legacy Anthropic-shaped offline stub retained for reference. The active
provider-agnostic offline backend is `FakeProvider` in `providers.py`.

IMPORTANT — SCRIPTED DEMO BEHAVIOR:
The tool sequence, misspelled company lookup, and "self-correction" in this
class are **SCRIPTED** (deterministic Python branches in `_respond`), NOT
autonomous LLM reasoning. It deliberately emits one bad `get_financial_metrics`
call so offline runs exercise error-handling plumbing.
"""

import json
import re
from types import SimpleNamespace


def _block(**kwargs):
    return SimpleNamespace(**kwargs)


class _Messages:
    def __init__(self, outer):
        self._outer = outer

    def create(self, model, max_tokens, system, messages, tools=None):
        return self._outer._respond(messages, tools=tools)


class FakeAnthropicClient:
    """Offline stand-in for anthropic.Anthropic().

    Note: all tool selections and the single typo/self-correction turn below
    are SCRIPTED in Python to exercise the agent's error-recovery plumbing;
    they do not represent real LLM reasoning.
    """

    def __init__(self):
        self.messages = _Messages(self)
        self._step = 0
        self._company_guess = None
        self._industry = None
        self._misspelled_once = False

    # -- helpers -----------------------------------------------------

    @staticmethod
    def _extract_company(objective: str) -> str:
        m = re.search(r"report on (.+?)\.?$", objective.strip(), re.IGNORECASE)
        return m.group(1).strip().rstrip(".") if m else objective.strip()

    @staticmethod
    def _last_tool_result(messages):
        for msg in reversed(messages):
            if msg["role"] == "user" and isinstance(msg["content"], list):
                for block in msg["content"]:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        return json.loads(block["content"])
        return None

    @staticmethod
    def _gather_all_results(messages):
        """Collect every successful tool_result keyed loosely by content shape,
        by walking assistant tool_use blocks paired with the following
        tool_result blocks."""
        results = {}
        pending_names = []
        for msg in messages:
            if msg["role"] == "assistant":
                for block in msg["content"]:
                    name = block.name if hasattr(block, "name") else block.get("name")
                    if name:
                        pending_names.append(name)
            elif msg["role"] == "user" and isinstance(msg["content"], list):
                for block in msg["content"]:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        name = pending_names.pop(0) if pending_names else None
                        try:
                            payload = json.loads(block["content"])
                        except Exception:
                            payload = None
                        if payload and "error" not in payload and name:
                            results[name] = payload
        return results

    def _usage(self, input_tokens, output_tokens):
        return SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)

    # -- scripted turns ------------------------------------------------

    def _respond(self, messages, tools=None):
        self._step += 1
        objective = messages[0]["content"] if isinstance(messages[0]["content"], str) else ""

        # If called without tools (iteration-cap fallback), synthesize from gathered text.
        if not tools:
            return self._respond_no_tools(objective)

        results_so_far = self._gather_all_results(messages)
        last_result = self._last_tool_result(messages)

        # Step 1: always start by looking up the company overview.
        if "get_company_overview" not in results_so_far:
            company = self._extract_company(objective)
            self._company_guess = company
            block = _block(
                type="tool_use", id="call_1",
                name="get_company_overview",
                input={"company_name": company},
            )
            return SimpleNamespace(content=[block], stop_reason="tool_use", usage=self._usage(410, 55))

        industry = results_so_far["get_company_overview"].get("industry")
        canonical = results_so_far["get_company_overview"].get("company_name", self._company_guess)
        self._industry = industry

        # Step 2: SCRIPTED mis-typed financial lookup, once, to exercise
        # `is_error` / recovery plumbing when the tool returns an error.
        if "get_financial_metrics" not in results_so_far and not self._misspelled_once:
            self._misspelled_once = True
            # Garble the name well below tools._fuzzy_lookup's 0.5 cutoff so
            # short names (e.g. Figma, Ramp) also reliably fail and trigger retry.
            typo = f"zzqx_{canonical[:1].lower()}_invalid"
            block = _block(
                type="tool_use", id="call_2a",
                name="get_financial_metrics",
                input={"company_name": typo},
            )
            return SimpleNamespace(content=[block], stop_reason="tool_use", usage=self._usage(480, 60))

        # Step 2b: last call errored -> self-correct using the canonical name.
        if last_result and "error" in last_result and "get_financial_metrics" not in results_so_far:
            block = _block(
                type="tool_use", id="call_2b",
                name="get_financial_metrics",
                input={"company_name": canonical},
            )
            return SimpleNamespace(content=[block], stop_reason="tool_use", usage=self._usage(520, 60))

        # Step 3: now that we know the industry, check competitors.
        if "search_competitors" not in results_so_far:
            block = _block(
                type="tool_use", id="call_3",
                name="search_competitors",
                input={"industry": industry},
            )
            return SimpleNamespace(content=[block], stop_reason="tool_use", usage=self._usage(470, 55))

        # Step 4: all data gathered -> synthesize final report, no more tool calls.
        overview = results_so_far["get_company_overview"]
        fin = results_so_far["get_financial_metrics"]
        comp = results_so_far["search_competitors"]

        growth = fin["yoy_growth_pct"]
        revenue_m = fin["revenue_usd"] / 1_000_000
        rivals = ", ".join(comp["competitors"])
        risk = "Low" if growth >= 40 else ("Medium" if growth >= 15 else "High")

        report = f"""## Executive Summary

{canonical} operates in the **{industry}** space. {overview['overview']}

## Financial Health Analysis

- **Revenue:** ~${revenue_m:,.0f}M
- **YoY Growth:** {growth}%
- **Funding Stage:** {fin['funding_stage']}
- **Last Known Valuation:** ${fin['last_valuation_usd']/1_000_000_000:,.1f}B

Growth of {growth}% year-over-year at this revenue scale indicates a \
{"strong, capital-efficient" if growth >= 40 else "moderate but still positive"} \
trajectory for the {fin['funding_stage']} stage.

## Competitive Landscape & Risks

Primary competitors in {industry}: {rivals}.

The market is moderately fragmented with several well-funded incumbents, which \
creates ongoing pricing and feature-parity pressure but also validates strong \
category demand.

## Investment Recommendation

- **Overall Risk Rating:** **{risk}**
- **Justification:** Based on {growth}% YoY growth, an established {fin['funding_stage']} \
funding position, and a competitive-but-not-saturated market ({len(comp['competitors'])} \
notable rivals identified).
"""
        block = _block(type="text", text=report)
        return SimpleNamespace(content=[block], stop_reason="end_turn", usage=self._usage(600, 350))

    def _respond_no_tools(self, fallback_prompt: str):
        """Synthesize a partial report when invoked without tools after MAX_ITERATIONS."""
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
            f"### Gathered Context\n\n{fallback_prompt}"
        )
        block = _block(type="text", text=report)
        return SimpleNamespace(content=[block], stop_reason="end_turn", usage=self._usage(300, 180))
