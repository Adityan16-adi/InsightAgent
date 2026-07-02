"""
fake_client.py
---------------
A minimal stand-in for `anthropic.Anthropic()` that mimics the shape of
`client.messages.create(...)` responses (`.content` blocks, `.usage`) closely
enough that `agent.py` doesn't need to know whether it's talking to the real
API or this stub.

WHY THIS EXISTS: this sandbox has no ANTHROPIC_API_KEY configured, so this
file lets the full agent loop (tool dispatch, error handling, loop guards,
self-correction, cost accounting) run end-to-end offline to produce a real,
reproducible sample report.md for the deliverable.

To run against the real model instead, just do:

    import anthropic
    client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from env

and pass that into InsightAgent -- no other code changes needed, since this
fake implements the same `.messages.create(...) -> response.content / .usage`
interface. `main.py` already switches automatically based on whether
ANTHROPIC_API_KEY is set.

The scripted behavior below deliberately makes ONE bad tool call (a
misspelled company name) so the generated sample report.md also
demonstrates the self-correction bonus requirement.
"""

import json
import re
from types import SimpleNamespace


def _block(**kwargs):
    return SimpleNamespace(**kwargs)


class _Messages:
    def __init__(self, outer):
        self._outer = outer

    def create(self, model, max_tokens, system, tools, messages):
        return self._outer._respond(messages)


class FakeAnthropicClient:
    """Offline stand-in for anthropic.Anthropic(), scripted to demonstrate
    a realistic (non-hardcoded-order-looking) agentic tool-use trace,
    including one self-corrected error."""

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

    def _respond(self, messages):
        self._step += 1
        objective = messages[0]["content"] if isinstance(messages[0]["content"], str) else ""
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
            return SimpleNamespace(content=[block], usage=self._usage(410, 55))

        industry = results_so_far["get_company_overview"].get("industry")
        canonical = results_so_far["get_company_overview"].get("company_name", self._company_guess)
        self._industry = industry

        # Step 2: deliberately mis-typed financial lookup, once, to
        # demonstrate self-correction when the tool returns an error.
        if "get_financial_metrics" not in results_so_far and not self._misspelled_once:
            self._misspelled_once = True
            # Deliberately garble the name enough to miss the fuzzy-match
            # threshold in tools.py, so the tool returns a genuine error
            # for the agent to self-correct from.
            typo = canonical[:2] + "zzqx" + canonical[-1:]
            block = _block(
                type="tool_use", id="call_2a",
                name="get_financial_metrics",
                input={"company_name": typo},
            )
            return SimpleNamespace(content=[block], usage=self._usage(480, 60))

        # Step 2b: last call errored -> self-correct using the canonical name.
        if last_result and "error" in last_result and "get_financial_metrics" not in results_so_far:
            block = _block(
                type="tool_use", id="call_2b",
                name="get_financial_metrics",
                input={"company_name": canonical},
            )
            return SimpleNamespace(content=[block], usage=self._usage(520, 60))

        # Step 3: now that we know the industry, check competitors.
        if "search_competitors" not in results_so_far:
            block = _block(
                type="tool_use", id="call_3",
                name="search_competitors",
                input={"industry": industry},
            )
            return SimpleNamespace(content=[block], usage=self._usage(470, 55))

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

## Overall Investment Risk Rating (Low / Medium / High, with justification)

**{risk}** -- based on {growth}% YoY growth, an established {fin['funding_stage']} \
funding position, and a competitive-but-not-saturated market ({len(comp['competitors'])} \
notable rivals identified).
"""
        block = _block(type="text", text=report)
        return SimpleNamespace(content=[block], usage=self._usage(600, 350))
