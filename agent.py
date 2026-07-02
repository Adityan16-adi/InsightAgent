"""
agent.py
--------
Core autonomous agent. Implements a ReAct-style loop directly on top of the
Anthropic Messages API's native tool-use feature (no framework):

    1. Send the conversation + tool schemas to the model.
    2. If the model returns tool_use blocks -> execute the corresponding
       local Python function(s), append the results as tool_result blocks,
       and loop back to step 1.
    3. If the model returns plain text with no tool calls -> treat that as
       the final answer and stop.

The model decides, at every turn, which tool (if any) to call next and
with what arguments -- there is no hardcoded call order.
"""

import json
import os
from dataclasses import dataclass, field

from tools import TOOL_SCHEMAS, TOOL_DISPATCH

MAX_ITERATIONS = 8          # hard cap so the agent can't loop forever
MAX_REPEATED_CALLS = 2      # same (tool, args) pair seen this many times -> abort

SYSTEM_PROMPT = """
You are InsightAgent, an autonomous venture capital research analyst.

Your objective is to investigate a company using ONLY the available tools and
produce a professional, evidence-based investment risk report.

Do not assume facts or rely on prior knowledge. Always verify information using
the provided tools before reaching conclusions.

Reason step by step:

1. Identify the target company from the user's objective.
2. Call get_company_overview to understand the company's business and industry.
3. Call get_financial_metrics to evaluate financial health.
4. Use the returned industry to call search_competitors and assess the competitive landscape.
5. Once sufficient information has been collected, STOP calling tools and generate the final report.

If a tool call returns an "error" field, carefully read the error message,
identify the cause, and correct your next tool call instead of repeating the same mistake.

When writing the final report:
- Do not simply repeat the tool outputs.
- Explain what the financial metrics imply.
- Explain how competition affects investment risk.
- Keep the report concise, professional, and suitable for a venture capital analyst.
- Base every conclusion ONLY on information returned by the tools.
- Never invent facts.

The final report must be valid Markdown with the following sections:

# Investment Risk Report

## Executive Summary

## Financial Health Analysis

## Competitive Landscape & Risks

## Investment Recommendation

Include:
- Overall Risk Rating (Low / Medium / High)
- A short justification for the rating.
"""

# Approximate public pricing (USD per token) - update to match the model in use.
_PRICING = {
    "claude-sonnet-4-6": {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000},
    "default": {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000},
}


@dataclass
class RunStats:
    iterations: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    trace: list = field(default_factory=list)  # human-readable step log

    def cost_usd(self, model: str) -> float:
        p = _PRICING.get(model, _PRICING["default"])
        return self.input_tokens * p["input"] + self.output_tokens * p["output"]


class InsightAgent:
    def __init__(self, client, model: str = "claude-sonnet-4-6"):
        """
        client: any object exposing `.messages.create(**kwargs) -> response`
                matching the Anthropic SDK response shape. Pass a real
                `anthropic.Anthropic()` client, or a stub/fake client for
                offline testing (see fake_client.py).
        """
        self.client = client
        self.model = model

    def run(self, objective: str) -> tuple[str, RunStats]:
        stats = RunStats()
        messages = [{"role": "user", "content": objective}]
        seen_calls = {}  # (tool_name, sorted_args_json) -> count

        for i in range(1, MAX_ITERATIONS + 1):
            stats.iterations = i
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1500,
                system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS,
                messages=messages,
            )

            usage = getattr(response, "usage", None)
            if usage:
                stats.input_tokens += getattr(usage, "input_tokens", 0)
                stats.output_tokens += getattr(usage, "output_tokens", 0)

            tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
            text_blocks = [b.text for b in response.content if b.type == "text"]

            if not tool_use_blocks:
                # No more tool calls -> model has produced its final answer.
                final_text = "\n".join(text_blocks).strip()
                stats.trace.append(f"[iter {i}] Final answer produced (no further tool calls).")
                return final_text, stats

            # Record the assistant turn (including tool_use blocks) before replying.
            messages.append({"role": "assistant", "content": response.content})

            tool_result_blocks = []
            for block in tool_use_blocks:
                call_key = (block.name, json.dumps(block.input, sort_keys=True))
                seen_calls[call_key] = seen_calls.get(call_key, 0) + 1

                if seen_calls[call_key] > MAX_REPEATED_CALLS:
                    # Resilience: stop an infinite retry loop on the exact same call.
                    stats.trace.append(
                        f"[iter {i}] ABORT: '{block.name}' called with identical args "
                        f"{block.input} more than {MAX_REPEATED_CALLS} times. Breaking loop."
                    )
                    result_text = json.dumps({
                        "error": "Loop guard triggered: this exact call has already "
                                 "failed repeatedly. Do not retry it again -- either "
                                 "use a different argument or finalize the report with "
                                 "the data you already have."
                    })
                else:
                    fn = TOOL_DISPATCH.get(block.name)
                    stats.tool_calls += 1
                    try:
                        if fn is None:
                            raise ValueError(f"Unknown tool '{block.name}'")
                        result_text = fn(**block.input)
                        stats.trace.append(
                            f"[iter {i}] CALL {block.name}({block.input}) -> {result_text}"
                        )
                    except Exception as exc:
                        # Resilience: never let a bad tool call crash the agent.
                        result_text = json.dumps({"error": f"Tool execution failed: {exc}"})
                        stats.trace.append(
                            f"[iter {i}] CALL {block.name}({block.input}) -> EXCEPTION: {exc}"
                        )

                tool_result_blocks.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result_text,
                })

            messages.append({"role": "user", "content": tool_result_blocks})

        # Hit MAX_ITERATIONS without a final answer -> resilient fallback.
        stats.trace.append(f"[abort] Hit MAX_ITERATIONS={MAX_ITERATIONS} without a final answer.")
        fallback = (
            "## Executive Summary\n\n"
            "_The agent could not complete the report within the allotted reasoning "
            "steps. Partial findings from tool calls are available in the run log._\n"
        )
        return fallback, stats
