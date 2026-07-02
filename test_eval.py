"""
test_eval.py
------------
Lightweight evaluation script (bonus requirement): runs the agent against
a couple of objectives and asserts the final report.md actually contains
every essential fact returned by the tools, so a "hallucinated" or
incomplete report would fail this check.

Run with:  python test_eval.py
"""

import json
import sys

from agent import InsightAgent
from fake_client import FakeAnthropicClient
from tools import get_company_overview, get_financial_metrics, search_competitors


def run_and_check(company: str) -> bool:
    objective = f"Run a comprehensive investment risk report on {company}."
    client = FakeAnthropicClient()
    agent = InsightAgent(client=client, model="fake-demo-model")
    report_text, stats = agent.run(objective)

    # Ground truth, pulled directly from the tools (source of truth).
    overview = json.loads(get_company_overview(company))
    financials = json.loads(get_financial_metrics(company))
    competitors = json.loads(search_competitors(overview["industry"]))

    checks = {
        "mentions company name": overview["company_name"] in report_text,
        "mentions industry": overview["industry"] in report_text,
        "mentions revenue figure (millions)": f"{financials['revenue_usd'] // 1_000_000:.0f}"
            in report_text.replace(",", ""),
        "mentions growth rate": f"{financials['yoy_growth_pct']}%" in report_text,
        "mentions funding stage": financials["funding_stage"] in report_text,
        "mentions at least one competitor": any(c in report_text for c in competitors["competitors"]),
        "has risk rating section": "Risk Rating" in report_text,
        "no tool calls left unresolved (agent didn't just echo an error)": '"error"' not in report_text,
    }

    print(f"\n--- Eval: {company} ---")
    all_pass = True
    for name, passed in checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
        all_pass = all_pass and passed

    print(f"  iterations={stats.iterations} tool_calls={stats.tool_calls} "
          f"tokens_in={stats.input_tokens} tokens_out={stats.output_tokens}")
    return all_pass


def main():
    companies = ["Notion", "Stripe", "Figma"]
    results = [run_and_check(c) for c in companies]

    print("\n=== Summary ===")
    for c, ok in zip(companies, results):
        print(f"{c}: {'PASS' if ok else 'FAIL'}")

    if all(results):
        print("\nAll evaluations passed.")
        sys.exit(0)
    else:
        print("\nSome evaluations FAILED.")
        sys.exit(1)


if __name__ == "__main__":
    main()
