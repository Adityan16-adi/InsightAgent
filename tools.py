"""
tools.py
--------
Local mock "system tools" the agent can call. These stand in for real APIs
(Crunchbase, PitchBook, web search, etc.) so the agent can be tested
deterministically without hitting rate limits or the open internet.

Each tool returns a JSON string (as real tool outputs typically would),
including an `"error"` key on failure so the agent has something concrete
to reason about and self-correct from.
"""

import json
import difflib

# ---------------------------------------------------------------------------
# Mock data
# ---------------------------------------------------------------------------

_COMPANY_DB = {
    "notion": {
        "canonical_name": "Notion",
        "industry": "productivity software",
        "overview": (
            "Notion is an all-in-one workspace application that combines notes, "
            "docs, wikis, project boards, and databases into a single collaborative "
            "canvas. It targets both individuals and teams looking to replace a "
            "patchwork of separate productivity tools."
        ),
        "financials": {
            "revenue_usd": 400_000_000,
            "yoy_growth_pct": 40,
            "funding_stage": "Series C",
            "last_valuation_usd": 10_000_000_000,
        },
    },
    "figma": {
        "canonical_name": "Figma",
        "industry": "design tools",
        "overview": (
            "Figma is a browser-based collaborative interface design tool that "
            "lets product teams design, prototype, and hand off UI work in real "
            "time from a single shared file."
        ),
        "financials": {
            "revenue_usd": 749_000_000,
            "yoy_growth_pct": 46,
            "funding_stage": "Late-stage / pre-IPO",
            "last_valuation_usd": 12_500_000_000,
        },
    },
    "stripe": {
        "canonical_name": "Stripe",
        "industry": "fintech / payments",
        "overview": (
            "Stripe provides payment-processing infrastructure and developer APIs "
            "that let businesses accept payments, manage subscriptions, and run "
            "financial operations online."
        ),
        "financials": {
            "revenue_usd": 4_000_000_000,
            "yoy_growth_pct": 25,
            "funding_stage": "Late-stage (private)",
            "last_valuation_usd": 65_000_000_000,
        },
    },
    "ramp": {
        "canonical_name": "Ramp",
        "industry": "fintech / payments",
        "overview": (
            "Ramp is a corporate card and spend-management platform that helps "
            "finance teams automate expense tracking, bill pay, and cost-saving "
            "recommendations."
        ),
        "financials": {
            "revenue_usd": 300_000_000,
            "yoy_growth_pct": 90,
            "funding_stage": "Series D",
            "last_valuation_usd": 8_100_000_000,
        },
    },
    "airtable": {
        "canonical_name": "Airtable",
        "industry": "productivity software",
        "overview": (
            "Airtable is a low-code database and app-building platform that lets "
            "teams organize work in a spreadsheet-like interface backed by a "
            "relational database."
        ),
        "financials": {
            "revenue_usd": 210_000_000,
            "yoy_growth_pct": 20,
            "funding_stage": "Series F",
            "last_valuation_usd": 11_000_000_000,
        },
    },
}

_COMPETITORS_BY_INDUSTRY = {
    "productivity software": ["Airtable", "ClickUp", "Coda", "Asana", "Monday.com"],
    "design tools": ["Sketch", "Adobe XD", "Canva", "InVision"],
    "fintech / payments": ["Adyen", "Brex", "Checkout.com", "Square"],
}


def _fuzzy_lookup(name: str):
    """Return the DB key for the closest matching company, or None."""
    key = name.strip().lower()
    if key in _COMPANY_DB:
        return key
    matches = difflib.get_close_matches(key, _COMPANY_DB.keys(), n=1, cutoff=0.5)
    return matches[0] if matches else None


# ---------------------------------------------------------------------------
# Public tool functions
# ---------------------------------------------------------------------------

def get_company_overview(company_name: str) -> str:
    """Returns a mock text description of a company's product."""
    match = _fuzzy_lookup(company_name)
    if match is None:
        return json.dumps({
            "error": f"No company found matching '{company_name}'.",
            "known_companies": [v["canonical_name"] for v in _COMPANY_DB.values()],
        })
    entry = _COMPANY_DB[match]
    return json.dumps({
        "company_name": entry["canonical_name"],
        "industry": entry["industry"],
        "overview": entry["overview"],
    })


def get_financial_metrics(company_name: str) -> str:
    """Returns a JSON string of revenue, growth rate, and funding stage."""
    match = _fuzzy_lookup(company_name)
    if match is None:
        return json.dumps({
            "error": f"No financial data found for '{company_name}'.",
            "known_companies": [v["canonical_name"] for v in _COMPANY_DB.values()],
        })
    f = _COMPANY_DB[match]["financials"]
    return json.dumps({
        "company_name": _COMPANY_DB[match]["canonical_name"],
        "revenue_usd": f["revenue_usd"],
        "yoy_growth_pct": f["yoy_growth_pct"],
        "funding_stage": f["funding_stage"],
        "last_valuation_usd": f["last_valuation_usd"],
    })


def search_competitors(industry: str) -> str:
    """Returns a list of rival companies in that space."""
    key = industry.strip().lower()
    if key not in _COMPETITORS_BY_INDUSTRY:
        close = difflib.get_close_matches(key, _COMPETITORS_BY_INDUSTRY.keys(), n=1, cutoff=0.4)
        if close:
            key = close[0]
        else:
            return json.dumps({
                "error": f"No competitor data for industry '{industry}'.",
                "known_industries": list(_COMPETITORS_BY_INDUSTRY.keys()),
            })
    return json.dumps({
        "industry": key,
        "competitors": _COMPETITORS_BY_INDUSTRY[key],
    })


# ---------------------------------------------------------------------------
# Tool schema (Anthropic tool-use format) + dispatch table
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "name": "get_company_overview",
        "description": "Get a text description of a company's product and what industry it's in.",
        "input_schema": {
            "type": "object",
            "properties": {
                "company_name": {"type": "string", "description": "Name of the company, e.g. 'Notion'"}
            },
            "required": ["company_name"],
        },
    },
    {
        "name": "get_financial_metrics",
        "description": "Get a company's revenue, YoY growth rate, and funding stage as JSON.",
        "input_schema": {
            "type": "object",
            "properties": {
                "company_name": {"type": "string", "description": "Name of the company, e.g. 'Notion'"}
            },
            "required": ["company_name"],
        },
    },
    {
        "name": "search_competitors",
        "description": "Get a list of rival companies operating in a given industry.",
        "input_schema": {
            "type": "object",
            "properties": {
                "industry": {
                    "type": "string",
                    "description": "Industry label, e.g. 'productivity software', 'design tools', 'fintech / payments'",
                }
            },
            "required": ["industry"],
        },
    },
]

TOOL_DISPATCH = {
    "get_company_overview": get_company_overview,
    "get_financial_metrics": get_financial_metrics,
    "search_competitors": search_competitors,
}
