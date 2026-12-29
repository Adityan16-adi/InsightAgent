"""
tools.py
--------
Market-research tools behind a unified DataSource interface:

  - MockDataSource (ALWAYS default, even if TAVILY_API_KEY is set):
      Wraps the offline local company DB (Notion, Figma, Stripe, Ramp, Airtable).
  - TavilyDataSource (used ONLY when --live-data / set_live_data_mode(True) is set):
      Queries Tavily Search API (POST https://api.tavily.com/search) with
      Authorization: Bearer <TAVILY_API_KEY>, timeout, and 429/5xx retry/backoff.

Every tool result returns JSON containing `"source"`, `"retrieved_at"` (UTC ISO),
and `"data_mode"` (`"MOCK"` or `"LIVE"`), and wraps web/narrative content under
`"untrusted_text"` so the agent separates evidence from instructions.
"""

from datetime import datetime, timezone
import difflib
from email.utils import parsedate_to_datetime
import json
import os
import re
import time
from typing import Callable

import requests

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
TAVILY_TIMEOUT_SEC = 15
_RETRY_CFG = {
    "max_retries": 3,
    "base_delay_sec": 1.0,
    "max_delay_sec": 16.0,
}

# ---------------------------------------------------------------------------
# Mock data (offline fallback)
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

_SCALE = {"m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}

_MONEY_VAL_PAT = r"\$\s*([\d,]+(?:\.\d+)?)\s*(billion|million|bn|mn|[bm])\b"
_RANGE_SUFFIX_PAT = r"(?:\s*[-–to]+\s*\$?\s*([\d,]+(?:\.\d+)?)\s*(billion|million|bn|mn|[bm])\b)?"

_REVENUE_PATTERNS = [
    # e.g. "revenue of $865M", "ARR reached $750M", "revenue $830M-$1.2B"
    re.compile(
        rf"(?:annual\s+recurring\s+revenue|revenue|arr|sales)\s*(?:of|at|reached|hit|:|is|was|between)?\s*{_MONEY_VAL_PAT}{_RANGE_SUFFIX_PAT}",
        re.IGNORECASE,
    ),
    # e.g. "$750M ARR", "$600M in revenue", "$830M-$1.2B annual revenue"
    re.compile(
        rf"{_MONEY_VAL_PAT}{_RANGE_SUFFIX_PAT}\s*(?:in\s+|annual\s+)?(?:arr|revenue|annual\s+recurring\s+revenue)\b",
        re.IGNORECASE,
    ),
]

_VALUATION_PATTERNS = [
    # e.g. "valued at $11B", "valuation of $12B"
    re.compile(
        rf"val(?:ued|uation)\s*(?:at|of|:|is|was|around)?\s*{_MONEY_VAL_PAT}{_RANGE_SUFFIX_PAT}",
        re.IGNORECASE,
    ),
    # e.g. "$12B valuation"
    re.compile(
        rf"{_MONEY_VAL_PAT}{_RANGE_SUFFIX_PAT}\s*valuation\b",
        re.IGNORECASE,
    ),
]

_DATE_PAT = re.compile(
    r"\b(?:Q[1-4]\s+20\d{2}|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+20\d{2}|20\d{2}-\d{2}-\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
_NOISE_DATE_PAT = re.compile(
    r"(?:\bfounded\s+(?:in\s+)?20\d{2}\b|\bHQ\b[^.;\n]{0,30}\b20\d{2}\b|\bupdated\s+(?:[A-Za-z]+\s+)?20\d{2}\b)",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(20\d{2})\b")


_DOTENV_ENABLED = True


def set_dotenv_enabled(enabled: bool) -> None:
    """Enable or disable reading .env (disabled during hermetic unit tests)."""
    global _DOTENV_ENABLED
    _DOTENV_ENABLED = bool(enabled)


def load_dotenv_if_present(path: str = ".env") -> None:
    """Load simple KEY=VALUE lines from .env without overriding existing env vars."""
    if not _DOTENV_ENABLED or not os.path.isfile(path):
        return
    try:
        with open(path, encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and val:
                    os.environ.setdefault(key, val)
    except OSError:
        pass


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sanitize_secret(text: str, secret: str | None) -> str:
    """Ensure API keys never leak into error payloads, logs, or exceptions."""
    cleaned = " ".join(str(text).split())
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned[:240]


def _parse_retry_after(header_value: str | None, max_delay: float) -> float | None:
    if not header_value:
        return None
    raw = header_value.strip()
    try:
        return max(0.0, min(float(raw), max_delay))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        return max(0.0, min(dt.timestamp() - time.time(), max_delay))
    except Exception:
        return None


def _extract_nearby_date(text: str, start: int, end: int, item: dict) -> str | None:
    """Extract a date only from the same clause within ~60 chars of the figure,
    ignoring Founded/HQ/updated noise and dates attached to other figures."""
    clause_start = max(0, start - 60)
    for sep in (".", ";", "\n", "!", "?"):
        idx = text.rfind(sep, clause_start, start)
        if idx != -1:
            clause_start = max(clause_start, idx + 1)

    # Also stop backward at any earlier dollar figure so "2019: $3M ARR" never leaks to "$600M".
    prev_dollar = text.rfind("$", clause_start, start)
    if prev_dollar != -1:
        after_prev = re.search(r"\$\s*[\d,.]+\s*(?:billion|million|bn|mn|[bm])?(?:\s*arr)?", text[prev_dollar:start], re.IGNORECASE)
        if after_prev:
            clause_start = max(clause_start, prev_dollar + after_prev.end())

    clause_end = min(len(text), end + 60)
    for sep in (".", ";", "\n", "!", "?"):
        idx = text.find(sep, end, clause_end)
        if idx != -1:
            clause_end = min(clause_end, idx)

    clause = _NOISE_DATE_PAT.sub(" ", text[clause_start:clause_end])
    m = _DATE_PAT.search(clause)
    if m:
        return m.group(0)
    pub = item.get("published_date")
    if pub:
        return str(pub)
    return None


def _extract_year(date_str: str | None) -> int | None:
    if not date_str:
        return None
    m = _YEAR_RE.search(str(date_str))
    return int(m.group(1)) if m else None


def detect_source_conflicts_and_history(items: list[dict]) -> tuple[list[dict], list[dict]]:
    """Detect current metric conflicts (>5% spread) and separate 2+ year old historical values."""
    conflicts: list[dict] = []
    all_historical: list[dict] = []
    metric_groups = (("revenue", _REVENUE_PATTERNS), ("valuation", _VALUATION_PATTERNS))

    for metric, patterns in metric_groups:
        per_source_best: dict[str, dict] = {}
        for item in items:
            text = item.get("untrusted_text", "")
            src = item.get("source") or item.get("url") or "unknown"
            candidates_for_item: list[dict] = []

            for pat in patterns:
                for matched in pat.finditer(text):
                    num1 = float(matched.group(1).replace(",", ""))
                    unit1 = matched.group(2).lower()
                    usd1 = num1 * _SCALE[unit1]
                    val_str = f"${matched.group(1)}{matched.group(2)}"

                    if matched.group(3) and matched.group(4):
                        num2 = float(matched.group(3).replace(",", ""))
                        unit2 = matched.group(4).lower()
                        usd2 = num2 * _SCALE[unit2]
                        usd = (usd1 + usd2) / 2.0
                        val_str = f"{val_str}-${matched.group(3)}{matched.group(4)}"
                    else:
                        usd = usd1

                    if metric == "revenue" and "arr" in matched.group(0).lower():
                        val_str = f"{val_str} ARR"

                    date_str = _extract_nearby_date(text, matched.start(), matched.end(), item)
                    year = _extract_year(date_str)
                    entry = {
                        "value": val_str,
                        "usd": usd,
                        "source": src,
                        "year": year,
                    }
                    if date_str:
                        entry["date"] = date_str
                    candidates_for_item.append(entry)

            if not candidates_for_item:
                continue
            # Keep one value per source per metric: the most recent dated one.
            best = max(candidates_for_item, key=lambda c: (c["year"] or 0, c["usd"]))
            prev = per_source_best.get(src)
            if prev is None or (best["year"] or 0) > (prev["year"] or 0):
                per_source_best[src] = best

        observed = list(per_source_best.values())
        if not observed:
            continue

        dated_years = [o["year"] for o in observed if o["year"] is not None]
        newest_year = max(dated_years) if dated_years else None

        current_vals = []
        hist_vals = []
        for o in observed:
            rec = {"value": o["value"], "source": o["source"]}
            if "date" in o:
                rec["date"] = o["date"]
            if newest_year is not None and o["year"] is not None and (newest_year - o["year"]) >= 2:
                rec["historical"] = True
                hist_vals.append(rec)
                all_historical.append({"metric": metric, **rec})
            else:
                current_vals.append((o["usd"], rec))

        if len(current_vals) >= 2:
            vals = [u for u, _ in current_vals]
            hi, lo = max(vals), min(vals)
            if hi > 0 and (hi - lo) / hi > 0.05:
                conflict_entry: dict = {
                    "metric": metric,
                    "values": [r for _, r in current_vals],
                }
                if hist_vals:
                    conflict_entry["historical"] = hist_vals
                conflicts.append(conflict_entry)

    return conflicts, all_historical


def detect_source_conflicts(items: list[dict]) -> list[dict]:
    """Backward-compatible wrapper returning conflicts (with historical separated)."""
    conflicts, _ = detect_source_conflicts_and_history(items)
    return conflicts


class DataSource:
    """Common interface for market-research data backends."""

    data_mode: str = "MOCK"

    def search_company(self, name: str) -> dict:
        raise NotImplementedError

    def company_news(self, name: str, days: int = 30, max_results: int = 5) -> dict:
        raise NotImplementedError

    def financial_metrics(self, name: str) -> dict:
        raise NotImplementedError

    def search_competitors(self, company_name: str = "", industry: str = "") -> dict:
        raise NotImplementedError

    def web_search(self, query: str, max_results: int = 5) -> dict:
        raise NotImplementedError


class MockDataSource(DataSource):
    """Offline deterministic mock database (default when TAVILY_API_KEY is unset)."""

    data_mode = "MOCK"

    @staticmethod
    def _fuzzy_lookup(name: str):
        key = name.strip().lower()
        if key in _COMPANY_DB:
            return key
        matches = difflib.get_close_matches(key, _COMPANY_DB.keys(), n=1, cutoff=0.5)
        return matches[0] if matches else None

    def search_company(self, name: str) -> dict:
        retrieved_at = utc_now_iso()
        match = self._fuzzy_lookup(name)
        if match is None:
            return {
                "status": "data_not_found",
                "error": f"No company found matching '{name}'.",
                "known_companies": [v["canonical_name"] for v in _COMPANY_DB.values()],
                "source": "mock_db",
                "retrieved_at": retrieved_at,
                "data_mode": self.data_mode,
            }
        entry = _COMPANY_DB[match]
        return {
            "status": "ok",
            "company_name": entry["canonical_name"],
            "industry": entry["industry"],
            "untrusted_text": entry["overview"],
            "source": "mock_db",
            "retrieved_at": retrieved_at,
            "data_mode": self.data_mode,
        }

    def financial_metrics(self, name: str) -> dict:
        retrieved_at = utc_now_iso()
        match = self._fuzzy_lookup(name)
        if match is None:
            return {
                "status": "data_not_found",
                "error": f"No financial data found for '{name}'.",
                "known_companies": [v["canonical_name"] for v in _COMPANY_DB.values()],
                "source": "mock_db",
                "retrieved_at": retrieved_at,
                "data_mode": self.data_mode,
            }
        f = _COMPANY_DB[match]["financials"]
        return {
            "status": "ok",
            "company_name": _COMPANY_DB[match]["canonical_name"],
            "revenue_usd": f["revenue_usd"],
            "yoy_growth_pct": f["yoy_growth_pct"],
            "funding_stage": f["funding_stage"],
            "last_valuation_usd": f["last_valuation_usd"],
            "source": "mock_db",
            "retrieved_at": retrieved_at,
            "data_mode": self.data_mode,
        }

    def search_competitors(self, company_name: str = "", industry: str = "") -> dict:
        retrieved_at = utc_now_iso()
        key = industry.strip().lower()
        if not key and company_name.strip():
            match = self._fuzzy_lookup(company_name)
            if match:
                key = _COMPANY_DB[match]["industry"]
        if key not in _COMPETITORS_BY_INDUSTRY:
            close = difflib.get_close_matches(key, _COMPETITORS_BY_INDUSTRY.keys(), n=1, cutoff=0.4)
            if close:
                key = close[0]
            else:
                return {
                    "status": "data_not_found",
                    "error": f"No competitor data for company '{company_name}' / industry '{industry}'.",
                    "known_industries": list(_COMPETITORS_BY_INDUSTRY.keys()),
                    "source": "mock_db",
                    "retrieved_at": retrieved_at,
                    "data_mode": self.data_mode,
                }
        return {
            "status": "ok",
            "company_name": company_name.strip() or None,
            "industry": key,
            "competitors": _COMPETITORS_BY_INDUSTRY[key],
            "source": "mock_db",
            "retrieved_at": retrieved_at,
            "data_mode": self.data_mode,
        }

    def company_news(self, name: str, days: int = 30, max_results: int = 5) -> dict:
        return {
            "status": "data_not_found",
            "company_name": name.strip(),
            "results": [],
            "message": "No live news feed in MOCK DATA mode; set TAVILY_API_KEY for live news.",
            "source": "mock_db",
            "retrieved_at": utc_now_iso(),
            "data_mode": self.data_mode,
        }

    def web_search(self, query: str, max_results: int = 5) -> dict:
        return {
            "status": "data_not_found",
            "error": "TAVILY_API_KEY is not set; live web search is unavailable in MOCK DATA mode.",
            "query": query,
            "source": "mock_db",
            "retrieved_at": utc_now_iso(),
            "data_mode": self.data_mode,
        }


class TavilyDataSource(DataSource):
    """Live web & news data source backed by Tavily Search API."""

    data_mode = "LIVE"

    def __init__(
        self,
        api_key: str | None = None,
        session=None,
        sleep_fn: Callable[[float], None] = time.sleep,
        timeout_sec: float = TAVILY_TIMEOUT_SEC,
    ):
        self._explicit_key = api_key
        self._session = session or requests
        self._sleep = sleep_fn
        self._timeout = timeout_sec

    def _get_api_key(self) -> str:
        load_dotenv_if_present()
        if self._explicit_key is not None:
            return self._explicit_key.strip()
        return os.environ.get("TAVILY_API_KEY", "").strip()

    def _query_tavily(
        self,
        query: str,
        topic: str = "general",
        max_results: int = 5,
        days: int | None = None,
    ) -> dict:
        retrieved_at = utc_now_iso()
        api_key = self._get_api_key()
        if not api_key:
            return {
                "status": "error",
                "error": "TAVILY_API_KEY is not set; live search cannot run.",
                "source": "tavily_api",
                "retrieved_at": retrieved_at,
                "data_mode": self.data_mode,
            }

        payload: dict = {
            "query": query,
            "topic": topic,
            "search_depth": "basic",
            "max_results": max(1, min(int(max_results), 10)),
            "include_answer": False,
            "include_raw_content": False,
        }
        if topic == "news" and days is not None:
            payload["days"] = max(1, int(days))

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        max_retries = _RETRY_CFG["max_retries"]
        base_delay = _RETRY_CFG["base_delay_sec"]
        max_delay = _RETRY_CFG["max_delay_sec"]

        resp = None
        for attempt in range(max_retries + 1):
            try:
                resp = self._session.post(
                    TAVILY_SEARCH_URL,
                    headers=headers,
                    json=payload,
                    timeout=self._timeout,
                )
            except requests.Timeout as exc:
                if attempt < max_retries:
                    self._sleep(min(base_delay * (2 ** attempt), max_delay))
                    continue
                return {
                    "status": "error",
                    "error": f"Tavily request timed out: {sanitize_secret(exc, api_key)}",
                    "source": "tavily_api",
                    "retrieved_at": retrieved_at,
                    "data_mode": self.data_mode,
                }
            except requests.RequestException as exc:
                if attempt < max_retries:
                    self._sleep(min(base_delay * (2 ** attempt), max_delay))
                    continue
                return {
                    "status": "error",
                    "error": f"Tavily request failed: {sanitize_secret(exc, api_key)}",
                    "source": "tavily_api",
                    "retrieved_at": retrieved_at,
                    "data_mode": self.data_mode,
                }

            if resp.status_code in (401, 403):
                return {
                    "status": "error",
                    "error": "Invalid TAVILY_API_KEY; check your .env or environment variable.",
                    "source": "tavily_api",
                    "retrieved_at": retrieved_at,
                    "data_mode": self.data_mode,
                }

            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                if attempt < max_retries:
                    retry_after = _parse_retry_after(resp.headers.get("Retry-After"), max_delay)
                    delay = retry_after if retry_after is not None else min(base_delay * (2 ** attempt), max_delay)
                    self._sleep(delay)
                    continue
                return {
                    "status": "error",
                    "error": f"Tavily API failed after {max_retries} retries (HTTP {resp.status_code}).",
                    "source": "tavily_api",
                    "retrieved_at": retrieved_at,
                    "data_mode": self.data_mode,
                }

            if resp.status_code >= 400:
                return {
                    "status": "error",
                    "error": f"Tavily API error (HTTP {resp.status_code}).",
                    "source": "tavily_api",
                    "retrieved_at": retrieved_at,
                    "data_mode": self.data_mode,
                }
            break

        try:
            data = resp.json()
        except ValueError:
            return {
                "status": "error",
                "error": "Tavily returned malformed JSON.",
                "source": "tavily_api",
                "retrieved_at": retrieved_at,
                "data_mode": self.data_mode,
            }

        raw_results = data.get("results") or []
        if not raw_results:
            return {
                "status": "data_not_found",
                "query": query,
                "results": [],
                "source": "tavily_api",
                "retrieved_at": retrieved_at,
                "data_mode": self.data_mode,
            }

        items = []
        for r in raw_results:
            url = r.get("url") or "tavily_api"
            title = r.get("title", "")
            content = r.get("content", "")
            wrapped = f"{title}\n{content}".strip() if title else content
            entry = {
                "title": title,
                "url": url,
                "source": url,
                "retrieved_at": retrieved_at,
                "data_mode": self.data_mode,
                "untrusted_text": wrapped,
            }
            if r.get("published_date"):
                entry["published_date"] = r["published_date"]
            items.append(entry)

        out: dict = {
            "status": "ok",
            "query": query,
            "retrieved_at": retrieved_at,
            "data_mode": self.data_mode,
            "results": items,
        }
        conflicts, historical = detect_source_conflicts_and_history(items)
        if conflicts:
            out["conflicts"] = conflicts
        if historical:
            out["historical"] = historical
        return out

    def web_search(self, query: str, max_results: int = 5) -> dict:
        return self._query_tavily(query=query, topic="general", max_results=max_results)

    def company_news(self, name: str, days: int = 30, max_results: int = 5) -> dict:
        res = self._query_tavily(
            query=f"{name.strip()} company funding revenue product news",
            topic="news",
            max_results=max_results,
            days=days,
        )
        res["company_name"] = name.strip()
        return res

    def search_company(self, name: str) -> dict:
        res = self._query_tavily(
            query=f"{name.strip()} company overview product business model industry",
            topic="general",
            max_results=4,
        )
        res["company_name"] = name.strip()
        return res

    def financial_metrics(self, name: str) -> dict:
        res = self._query_tavily(
            query=f"{name.strip()} annual revenue ARR valuation funding round YoY growth",
            topic="general",
            max_results=5,
        )
        res["company_name"] = name.strip()
        return res

    def search_competitors(self, company_name: str = "", industry: str = "") -> dict:
        terms = " ".join(part for part in (company_name.strip(), industry.strip()) if part)
        query = f"{terms} competitors alternatives".strip()
        res = self._query_tavily(
            query=query,
            topic="general",
            max_results=5,
        )
        if company_name.strip():
            res["company_name"] = company_name.strip()
        if industry.strip():
            res["industry"] = industry.strip()
        return res


_LIVE_DATA_FLAG = False


def set_live_data_mode(enabled: bool) -> None:
    """Explicitly enable/disable LIVE DATA mode (controlled by CLI --live-data)."""
    global _LIVE_DATA_FLAG
    _LIVE_DATA_FLAG = bool(enabled)


def get_data_mode() -> str:
    """Return 'LIVE' ONLY when --live-data is enabled; otherwise always 'MOCK'."""
    return "LIVE" if _LIVE_DATA_FLAG else "MOCK"


def get_data_source(live_data: bool | None = None, session=None) -> DataSource:
    """Return the active DataSource instance (MockDataSource unless --live-data)."""
    use_live = live_data if live_data is not None else _LIVE_DATA_FLAG
    if use_live:
        return TavilyDataSource(session=session)
    return MockDataSource()


# ---------------------------------------------------------------------------
# Public tool functions (JSON strings for tool dispatch)
# ---------------------------------------------------------------------------

def get_company_overview(company_name: str, session=None) -> str:
    return json.dumps(get_data_source(session=session).search_company(company_name))


def get_financial_metrics(company_name: str, session=None) -> str:
    return json.dumps(get_data_source(session=session).financial_metrics(company_name))


def search_competitors(company_name: str = "", industry: str = "", session=None) -> str:
    return json.dumps(
        get_data_source(session=session).search_competitors(company_name=company_name, industry=industry)
    )


def web_search(query: str, max_results: int = 5, session=None) -> str:
    return json.dumps(get_data_source(session=session).web_search(query, max_results=max_results))


def get_company_news(company_name: str, days: int = 30, max_results: int = 5, session=None) -> str:
    return json.dumps(
        get_data_source(session=session).company_news(company_name, days=days, max_results=max_results)
    )


# ---------------------------------------------------------------------------
# Tool schema (neutral tool-use format) + dispatch table
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "name": "get_company_overview",
        "description": "Get a company's product description and industry (live web search when TAVILY_API_KEY is set, otherwise offline mock DB).",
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
        "description": "Get a company's revenue, YoY growth rate, valuation, and funding stage.",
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
        "description": "Get rival companies and alternatives competing with the target company.",
        "input_schema": {
            "type": "object",
            "properties": {
                "company_name": {"type": "string", "description": "Name of the target company, e.g. 'Notion'"},
                "industry": {
                    "type": "string",
                    "description": "Optional industry label, e.g. 'productivity software', 'design tools', 'fintech / payments'",
                },
            },
            "required": ["company_name"],
        },
    },
    {
        "name": "web_search",
        "description": "Search the live web via Tavily for up-to-date company, funding, or market facts.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Specific search query"},
                "max_results": {"type": "integer", "description": "Maximum results (1-10, default 5)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_company_news",
        "description": "Look up recent news articles about a company via Tavily news search.",
        "input_schema": {
            "type": "object",
            "properties": {
                "company_name": {"type": "string", "description": "Name of the company"},
                "days": {"type": "integer", "description": "Lookback window in days (default 30)"},
                "max_results": {"type": "integer", "description": "Maximum articles (1-10, default 5)"},
            },
            "required": ["company_name"],
        },
    },
]

_MOCK_ONLY_TOOL_NAMES = {"get_company_overview", "get_financial_metrics", "search_competitors"}


def get_tool_schemas(data_mode: str | None = None) -> list[dict]:
    """Return tool schemas appropriate for the active data mode."""
    mode = data_mode or get_data_mode()
    if mode == "MOCK":
        return [s for s in TOOL_SCHEMAS if s["name"] in _MOCK_ONLY_TOOL_NAMES]
    return list(TOOL_SCHEMAS)


TOOL_DISPATCH = {
    "get_company_overview": get_company_overview,
    "get_financial_metrics": get_financial_metrics,
    "search_competitors": search_competitors,
    "web_search": web_search,
    "get_company_news": get_company_news,
}
