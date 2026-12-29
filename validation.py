"""
validation.py
-------------
Strict post-generation report validators shared by `agent.py` (live
validate-and-retry) and `test_eval.py` (offline and live evaluations).
"""

import json
import re

_UNIT_MULTIPLIERS = {
    "k": 1_000,
    "thousand": 1_000,
    "m": 1_000_000,
    "mn": 1_000_000,
    "million": 1_000_000,
    "b": 1_000_000_000,
    "bn": 1_000_000_000,
    "billion": 1_000_000_000,
    "t": 1_000_000_000_000,
    "trillion": 1_000_000_000_000,
}

_UNICODE_SPACES_RE = re.compile(r"[\s\u00a0\u1680\u2000-\u200b\u202f\u205f\u3000]+")
_UNICODE_DASHES_RE = re.compile(r"[\u2010-\u2015\u2212]")

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])(\d[\d,]*(?:\.\d+)?)(?![A-Za-z0-9_.])")
_MONEY_RE = re.compile(
    r"(?:\$\s*([\d,]+(?:\.\d+)?)\s*(thousand|million|billion|trillion|bn|mn|[kmbt])?(?![A-Za-z0-9])"
    r"|([\d,]+(?:\.\d+)?)\s*(thousand|million|billion|trillion|bn|mn|[KMBT])\b)",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"([\d,]+(?:\.\d+)?)\s*(?:%|percent\b)", re.IGNORECASE)
_CITATION_RE = re.compile(r"\[(\d+)\]")

_METADATA_KEYS = {
    "source",
    "retrieved_at",
    "url",
    "published_date",
    "data_mode",
    "original_chars",
    "truncated",
    "status",
}

_EVALUATIVE_CLAIM_REQUIREMENTS = {
    "capital-efficient": ("profit", "margin", "burn", "cash flow", "ebitda", "net income"),
    "fragmented": ("market share", "hhi", "concentration", "fragmented"),
    "well-funded": ("raised $", "funding raised", "total funding", "venture funding", "well-funded"),
    "market leader": ("market share", "#1", "largest share", "market leader"),
    "dominant": ("market share", "dominant"),
    "strong": ("strong",),
    "robust": ("robust",),
}


BODY_REQUIRED_SECTIONS = (
    "## Executive Summary",
    "## Financial Health Analysis",
    "## Competitive Landscape & Risks",
    "## Investment Recommendation",
)


def normalize_model_output(text: str) -> str:
    """Normalize non-breaking hyphens (U+2011) and narrow/NBSP spaces (U+202F, U+00A0)."""
    return text.replace("\u2011", "-").replace("\u202f", " ").replace("\u00a0", " ")


def normalize_text(text: str) -> str:
    """Normalize Unicode spaces/hyphens and collapse whitespace for matching."""
    text = _UNICODE_DASHES_RE.sub("-", text)
    text = _UNICODE_SPACES_RE.sub(" ", text)
    return text.strip()


def _format_num(n: float) -> str:
    if n == int(n):
        return str(int(n))
    return f"{n:.4g}"


def _extract_tool_numbers(
    tool_outputs: list[dict],
    include_truncated: bool = False,
) -> tuple[set[float], set[float]]:
    """Return (all_grounded_numbers, numeric_metric_numbers) from non-error tool outputs."""
    grounded: set[float] = set()
    metric_nums: set[float] = set()

    def _walk_string(raw_str: str):
        norm = normalize_text(raw_str)
        norm = re.sub(r"https?://\S+", " ", norm)
        norm = re.sub(r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}Z?)?\b", " ", norm)

        for m in _MONEY_RE.finditer(norm):
            num_str = m.group(1) or m.group(3)
            unit = (m.group(2) or m.group(4) or "").lower()
            val = float(num_str.replace(",", ""))
            mult = _UNIT_MULTIPLIERS.get(unit, 1)
            scaled = float(val * mult)
            grounded.add(scaled)
            metric_nums.add(scaled)

        for match in _NUMBER_RE.findall(norm):
            val = float(match.replace(",", ""))
            grounded.add(val)
            metric_nums.add(val)

    def _walk(obj, key: str | None = None):
        if key in _METADATA_KEYS:
            return
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            val = float(obj)
            grounded.add(val)
            metric_nums.add(val)
        elif isinstance(obj, str):
            _walk_string(obj)
        elif isinstance(obj, list):
            grounded.add(float(len(obj)))
            for item in obj:
                _walk(item)
        elif isinstance(obj, dict):
            for k, val in obj.items():
                _walk(val, key=k)

    for rec in tool_outputs:
        if rec.get("is_error"):
            continue
        raw = rec.get("full_output", rec.get("output", "")) if include_truncated else rec.get("output", "")
        try:
            _walk(json.loads(raw))
        except Exception:
            _walk_string(raw)
    return grounded, metric_nums


def _decimal_places(num_str: str) -> int:
    clean = num_str.replace(",", "")
    if "." not in clean:
        return 0
    return len(clean.split(".", 1)[1])


def _within_rounding(
    target: float,
    expected: float,
    decimals: int,
    multiplier: float,
    allow_rel: bool = True,
) -> bool:
    half_step = 0.5 * (10 ** -decimals) * multiplier
    rel_tol = max(1e-6, 0.015 * abs(expected)) if (allow_rel and multiplier > 1) else 1e-6
    return abs(target - expected) <= max(half_step, rel_tol)


def _match_grounded_or_derived(
    value: float,
    num_str: str,
    multiplier: float,
    grounded: set[float],
    metric_nums: set[float],
    is_percent: bool = False,
) -> tuple[bool, str | None]:
    decimals = _decimal_places(num_str)
    target = value * multiplier

    for g in grounded:
        if _within_rounding(target, g, decimals, multiplier):
            return True, None
        if multiplier == 1:
            for scale in (1_000, 1_000_000, 1_000_000_000):
                if _within_rounding(value * scale, g, decimals, scale):
                    return True, None

    nums = sorted(metric_nums, reverse=True)
    for a in nums:
        for b in nums:
            candidates = []
            if b != 0:
                candidates.append(("/", a / b))
                if is_percent:
                    candidates.append(("%", 100.0 * a / b))
            candidates.extend([
                ("*", a * b),
                ("+", a + b),
                ("-", a - b),
            ])
            for op, res in candidates:
                if _within_rounding(target, res, decimals, multiplier, allow_rel=False):
                    if op == "%":
                        expr = f"100 * {_format_num(a)} / {_format_num(b)} = {_format_num(res)}"
                    else:
                        expr = f"{_format_num(a)} {op} {_format_num(b)} = {_format_num(res)}"
                    return True, f"derived: {expr}"

    return False, None


def _strip_non_claim_regions(report_text: str) -> str:
    """Exclude ## Sources, banner/header lines, ISO dates, list numbers, and [N] citations."""
    text = report_text
    # Exclude ## Sources section entirely.
    if "## Sources" in text:
        text = text.split("## Sources", 1)[0]

    # Exclude document banner/header block if full saved report wrapper is passed.
    if text.lstrip().startswith("# Investment Risk Report") and "\n---\n" in text:
        text = text.split("\n---\n", 1)[1]

    cleaned_lines = []
    for line in text.splitlines():
        norm_line = normalize_text(line)
        if re.match(r"^(?:\*\*)?LLM:\s*", norm_line):
            continue
        if norm_line.startswith("> **Warning:") or norm_line.startswith("**Objective:**"):
            continue
        if norm_line == "*Generated by InsightAgent*":
            continue
        # Strip markdown ordered list prefix (e.g. "1. **Product overlap**")
        norm_line = re.sub(r"^\s*\d+\.\s+", "", norm_line)
        cleaned_lines.append(norm_line)

    cleaned = "\n".join(cleaned_lines)
    cleaned = _CITATION_RE.sub(" ", cleaned)
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?Z?)?\b", " ", cleaned)
    return cleaned


def check_no_hallucinated_numbers(
    report_text: str,
    tool_outputs: list[dict],
    include_truncated: bool = False,
) -> tuple[bool, list[str], list[str]]:
    """Verify every reported financial/metric number is grounded or simply derived."""
    grounded, metric_nums = _extract_tool_numbers(tool_outputs, include_truncated=include_truncated)
    ungrounded: list[str] = []
    derived_logs: list[str] = []

    cleaned = _strip_non_claim_regions(report_text)
    occupied_spans: list[tuple[int, int]] = []

    for m in _MONEY_RE.finditer(cleaned):
        occupied_spans.append(m.span())
        num_str = m.group(1) or m.group(3)
        unit = (m.group(2) or m.group(4) or "").lower()
        val = float(num_str.replace(",", ""))
        mult = _UNIT_MULTIPLIERS.get(unit, 1)
        ok, derived = _match_grounded_or_derived(
            val, num_str, mult, grounded, metric_nums, is_percent=False
        )
        if not ok:
            ungrounded.append(m.group(0))
        elif derived and derived not in derived_logs:
            derived_logs.append(derived)

    for m in _PERCENT_RE.finditer(cleaned):
        s, e = m.span()
        if any(os <= s and e <= oe for os, oe in occupied_spans):
            continue
        occupied_spans.append((s, e))
        num_str = m.group(1)
        val = float(num_str.replace(",", ""))
        ok, derived = _match_grounded_or_derived(
            val, num_str, 1, grounded, metric_nums, is_percent=True
        )
        if not ok:
            ungrounded.append(m.group(0))
        elif derived and derived not in derived_logs:
            derived_logs.append(derived)

    for m in _NUMBER_RE.finditer(cleaned):
        s, e = m.span()
        if any(os <= s and e <= oe for os, oe in occupied_spans):
            continue
        num_str = m.group(1)
        val = float(num_str.replace(",", ""))
        ok, derived = _match_grounded_or_derived(
            val, num_str, 1, grounded, metric_nums, is_percent=False
        )
        if not ok:
            ungrounded.append(m.group(0))
        elif derived and derived not in derived_logs:
            derived_logs.append(derived)

    return (len(ungrounded) == 0), ungrounded, derived_logs


def check_citations_and_sources(report_text: str) -> tuple[bool, list[str]]:
    """Verify inline [N] citations in the body each have a matching ## Sources entry."""
    errors: list[str] = []
    if "## Sources" not in report_text:
        return False, ["Missing ## Sources section"]

    body, sources_sec = report_text.split("## Sources", 1)
    cited = set(_CITATION_RE.findall(body))
    if not cited:
        errors.append("No inline [N] citations found in report body")

    entries: dict[str, str] = {}
    for line in sources_sec.splitlines():
        m = re.match(r"^\s*(?:[-*]\s*)?(?:\[(\d+)\]|(\d+)\.)\s*(.+)$", line)
        if m:
            num = m.group(1) or m.group(2)
            entries[num] = m.group(3)

    if not entries:
        errors.append("No numbered source entries found under ## Sources")

    missing_entries = sorted(cited - set(entries.keys()), key=int)
    if missing_entries:
        errors.append(f"Cited markers missing from ## Sources: {missing_entries}")

    return (len(errors) == 0), errors


def check_unsupported_evaluative_claims(
    report_text: str,
    tool_outputs: list[dict],
) -> tuple[bool, list[str]]:
    """Flag banned evaluative VC adjectives when tool outputs lack supporting evidence."""
    body = report_text.split("## Sources", 1)[0]
    norm_report = normalize_text(body).lower()
    tool_corpus = " ".join(
        normalize_text(rec.get("output", "")).lower()
        for rec in tool_outputs
        if not rec.get("is_error")
    )
    flagged = []
    for phrase, evidence_terms in _EVALUATIVE_CLAIM_REQUIREMENTS.items():
        if re.search(rf"\b{re.escape(phrase)}\b", norm_report):
            if not any(term in tool_corpus for term in evidence_terms):
                flagged.append(phrase)
    return (len(flagged) == 0), flagged


_HISTORY_CONTEXT_RE = re.compile(
    r"\b(?:historical|history|previously|prior|earlier|former|past)\b",
    re.IGNORECASE,
)


def check_historical_not_cited_as_current(
    report_text: str,
    tool_outputs: list[dict],
) -> tuple[bool, list[str]]:
    """Flag if a figure marked `historical` in tool outputs is presented as current."""
    historical_items: list[tuple[float, str, str]] = []
    for rec in tool_outputs:
        if rec.get("is_error"):
            continue
        raw = rec.get("output", "")
        try:
            data = json.loads(raw)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        entries = list(data.get("historical") or [])
        for c in data.get("conflicts") or []:
            if isinstance(c, dict):
                entries.extend(c.get("historical") or [])
        for h in entries:
            if not isinstance(h, dict):
                continue
            val_str = str(h.get("value", ""))
            date_str = str(h.get("date", ""))
            m = _MONEY_RE.search(val_str)
            if not m:
                continue
            num_str = m.group(1) or m.group(3)
            unit = (m.group(2) or m.group(4) or "").lower()
            usd = float(num_str.replace(",", "")) * _UNIT_MULTIPLIERS.get(unit, 1)
            historical_items.append((usd, val_str, date_str))

    if not historical_items:
        return True, []

    body = _strip_non_claim_regions(report_text)
    flagged: list[str] = []
    for line in body.splitlines():
        if not line.strip():
            continue
        if _HISTORY_CONTEXT_RE.search(line):
            continue
        for m in _MONEY_RE.finditer(line):
            num_str = m.group(1) or m.group(3)
            unit = (m.group(2) or m.group(4) or "").lower()
            val = float(num_str.replace(",", ""))
            mult = _UNIT_MULTIPLIERS.get(unit, 1)
            for h_usd, h_val, h_date in historical_items:
                if _within_rounding(val * mult, h_usd, _decimal_places(num_str), mult):
                    year_m = re.search(r"\b(20\d{2})\b", h_date)
                    # Allow if the line explicitly qualifies the figure with its old year (e.g. "(2021)").
                    if year_m and year_m.group(1) in line:
                        continue
                    flagged.append(f"{m.group(0)} (marked historical: {h_val} {h_date})".strip())

    return (len(flagged) == 0), flagged


def validate_report(report_text: str, tool_outputs: list[dict]) -> list[str]:
    """Run grounding, citation, evaluative-claim, and historical checks; return complaints."""
    complaints: list[str] = []

    nums_ok, bad_nums, _ = check_no_hallucinated_numbers(report_text, tool_outputs)
    if not nums_ok:
        complaints.append(f"Ungrounded numbers not in tool results or 2-operand derivations: {bad_nums}")

    cites_ok, cite_errs = check_citations_and_sources(report_text)
    if not cites_ok:
        complaints.extend(cite_errs)

    claims_ok, bad_claims = check_unsupported_evaluative_claims(report_text, tool_outputs)
    if not claims_ok:
        complaints.append(
            f"Banned/unsupported evaluative words used without tool backing: {bad_claims}"
        )

    hist_ok, bad_hist = check_historical_not_cited_as_current(report_text, tool_outputs)
    if not hist_ok:
        complaints.append(
            f"Historical figure cited as current without historical/year label: {bad_hist}"
        )

    return complaints
