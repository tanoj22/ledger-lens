"""Explainer. Templates are the default and always work.

Per-value reasons already come from the checks' template text (for example
"Line 3: 12 x $45.00 = $540.00, invoice says $504.00."). This module writes the
summary paragraph, which is always shown. In live mode an LLM may also write
a plain-language version, shown below the template as "AI summary", and kept
only if every number in it appears in the check payload (number-preserving
match). The AI text never replaces the template.
"""
import re
from decimal import Decimal

from pydantic import BaseModel

from core.numbers import parse_number
from core.schemas import Check, ExtractedValue, Verdict
from llm.base import LLMProvider, call_validated

KIND = "explain"
_NUMBER = re.compile(r"[$€£₹]?\(?-?\d[\d,]*(?:\.\d+)?\)?%?")


class SummaryOut(BaseModel):
    summary: str


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def template_summary(values: list[ExtractedValue], checks: list[Check],
                     verdicts: list[Verdict], pages: int) -> str:
    if not verdicts:
        return "No numbers were found to review."
    count = {k: sum(v.verdict == k for v in verdicts) for k in ("verified", "flagged", "rejected")}
    by_math = sum(v.verdict == "verified" and v.coverage == "checked" for v in verdicts)
    parts = [f"Reviewed {_plural(len(verdicts), 'number')} on {_plural(pages, 'page')}.",
             f"{count['verified']} verified ({by_math} confirmed by arithmetic, "
             f"{count['verified'] - by_math} found in the document only), "
             f"{count['flagged']} flagged, {count['rejected']} rejected."]
    passed = sum(c.status == "pass" for c in checks)
    failed = [c for c in checks if c.status == "fail"]
    skipped = sum(c.status == "skipped" for c in checks)
    parts.append(f"{_plural(len(checks), 'check')} ran: {passed} passed, {len(failed)} failed, "
                 f"{skipped} skipped.")
    # Lead with the failures that were pinned on one figure, then the rest.
    leading = [c for c in failed if c.blame and c.target_id in c.blame]
    for c in (leading or failed)[:2]:
        parts.append(c.detail)
    return " ".join(parts)


def payload_numbers(values: list[ExtractedValue], checks: list[Check],
                    verdicts: list[Verdict], pages: int) -> set[Decimal]:
    """Every number an explanation may cite."""
    nums: set[Decimal] = {Decimal(pages), Decimal(len(values)), Decimal(len(checks))}
    for v in values:
        nums |= {v.value, abs(v.value), v.value * v.unit_multiplier}
        nums |= {Decimal(x) for x in (v.page, v.row, v.col) if x is not None}
    for c in checks:
        for x in (c.expected, c.actual, c.difference, c.tolerance):
            if x is not None:
                nums |= {x, abs(x)}
        for text in re.findall(r"\b(?:Line|line|page|Page|row|Row) (\d+)", c.detail):
            nums.add(Decimal(text))
    for status in ("pass", "fail", "skipped"):
        nums.add(Decimal(sum(c.status == status for c in checks)))
    for k in ("verified", "flagged", "rejected"):
        nums.add(Decimal(sum(v.verdict == k for v in verdicts)))
    nums.add(Decimal(sum(v.verdict == "verified" and v.coverage == "checked" for v in verdicts)))
    nums.add(Decimal(sum(v.verdict == "verified" and v.coverage == "source_only" for v in verdicts)))
    return nums


def numbers_in(text: str) -> list[Decimal]:
    out = []
    for m in _NUMBER.findall(text):
        p = parse_number(m.rstrip(".,"))
        if p is not None:
            out.append(p.value)
    return out


def text_is_grounded(text: str, allowed: set[Decimal]) -> bool:
    """True if every number in text is in the payload (as written, or without sign)."""
    return all(n in allowed or abs(n) in allowed for n in numbers_in(text))


def summarize(values: list[ExtractedValue], checks: list[Check], verdicts: list[Verdict],
              pages: int, provider: LLMProvider | None = None) -> tuple[str, str, list[str]]:
    """Returns (template summary, AI summary or "", warnings). The template is
    always returned and always shown. The AI text is asked for only with a live
    provider, and kept only if every number in it is grounded in the checks."""
    template = template_summary(values, checks, verdicts, pages)
    if provider is None or getattr(provider, "name", "") != "live" or not verdicts:
        return template, "", []
    prompt = ("Rewrite this review summary in plain language for a finance reviewer. "
              "Use only numbers that appear in it. No em dashes.\n\n" + template)
    out, reason = call_validated(provider, KIND, prompt, SummaryOut)
    if out is None:
        return template, "", [f"AI summary unavailable. {reason}".strip()]
    allowed = payload_numbers(values, checks, verdicts, pages) | set(numbers_in(template))
    if not text_is_grounded(out.summary, allowed):
        return template, "", ["The AI summary cited a number not in the checks, so it is "
                              "not shown."]
    return template, out.summary.strip(), []
