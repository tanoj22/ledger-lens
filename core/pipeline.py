"""The whole review: PDF bytes in, Report out. Never raises.

intake -> extractor -> source_verifier -> math_checker -> review_board -> explainer
"""
import hashlib
import logging

from board import explainer, review_board
from core.pdf import MAX_BYTES, MAX_PAGES, intake
from core.schemas import FINANCIAL_KINDS, Report
from llm.base import LLMProvider, get_mode, get_provider
from specialists import extractor, math_checker, source_verifier

log = logging.getLogger(__name__)


def run(data: bytes, mode: str | None = None, provider: LLMProvider | None = None,
        use_provider: bool = True, max_pages: int = MAX_PAGES,
        max_bytes: int = MAX_BYTES) -> Report:
    """mode: "live" | "mock" (default from env). provider: override for tests.
    use_provider=False forces the rules-only path."""
    doc_hash = hashlib.sha256(data or b"").hexdigest()
    mode = mode or get_mode()
    try:
        return _run(data, doc_hash, mode, provider, use_provider, max_pages, max_bytes)
    except Exception:
        log.exception("pipeline failed")
        return Report(doc_hash=doc_hash, status="error", mode="none",
                      status_reason="Something went wrong while reviewing this file. "
                                    "No verdicts were produced.")


def _run(data, doc_hash, mode, provider, use_provider, max_pages, max_bytes) -> Report:
    r = intake(data, max_pages=max_pages, max_bytes=max_bytes)
    if r.status != "ok":
        return Report(doc_hash=doc_hash, status=r.status, status_reason=r.reason,
                      mode="none",
                      pages_processed=r.pages_processed, warnings=r.warnings)

    if provider is None and use_provider:
        provider = get_provider(doc_hash, mode)
    ex = extractor.extract(data, r, provider if use_provider else None)
    ignored = [v for v in ex.values if v.kind not in FINANCIAL_KINDS]
    financial = [v for v in ex.values if v.kind in FINANCIAL_KINDS]
    values = source_verifier.verify(financial, r.tokens, r.page_texts)
    checks = math_checker.run(values, ex.tables)
    verdicts = review_board.decide(values, checks)
    summary, ai_summary, notes = explainer.summarize(values, checks, verdicts, r.pages_processed,
                                         provider if ex.mode == "live" else None)
    n = sum(v.from_rules for v in values)
    note = (f"AI extraction was incomplete. {n} figure{'s were' if n != 1 else ' was'} read by "
            f"rules and checked by code.") if n else ""
    return Report(doc_hash=doc_hash, status="ok", mode=ex.mode, extraction_note=note,
                  pages_processed=r.pages_processed, values=values, tables=ex.tables,
                  checks=checks, verdicts=verdicts, ignored=ignored, summary=summary,
                  ai_summary=ai_summary,
                  warnings=r.warnings + ex.warnings + notes)
