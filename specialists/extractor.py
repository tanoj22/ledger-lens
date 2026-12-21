"""Extractor: table structure, column and row roles, and every numeric value.

The LLM proposes structure from the page text and pdfplumber's table
candidates. Code then checks the proposal before anything uses it:
  - it must validate against ExtractionOut (else: heuristic fallback)
  - every table must be on a processed page and match a candidate's shape
  - every table value must point at a real (row, col) of its table
  - duplicates of the same cell are dropped
Dropped items become warnings. Values themselves are NOT corrected here: a
misread number goes on to the source verifier, which rejects it.

If the provider is missing or fails, the heuristic produces the same shape
and the run's mode becomes "degraded".
"""
import json
import logging
from dataclasses import dataclass, field

from core.pdf import IntakeResult, TableCandidate, table_candidates
from core.schemas import FINANCIAL_KINDS, ExtractedValue, ExtractionOut, Table
from llm import heuristic
from llm.base import LLMProvider, call_validated

log = logging.getLogger(__name__)

KIND = "extract"

INSTRUCTIONS = """You extract structure from a financial document (invoice, bank statement or
annual report page). Return JSON only, matching the schema.

tables: one entry per table candidate that holds numbers. Use the candidate's id and page.
  column_roles: one per column, from quantity, unit_price, amount, tax_rate, debit, credit,
    balance, label, other.
  row_roles: one per row (row 0 is usually header), from line_item, subtotal, tax, discount,
    total, opening_balance, transaction, closing_balance, header, other.
  unit_multiplier: 1, or 1000 / 1000000 / 1000000000 if a header says "in thousands" etc.
values: every number in the tables, plus numbers in the prose that state an amount.
  raw_text: copy the number exactly as printed, for example "$1,234.56" or "(320)".
  value: the number as a decimal string, sign included, scale words applied ("4.2 billion"
    -> "4200000000"), table unit multiplier NOT applied.
  page, location_kind ("table" or "text"), table_id/row/col for table cells (indices from
    the candidate), label (the row label as printed), role, unit_multiplier,
  kind: amount (money), quantity, rate (percent), date, identifier (invoice number,
    account number, phone) or other.
  confidence: 0 to 1, how sure you are of the role.
Copy numbers exactly. Do not correct arithmetic. Do not invent numbers."""


@dataclass
class ExtractResult:
    values: list[ExtractedValue] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    mode: str = "degraded"  # "live" | "mock" | "degraded"
    warnings: list[str] = field(default_factory=list)


def build_prompt(intake_result: IntakeResult, candidates: list[TableCandidate]) -> str:
    pages = [{"page": i + 1, "text": t} for i, t in enumerate(intake_result.page_texts)]
    cands = [{"id": c.id, "page": c.page, "rows": c.rows} for c in candidates]
    return (INSTRUCTIONS + "\n\nPAGES:\n" + json.dumps(pages, ensure_ascii=False)
            + "\n\nTABLE CANDIDATES:\n" + json.dumps(cands, ensure_ascii=False))


def extract(data: bytes, intake_result: IntakeResult,
            provider: LLMProvider | None) -> ExtractResult:
    """Never raises. Falls back to the heuristic on any provider problem."""
    try:
        cands = table_candidates(data, intake_result.pages_processed)
        warnings: list[str] = []
        out, reason = call_validated(provider, KIND, build_prompt(intake_result, cands),
                                     ExtractionOut)
        mode = provider.name if out is not None and provider is not None else "degraded"
        if out is None:
            warnings.append(f"AI extraction unavailable, rules only. {reason}".strip())
            out = heuristic.extract(cands, intake_result.page_texts)
        values, tables, dropped = _check(out, cands, intake_result.pages_processed)
        warnings += dropped
        return ExtractResult(values=values, tables=tables, mode=mode, warnings=warnings)
    except Exception:
        log.exception("extractor failed")
        return ExtractResult(warnings=["Extraction failed. No values were reviewed."])


def _check(out: ExtractionOut, cands: list[TableCandidate],
           pages: int) -> tuple[list[ExtractedValue], list[Table], list[str]]:
    by_id = {c.id: c for c in cands}
    warnings: list[str] = []
    tables: dict[str, Table] = {}
    for t in out.tables:
        c = by_id.get(t.id)
        if c is None or t.page != c.page:
            warnings.append(f"Dropped table {t.id}: it does not match any table on the page.")
            continue
        if t.id in tables:
            continue
        n_rows, n_cols = len(c.rows), max(len(r) for r in c.rows)
        col_roles = (list(t.column_roles) + ["other"] * n_cols)[:n_cols]
        row_roles = (list(t.row_roles) + ["other"] * n_rows)[:n_rows]
        if len(t.column_roles) != n_cols or len(t.row_roles) != n_rows:
            warnings.append(f"Table {t.id}: roles did not cover every row and column; "
                            f"missing ones were set to other.")
        tables[t.id] = Table(id=t.id, page=t.page, column_roles=col_roles,
                             row_roles=row_roles, unit_multiplier=t.unit_multiplier)

    values: list[ExtractedValue] = []
    seen: set[tuple] = set()
    text_n = 0
    for v in out.values:
        if not (1 <= v.page <= pages):
            warnings.append(f"Dropped {v.raw_text}: page {v.page} was not processed.")
            continue
        if v.location_kind == "table":
            t = tables.get(v.table_id or "")
            c = by_id.get(v.table_id or "")
            if (t is None or c is None or v.row is None or v.col is None
                    or not (0 <= v.row < len(c.rows))
                    or not (0 <= v.col < len(t.column_roles))):
                warnings.append(f"Dropped {v.raw_text}: it points at a cell that does not exist.")
                continue
            key = (v.table_id, v.row, v.col, v.role == "tax_rate")
            if key in seen:
                continue
            seen.add(key)
            vid = f"{v.table_id}.r{v.row}.c{v.col}" + (".rate" if v.role == "tax_rate" else "")
            mult = t.unit_multiplier  # one multiplier per table, set by the table
        else:
            text_n += 1
            vid = f"p{v.page}.text{text_n}"
            mult = v.unit_multiplier
        kind, note = _kind(v, tables.get(v.table_id or "") if v.location_kind == "table" else None)
        if note:
            warnings.append(note)
        values.append(ExtractedValue(
            id=vid, raw_text=v.raw_text, value=v.value, kind=kind,
            unit_multiplier=mult if v.role != "tax_rate" else 1,
            page=v.page, table_id=v.table_id if v.location_kind == "table" else None,
            row=v.row if v.location_kind == "table" else None,
            col=v.col if v.location_kind == "table" else None,
            role=v.role, role_confidence=v.confidence, label=v.label,
            location_kind=v.location_kind))
    return values, list(tables.values()), warnings


_ROLE_KIND = {"quantity": "quantity", "tax_rate": "rate", "unit_price": "amount",
              "amount": "amount", "debit": "amount", "credit": "amount", "balance": "amount"}


def _kind(v, table: Table | None) -> tuple[str, str]:
    """Code decides the kind when the evidence is clear, so a figure cannot be
    hidden from review by calling it a date or an identifier.
      1. a cell in a money, quantity or rate column takes that column's kind
      2. a value with a currency sign or % is an amount or a rate
      3. otherwise the extractor's kind, or one inferred from its role
    Returns (kind, warning or "")."""
    said = v.kind
    forced = None
    if table is not None and v.col is not None and v.col < len(table.column_roles):
        forced = _ROLE_KIND.get(table.column_roles[v.col])
    if forced is None and v.role in _ROLE_KIND:
        forced = _ROLE_KIND[v.role]
    if forced is None and any(c in v.raw_text for c in "$€£₹"):
        forced = "amount"
    if forced is None and "%" in v.raw_text:
        forced = "rate"
    if forced is not None:
        if said is not None and said != forced and said not in FINANCIAL_KINDS:
            return forced, (f"{v.raw_text} was labeled {said} but sits where a financial "
                            f"figure belongs, so it is reviewed as {forced}.")
        return forced, ""
    return said or "amount", ""
