"""Extractor: table structure, column and row roles, and every numeric value.

The LLM proposes structure from the page text and pdfplumber's table
candidates. Code then checks the proposal before anything uses it:
  - it must validate against ExtractionOut (else: heuristic fallback)
  - every table must be on a processed page and match a candidate's shape
  - every table value must point at a real (row, col) of its table
  - duplicates of the same cell are dropped
Dropped items become warnings. Code also compares the AI's roles with the
rules' reading (see _reconcile), adds back figures the AI left out (marked
from_rules), and checks
each sum group's signs against the labels. Each disagreement flags the value. Values themselves are NOT corrected here: a
misread number goes on to the source verifier, which rejects it.

If the provider is missing or fails, the heuristic produces the same shape
and the run's mode becomes "degraded".
"""
import json
import logging
from dataclasses import dataclass, field

from core.pdf import IntakeResult, TableCandidate, table_candidates
from core.schemas import (FINANCIAL_KINDS, ExtractedValue, ExtractionOut, SumGroup, Table,
                          TableOut, ValueOut)
from core.numbers import parse_number
from core.signs import sign_problem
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
  sum_groups: statements only (income statement, balance sheet; never invoices or bank
    statements). One entry per printed total or subtotal row: total_row, and components,
    each {row, sign}. sign is 1 if the row is added and -1 if it is subtracted, for
    example revenue (1) and cost of revenue (-1) give gross profit. A figure printed in
    parentheses is already negative, so it is added with sign 1. A subtotal can be a
    component of a later total. Balance sheet example: total current assets = each current
    asset row (1); total assets = total current assets (1) + total non-current assets (1);
    total liabilities and equity = total liabilities (1) + total shareholders' equity (1).
values: EVERY number in EVERY table cell, one entry per cell, none skipped, plus numbers in
  the prose that state an amount. A table with numbers never has an empty values list.
  A rate printed inside a label, like "Tax (8.25%)", is its own value: raw_text "8.25%",
  the label cell's row and col, role tax_rate, kind rate.
  raw_text: copy the number exactly as printed, for example "$1,234.56" or "(320)".
  value: the number as a decimal string, sign included, scale words applied ("4.2 billion"
    -> "4200000000"), table unit multiplier NOT applied. A percent keeps its printed
    number ("8.25%" -> "8.25"). Dates and other non-numbers are left out of values.
  page, location_kind ("table" or "text"), table_id/row/col for table cells (indices from
    the candidate), role, unit_multiplier,
  label: the row label as printed, for prose values only; leave it out for table cells.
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
        rules = heuristic.extract(cands, intake_result.page_texts)
        warnings: list[str] = []
        out, reason = call_validated(provider, KIND, build_prompt(intake_result, cands),
                                     ExtractionOut)
        mode = provider.name if out is not None and provider is not None else "degraded"
        if out is None:
            warnings.append(f"AI extraction unavailable, rules only. {reason}".strip())
            out = rules
        values, tables, dropped = _check(out, cands, intake_result.pages_processed,
                                         rules if mode != "degraded" else None)
        warnings += dropped
        if mode != "degraded":
            warnings += [f"Dropped {raw}: the AI gave it in a form that is not a number."
                         for raw in out.unusable]
        return ExtractResult(values=values, tables=tables, mode=mode, warnings=warnings)
    except Exception:
        log.exception("extractor failed")
        return ExtractResult(warnings=["Extraction failed. No values were reviewed."])


# Row roles the rules read from a keyword in the label: strong evidence.
_KEYWORD_ROWS = {"subtotal", "total", "tax", "discount", "opening_balance", "closing_balance"}
_SAME_ROW = {"subtotal": "sum", "total": "sum"}  # a total and a subtotal are both sums
_DEFAULT_ROWS = {"line_item", "transaction"}  # the rules' default for a row with numbers
_NO_OPINION_COLS = {"other", "label"}


def _reconcile(t: Table, rules: TableOut | None, given_cols: int | None = None,
               given_rows: int | None = None) -> tuple[dict[int, str], dict[int, str]]:
    """Compare the AI's roles with the rules' roles for one table. Where the
    rules have keyword evidence (a header like "Qty", a label like "Subtotal"),
    or the AI left a numbered row out of the checks, the rules' role is used
    and the cells involved get a note (which flags them). Where the rules have
    no opinion, the AI's role stands: that is the structure keywords cannot
    see. Returns (column -> note, row -> note) and updates t in place."""
    col_notes: dict[int, str] = {}
    row_notes: dict[int, str] = {}
    if rules is None:
        return col_notes, row_notes
    for c, ai in enumerate(t.column_roles):
        rr = rules.column_roles[c] if c < len(rules.column_roles) else "other"
        if rr not in _NO_OPINION_COLS and ai != rr:
            said = ("gave no role for this column" if given_cols is not None and c >= given_cols
                    else f"read this column as {ai.replace('_', ' ')}")
            col_notes[c] = (f"The AI {said}, but its header says {rr.replace('_', ' ')}. "
                            f"The header's reading was used.")
            t.column_roles[c] = rr
    for r, ai in enumerate(t.row_roles):
        rr = rules.row_roles[r] if r < len(rules.row_roles) else "other"
        silent = given_rows is not None and r >= given_rows
        if rr in _KEYWORD_ROWS and _SAME_ROW.get(ai, ai) != _SAME_ROW.get(rr, rr):
            said = ("gave no role for this row" if silent
                    else f"read this row as {ai.replace('_', ' ')}")
            row_notes[r] = (f"The AI {said}, but its label says {rr.replace('_', ' ')}. "
                            f"The label's reading was used.")
            t.row_roles[r] = rr
        elif rr in _DEFAULT_ROWS and ai in ("other", "header"):
            row_notes[r] = (f"The AI left this row out of the checks "
                            f"({'no role given' if silent else 'as ' + ai}), but it holds "
                            f"figures the rules read as a {rr.replace('_', ' ')}. It was "
                            f"checked as a {rr.replace('_', ' ')}.")
            t.row_roles[r] = rr
    return col_notes, row_notes


def _groups(t: TableOut, n_rows: int, warnings: list[str]) -> list[SumGroup]:
    """Keep only sum groups that point at real, distinct rows."""
    keep = []
    for g in t.sum_groups:
        rows = [c.row for c in g.components]
        if (not rows or not 0 <= g.total_row < n_rows or g.total_row in rows
                or len(set(rows)) != len(rows) or not all(0 <= r < n_rows for r in rows)):
            warnings.append(f"Table {t.id}: dropped a sum group that does not fit the table.")
            continue
        keep.append(g)
    return keep


def _check(out: ExtractionOut, cands: list[TableCandidate], pages: int,
           rules: ExtractionOut | None = None
           ) -> tuple[list[ExtractedValue], list[Table], list[str]]:
    """Validate extractor output. `rules` is the heuristic's reading of the same
    candidates, given only when `out` came from the AI."""
    by_id = {c.id: c for c in cands}
    rule_tables = {t.id: t for t in rules.tables} if rules else {}
    warnings: list[str] = []
    tables: dict[str, Table] = {}
    notes: dict[str, tuple[dict[int, str], dict[int, str]]] = {}
    skipped_tables: set[str] = set()

    def add_table(t: TableOut, from_rules: bool = False) -> None:
        c = by_id.get(t.id)
        if c is None or t.page != c.page:
            warnings.append(f"Dropped table {t.id}: it does not match any table on the page.")
            return
        if t.id in tables:
            return
        n_rows, n_cols = len(c.rows), max(len(r) for r in c.rows)
        col_roles = (list(t.column_roles) + ["other"] * n_cols)[:n_cols]
        row_roles = (list(t.row_roles) + ["other"] * n_rows)[:n_rows]
        if len(t.column_roles) != n_cols or len(t.row_roles) != n_rows:
            warnings.append(f"Table {t.id}: roles did not cover every row and column; "
                            f"missing ones were set to other.")
        table = Table(id=t.id, page=t.page, column_roles=col_roles, row_roles=row_roles,
                      unit_multiplier=t.unit_multiplier,
                      sum_groups=_groups(t, n_rows, warnings))
        notes[t.id] = ({}, {}) if from_rules else _reconcile(
            table, rule_tables.get(t.id), len(t.column_roles), len(t.row_roles))
        tables[t.id] = table

    for t in out.tables:
        add_table(t)
    if rules is not None:  # a table with figures the AI skipped is read by the rules
        for t in rules.tables:
            if t.id not in tables:
                add_table(t, from_rules=True)
                skipped_tables.add(t.id)

    values: list[ExtractedValue] = []
    seen: set[tuple] = set()
    text_n = 0

    def add_value(v: ValueOut, from_rules: bool = False) -> None:
        nonlocal text_n
        if not (1 <= v.page <= pages):
            warnings.append(f"Dropped {v.raw_text}: page {v.page} was not processed.")
            return
        row_notes: list[str] = []
        if v.location_kind == "table":
            t = tables.get(v.table_id or "")
            c = by_id.get(v.table_id or "")
            if (t is None or c is None or v.row is None or v.col is None
                    or not (0 <= v.row < len(c.rows))
                    or not (0 <= v.col < len(t.column_roles))):
                warnings.append(f"Dropped {v.raw_text}: it points at a cell that does not exist.")
                return
            key = (v.table_id, v.row, v.col, v.role == "tax_rate")
            if key in seen:
                return
            seen.add(key)
            vid = f"{v.table_id}.r{v.row}.c{v.col}" + (".rate" if v.role == "tax_rate" else "")
            mult = t.unit_multiplier  # one multiplier per table, set by the table
            col_n, row_n = notes.get(t.id, ({}, {}))
            row_notes = [n for n in (col_n.get(v.col), row_n.get(v.row)) if n]
        else:
            text_n += 1
            vid = f"p{v.page}.text{text_n}"
            mult = v.unit_multiplier
        kind, note = _kind(v, tables.get(v.table_id or "") if v.location_kind == "table" else None)
        if note:
            warnings.append(note)
            row_notes.append(note)
        values.append(ExtractedValue(
            id=vid, raw_text=v.raw_text, value=v.value, kind=kind,
            unit_multiplier=mult if v.role != "tax_rate" else 1,
            page=v.page, table_id=v.table_id if v.location_kind == "table" else None,
            row=v.row if v.location_kind == "table" else None,
            col=v.col if v.location_kind == "table" else None,
            role=v.role, role_confidence=v.confidence,
            label=(_row_label(c.rows[v.row], tables[v.table_id].column_roles)
                   if v.location_kind == "table" else "") or v.label,
            location_kind=v.location_kind, role_notes=row_notes,
            from_rules=from_rules or (v.table_id in skipped_tables)))

    for v in out.values:
        add_value(v)
    if rules is not None:
        # Figures the rules found in a table that the AI did not report. Leaving
        # a number out must not keep it from review: the rules' reading is added
        # and marked, and the board decides how far to trust it.
        for v in rules.values:
            key = (v.table_id, v.row, v.col, v.role == "tax_rate")
            if v.table_id in tables and key not in seen and (v.kind or "amount") in FINANCIAL_KINDS:
                add_value(v, from_rules=True)
    _check_signs(values, tables)
    return values, list(tables.values()), warnings


def _row_label(row: list[str], column_roles: list[str]) -> str:
    """The row's label as printed in the document, never the AI's wording: the
    label column if there is one, else the first cell that is not a number.
    Signs are checked against this text, so the AI cannot supply it."""
    order = [i for i, r in enumerate(column_roles) if r == "label"] + list(range(len(row)))
    for i in order:
        cell = row[i].strip() if i < len(row) else ""
        if cell and parse_number(cell) is None:
            return " ".join(cell.split())
    return ""


def _check_signs(values: list[ExtractedValue], tables: dict[str, Table]) -> None:
    """Each component's sign must agree with its label and printed sign."""
    for t in tables.values():
        for g in t.sum_groups:
            total_label = next((v.label for v in values if v.table_id == t.id
                                and v.row == g.total_row and v.label), f"row {g.total_row}")
            for comp in g.components:
                for v in values:
                    if v.table_id != t.id or v.row != comp.row or v.kind != "amount":
                        continue
                    problem = sign_problem(v.label, v.value, comp.sign)
                    if problem:
                        verb = "adds" if comp.sign == 1 else "subtracts"
                        v.role_notes.append(f"The AI {verb} this row in {total_label}, "
                                            f"but {problem}.")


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
