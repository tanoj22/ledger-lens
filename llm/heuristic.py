"""Heuristic extractor (no LLM): pdfplumber tables + header keyword matching.

Produces the same ExtractionOut shape the LLM returns, so both go through the
same code checks. Column roles come from the header row; row roles from the
row's label text. It sets no confidence: the board's low-confidence rule is
about the model's own uncertainty, not the heuristic's.
"""
import re
from decimal import Decimal

from core.numbers import detect_unit_multiplier, parse_number
from core.pdf import TableCandidate
from core.schemas import ExtractionOut, TableOut, ValueOut

# Order matters: first match wins.
_COLUMN_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("tax_rate", ("tax rate", "vat rate", "tax %", "vat %")),
    ("quantity", ("qty", "quantity", "units", "hours", "hrs")),
    ("unit_price", ("unit price", "unit cost", "price", "rate", "unit")),
    ("debit", ("debit", "withdrawal", "payments", "money out", "paid out")),
    ("credit", ("credit", "deposit", "money in", "paid in")),
    ("balance", ("balance",)),
    ("amount", ("amount", "line total", "total", "extended", "ext.", "net")),
    ("label", ("description", "item", "details", "particulars", "memo", "transaction",
               "service", "product")),
]

_ROW_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("subtotal", ("subtotal", "sub-total", "sub total")),
    ("opening_balance", ("opening balance", "beginning balance", "balance forward",
                         "previous balance", "starting balance")),
    ("closing_balance", ("closing balance", "ending balance", "new balance")),
    ("discount", ("discount",)),
    ("total", ("total", "amount due", "balance due", "grand total")),
]


def column_role(header: str) -> str:
    h = header.strip().lower()
    if not h:
        return "other"
    for role, words in _COLUMN_KEYWORDS:
        if any(w in h for w in words):
            return role
    return "other"


def row_role(label: str, has_balance: bool) -> str:
    s = label.strip().lower()
    for role, words in _ROW_KEYWORDS:
        if role == "total":
            if s.startswith("total") or any(s.startswith(w) for w in words):
                return role
        elif any(w in s for w in words):
            return role
    if re.search(r"\b(tax|vat|gst|hst)\b", s) and not re.search(r"before|pre-?tax|after", s):
        return "tax"
    return "transaction" if has_balance else "line_item"


def _label_col(roles: list[str], rows: list[list[str]]) -> int | None:
    if "label" in roles:
        return roles.index("label")
    # Otherwise the first column that is mostly words.
    for c in range(len(roles)):
        cells = [r[c] for r in rows[1:] if c < len(r) and r[c]]
        if cells and sum(parse_number(x) is None for x in cells) > len(cells) / 2:
            return c
    return None


def _kind_for_role(role: str) -> str:
    return {"quantity": "quantity", "tax_rate": "rate"}.get(role, "amount")


def extract(candidates: list[TableCandidate], page_texts: list[str]) -> ExtractionOut:
    tables: list[TableOut] = []
    values: list[ValueOut] = []
    for cand in candidates:
        rows = cand.rows
        width = max(len(r) for r in rows)
        rows = [r + [""] * (width - len(r)) for r in rows]
        roles = [column_role(h) for h in rows[0]]
        lc = _label_col(roles, rows)
        if lc is not None and roles[lc] == "other":
            roles[lc] = "label"
        has_balance = "balance" in roles
        page_text = page_texts[cand.page - 1] if cand.page <= len(page_texts) else ""
        mult = detect_unit_multiplier(page_text) or Decimal(1)

        row_roles = ["header"]
        for r in rows[1:]:
            label = r[lc] if lc is not None else ""
            has_number = any(parse_number(c) is not None for i, c in enumerate(r) if i != lc)
            # A label with no figures is a section heading ("Operating expenses:").
            row_roles.append(row_role(label, has_balance) if has_number
                             else "header" if label else "other")

        found = []
        for ri, r in enumerate(rows):
            if ri == 0:
                continue
            label = r[lc] if lc is not None else ""
            for ci, cell in enumerate(r):
                if not cell:
                    continue
                if ci == lc:
                    m = re.search(r"\d+(?:\.\d+)?\s?%", cell)  # rate inside "Tax (8.25%)"
                    if m and row_roles[ri] == "tax":
                        p = parse_number(m.group(0).replace(" ", ""))
                        found.append(ValueOut(
                            raw_text=m.group(0), value=p.value, page=cand.page,
                            location_kind="table", table_id=cand.id, row=ri, col=ci,
                            label=label, role="tax_rate", kind="rate"))
                    continue
                p = parse_number(cell)
                if p is None:
                    continue
                found.append(ValueOut(
                    raw_text=cell, value=p.value, page=cand.page, location_kind="table",
                    table_id=cand.id, row=ri, col=ci, label=label, role=roles[ci],
                    kind=_kind_for_role(roles[ci]), unit_multiplier=mult))
        if not found:
            continue  # a table with no numbers is not a candidate for review
        tables.append(TableOut(id=cand.id, page=cand.page, column_roles=roles,
                               row_roles=row_roles, unit_multiplier=mult))
        values.extend(found)
    return ExtractionOut(tables=tables, values=values)
