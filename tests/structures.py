"""Hand-built table structure for tests (stands in for the extractor until M6).

Roles are written by hand; cell values come from the real sample PDFs via
pdfplumber, so the math checker is tested against what the PDFs actually print.
"""
import re
from decimal import Decimal
from pathlib import Path

import pdfplumber

from core.numbers import parse_number
from core.schemas import ExtractedValue, Table

SAMPLES = Path(__file__).parent.parent / "samples"

INVOICE_COLS = ["label", "quantity", "unit_price", "amount"]
INVOICE_ROWS = ["header", "line_item", "line_item", "line_item", "line_item",
                "subtotal", "tax", "total"]
BANK_COLS = ["other", "label", "debit", "credit", "balance"]
BANK_ROWS = ["header", "opening_balance"] + ["transaction"] * 6 + ["closing_balance"]


def make_table(rows: list[list[str | None]], column_roles: list[str], row_roles: list[str],
               table_id: str = "t1", mult: Decimal = Decimal(1),
               status: str = "found_exact") -> tuple[list[ExtractedValue], Table]:
    """Every parseable cell outside label columns becomes a value. A percentage
    inside a label cell, like 'Tax (8.25%)', becomes a tax_rate value."""
    values: list[ExtractedValue] = []
    for r, row in enumerate(rows):
        if row_roles[r] == "header":
            continue
        label_cells = [row[c] for c, role in enumerate(column_roles) if role == "label"]
        label = next((x for x in label_cells if x), f"Row {r}")
        for c, cell in enumerate(row):
            if not cell:
                continue
            role = column_roles[c]
            if role == "label":
                m = re.search(r"\d+(?:\.\d+)?%", cell)
                if m:
                    p = parse_number(m.group(0))
                    values.append(ExtractedValue(
                        id=f"{table_id}.r{r}.c{c}", raw_text=m.group(0), value=p.value,
                        page=1, table_id=table_id, row=r, col=c, role="tax_rate",
                        label=label, location_kind="table", source_status=status))
                continue
            p = parse_number(cell)
            if p is None:
                continue
            values.append(ExtractedValue(
                id=f"{table_id}.r{r}.c{c}", raw_text=cell, value=p.value, unit_multiplier=mult,
                page=1, table_id=table_id, row=r, col=c, role=role,
                label=label, location_kind="table",
                source_status=status, decimals=p.decimals))
    table = Table(id=table_id, page=1, column_roles=column_roles, row_roles=row_roles,
                  unit_multiplier=mult)
    return values, table


def sample_rows(name: str) -> list[list[str | None]]:
    with pdfplumber.open(SAMPLES / f"{name}.pdf") as pdf:
        return pdf.pages[0].extract_tables()[0]


def invoice(name: str):
    return make_table(sample_rows(name), INVOICE_COLS, INVOICE_ROWS)


def bank(name: str = "bank_statement_break"):
    return make_table(sample_rows(name), BANK_COLS, BANK_ROWS)
