"""Pydantic v2 data model for the Review Board.

Money is Decimal everywhere. Verdicts are set only by board/review_board.py.
bbox is (x0, top, x1, bottom) in PDF points, origin at the top-left of the page
(pdfplumber convention, also what PyMuPDF uses for drawing).
"""
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

BBox = tuple[float, float, float, float]

ColumnRole = Literal["quantity", "unit_price", "amount", "tax_rate", "debit",
                     "credit", "balance", "label", "other"]
RowRole = Literal["line_item", "subtotal", "tax", "discount", "total",
                  "opening_balance", "transaction", "closing_balance", "header", "other"]
SourceStatus = Literal["found_exact", "found_normalized", "found_other_page", "not_found"]
DocStatus = Literal["ok", "no_text_layer", "rejected", "error"]
Mode = Literal["live", "mock", "degraded"]


class Token(BaseModel):
    page: int  # 1-based
    text: str
    bbox: BBox
    value: Decimal | None = None  # set when text parses as a number
    decimals: int | None = None
    ambiguous_format: bool = False


class ExtractedValue(BaseModel):
    id: str
    raw_text: str
    value: Decimal
    unit_multiplier: Decimal = Decimal(1)
    page: int
    bbox: BBox | None = None
    table_id: str | None = None
    row: int | None = None
    col: int | None = None
    role: str | None = None  # column or row role this value plays
    role_confidence: float | None = None
    label: str = ""  # the row or item label as printed, e.g. "Training session"
    location_kind: Literal["table", "text"]
    # Set by the source verifier (code), never by the extractor.
    source_status: SourceStatus | None = None
    source_page: int | None = None  # page where the match was found
    source_note: str = ""  # why a value was not found, or where else it was found
    decimals: int | None = None
    ambiguous_format: bool = False


class Table(BaseModel):
    id: str
    page: int
    column_roles: list[ColumnRole] = Field(default_factory=list)
    row_roles: list[RowRole] = Field(default_factory=list)
    unit_multiplier: Decimal = Decimal(1)


class Check(BaseModel):
    id: str
    specialist: str
    rule_id: str
    status: Literal["pass", "fail", "skipped"]
    value_ids: list[str] = Field(default_factory=list)
    target_id: str | None = None  # the printed figure compared against the computed one
    expected: Decimal | None = None
    actual: Decimal | None = None
    difference: Decimal | None = None
    tolerance: Decimal | None = None
    # pass with a nonzero difference that is inside the rounding tolerance
    within_tolerance: bool = False
    # value ids this failure is attributed to; empty means it could not be isolated
    blame: list[str] = Field(default_factory=list)
    detail: str = ""


class Verdict(BaseModel):
    value_id: str
    verdict: Literal["verified", "flagged", "rejected"]
    coverage: Literal["checked", "source_only"]
    reasons: list[str] = Field(default_factory=list)
    rule_id: str
    check_ids: list[str] = Field(default_factory=list)


class Report(BaseModel):
    doc_hash: str
    status: DocStatus
    status_reason: str = ""
    mode: Mode
    pages_processed: int = 0
    values: list[ExtractedValue] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    checks: list[Check] = Field(default_factory=list)
    verdicts: list[Verdict] = Field(default_factory=list)
    summary: str = ""
    warnings: list[str] = Field(default_factory=list)
