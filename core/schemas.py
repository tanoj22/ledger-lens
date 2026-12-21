"""Pydantic v2 data model for Ledger Lens.

Money is Decimal everywhere. Verdicts are set only by board/review_board.py.
bbox is (x0, top, x1, bottom) in PDF points, origin at the top-left of the page
(pdfplumber convention, also what PyMuPDF uses for drawing).
"""
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

BBox = tuple[float, float, float, float]

ColumnRole = Literal["quantity", "unit_price", "amount", "tax_rate", "debit",
                     "credit", "balance", "label", "other"]
RowRole = Literal["line_item", "subtotal", "tax", "discount", "total",
                  "opening_balance", "transaction", "closing_balance", "header", "other"]
# Only amount, quantity and rate get verdicts; the rest are listed as ignored.
ValueKind = Literal["amount", "quantity", "rate", "date", "identifier", "other"]
FINANCIAL_KINDS = ("amount", "quantity", "rate")
SourceStatus = Literal["found_exact", "found_normalized", "found_other_page", "not_found"]
DocStatus = Literal["ok", "no_text_layer", "rejected", "error"]
# "none": no extraction ran (rejected file, no text layer, or an internal error).
Mode = Literal["live", "mock", "degraded", "none"]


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
    kind: ValueKind = "amount"
    # Set by the extractor (code) when the AI and the rules disagree about this
    # value's role, kind or sign, or the AI left it out. Each note flags it.
    role_notes: list[str] = Field(default_factory=list)
    # True when the AI did not report this figure and the rules read it from
    # the table instead (set by the extractor).
    from_rules: bool = False
    # Set by the source verifier (code), never by the extractor.
    source_status: SourceStatus | None = None
    source_page: int | None = None  # page where the match was found
    source_note: str = ""  # why a value was not found, or where else it was found
    decimals: int | None = None
    ambiguous_format: bool = False


class Component(BaseModel):
    row: int
    sign: Literal[1, -1] = 1  # +1 adds the printed figure, -1 subtracts it


class SumGroup(BaseModel):
    """total_row = sum(sign x component row), per numeric column. Statements
    only (income statement, balance sheet), e.g. revenue - cost = gross profit."""
    total_row: int
    components: list[Component]


class Table(BaseModel):
    id: str
    page: int
    column_roles: list[ColumnRole] = Field(default_factory=list)
    row_roles: list[RowRole] = Field(default_factory=list)
    unit_multiplier: Decimal = Decimal(1)
    sum_groups: list[SumGroup] = Field(default_factory=list)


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
    # value id -> reason: inputs that may be wrong, when blame narrows to a group
    # but not to one value (flagged, not rejected)
    suspects: dict[str, str] = Field(default_factory=dict)
    # value id -> reason: inputs another check confirms indirectly
    corroborated: dict[str, str] = Field(default_factory=dict)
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
    # Numbers that are not financial figures (dates, identifiers): no verdict.
    ignored: list[ExtractedValue] = Field(default_factory=list)
    summary: str = ""  # template summary, always present for a reviewed file
    ai_summary: str = ""
    # Shown under the summary when the AI left figures out and the rules read them.
    extraction_note: str = ""  # live mode only, kept only if every number in it is grounded
    warnings: list[str] = Field(default_factory=list)


# ---------- extractor output (from the LLM or the heuristic) ----------
# Same shape from both sources, so one validation path checks both.

class TableOut(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    page: int
    column_roles: list[ColumnRole]
    row_roles: list[RowRole]
    unit_multiplier: Decimal = Decimal(1)
    sum_groups: list[SumGroup] = Field(default_factory=list)


class ValueOut(BaseModel):
    model_config = ConfigDict(extra="ignore")
    raw_text: str
    value: Decimal
    page: int
    location_kind: Literal["table", "text"]
    table_id: str | None = None
    row: int | None = None
    col: int | None = None
    label: str = ""
    role: str | None = None
    kind: ValueKind | None = None  # None: code infers it from the role
    unit_multiplier: Decimal = Decimal(1)
    confidence: float | None = Field(default=None, ge=0, le=1)


class ExtractionOut(BaseModel):
    model_config = ConfigDict(extra="ignore")
    tables: list[TableOut] = Field(default_factory=list)
    values: list[ValueOut] = Field(default_factory=list)
    # raw_text of values dropped because they did not fit ValueOut (for example a
    # date given as "2026-03-14" where a number is expected). One bad value does
    # not throw away the rest of the reading; the extractor reports each one.
    unusable: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _drop_unusable_values(cls, data):
        if not isinstance(data, dict) or not isinstance(data.get("values"), list):
            return data
        kept, unusable = [], list(data.get("unusable") or [])
        for v in data["values"]:
            try:
                ValueOut.model_validate(v)
                kept.append(v)
            except ValidationError:
                raw = v.get("raw_text") if isinstance(v, dict) else None
                unusable.append(str(raw) if raw else "a value")
        return {**data, "values": kept, "unusable": unusable}
