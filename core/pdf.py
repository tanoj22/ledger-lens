"""Intake: validate an upload, open it, and build the token index.

intake() never raises. Every failure comes back as a status with a plain
reason the UI can show as is.
"""
import io
import logging
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

import pdfplumber
import pymupdf

from core.numbers import detect_unit_multiplier, parse_number, scale_word
from core.schemas import Token

log = logging.getLogger(__name__)

MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 3
NO_TEXT_MESSAGE = ("This page is an image. No numbers can be traced to text, "
                   "so nothing is verified.")

IntakeStatus = Literal["ok", "no_text_layer", "rejected"]


@dataclass
class IntakeResult:
    status: IntakeStatus
    reason: str = ""
    page_count: int = 0
    pages_processed: int = 0
    tokens: list[Token] = field(default_factory=list)
    page_texts: list[str] = field(default_factory=list)  # index 0 is page 1
    warnings: list[str] = field(default_factory=list)


def _reject(reason: str, **kw) -> IntakeResult:
    return IntakeResult(status="rejected", reason=reason, **kw)


def intake(data: bytes, max_pages: int = MAX_PAGES, max_bytes: int = MAX_BYTES) -> IntakeResult:
    try:
        return _intake(data, max_pages, max_bytes)
    except Exception:  # last line of defense: the app must never crash on an upload
        log.exception("intake failed")
        return _reject("The file could not be read. It may be damaged.")


def _intake(data: bytes, max_pages: int, max_bytes: int) -> IntakeResult:
    if not data:
        return _reject("The file is empty.")
    if len(data) > max_bytes:
        return _reject(f"The file is {len(data) / 1024 / 1024:.1f} MB. "
                       f"The limit is {max_bytes / 1024 / 1024:.0f} MB.")
    # Magic bytes, not the extension. The spec allows junk before the header
    # within the first 1024 bytes.
    if b"%PDF-" not in data[:1024]:
        return _reject("This file is not a PDF. Its contents do not start with a PDF header.")

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        return _reject("This PDF could not be opened. It may be damaged or incomplete.")
    with doc:
        if doc.needs_pass:
            return _reject("This PDF is password protected. Remove the password and upload it again.")
        page_count = doc.page_count
        # PyMuPDF opens empty-password files silently; metadata still names the encryption.
        encrypted_no_password = bool((doc.metadata or {}).get("encryption"))
    if page_count == 0:
        return _reject("This PDF has no pages.")

    warnings: list[str] = []
    if encrypted_no_password:
        warnings.append("This PDF has usage restrictions but no open password. It was read normally.")
    n = min(page_count, max_pages)
    if page_count > max_pages:
        warnings.append(f"Processed the first {n} of {page_count} pages.")

    tokens: list[Token] = []
    texts: list[str] = []
    text_pages: list[int] = []
    try:
        pdf = pdfplumber.open(io.BytesIO(data))
    except Exception:
        return _reject("This PDF could not be opened. It may be damaged or incomplete.",
                       page_count=page_count)
    with pdf:
        for i in range(n):
            pno = i + 1
            try:
                page = pdf.pages[i]
                words = page.extract_words()
                texts.append(page.extract_text() or "")
            except Exception:
                warnings.append(f"Page {pno} could not be read and was skipped.")
                texts.append("")
                continue
            if any(any(c.isalnum() for c in w["text"]) for w in words):
                text_pages.append(pno)
            tokens.extend(_page_tokens(pno, words))

    if not text_pages:
        return IntakeResult(status="no_text_layer", reason=NO_TEXT_MESSAGE,
                            page_count=page_count, pages_processed=n,
                            page_texts=texts, warnings=warnings)
    for pno in range(1, n + 1):
        if pno not in text_pages:
            warnings.append(f"Page {pno} is an image with no text layer. "
                            "Nothing on it can be verified.")
    return IntakeResult(status="ok", page_count=page_count, pages_processed=n,
                        tokens=tokens, page_texts=texts, warnings=warnings)


def _bbox(w: dict) -> tuple[float, float, float, float]:
    return (round(w["x0"], 2), round(w["top"], 2), round(w["x1"], 2), round(w["bottom"], 2))


def _union(a: tuple, b: tuple) -> tuple[float, float, float, float]:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _token(page: int, text: str, bbox: tuple) -> Token:
    p = parse_number(text)
    if p is None:
        return Token(page=page, text=text, bbox=bbox)
    return Token(page=page, text=text, bbox=bbox, value=p.value, decimals=p.decimals,
                 ambiguous_format=p.ambiguous_format)


def _same_line(a: dict, b: dict) -> bool:
    return abs(a["top"] - b["top"]) < 3 and 0 <= b["x0"] - a["x1"] < 15


def _page_tokens(page: int, words: list[dict]) -> list[Token]:
    """One token per word, plus merged tokens for figures pdfplumber splits:
    '4.2' + 'billion' and '$' + '1,234.56'. Merged tokens are added, the
    single words stay, so a match can use either."""
    out = [_token(page, w["text"], _bbox(w)) for w in words]
    for a, b in zip(words, words[1:]):
        if not _same_line(a, b):
            continue
        merged = None
        if parse_number(a["text"]) is not None and scale_word(b["text"]) is not None:
            merged = f"{a['text']} {b['text'].rstrip('.,;)')}"
        elif a["text"] in {"$", "€", "£", "₹"} and parse_number(b["text"]) is not None:
            merged = a["text"] + b["text"]
        if merged:
            out.append(_token(page, merged, _union(_bbox(a), _bbox(b))))
    return out


def render_page(data: bytes, page_no: int, dpi: int = 110) -> bytes | None:
    """PNG of one page (1-based) for display. None if it cannot be rendered."""
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return doc[page_no - 1].get_pixmap(dpi=dpi).tobytes("png")
    except Exception:
        log.exception("render failed")
        return None


def unit_multiplier_for_page(text: str) -> Decimal:
    """Table-level multiplier from a header like '(in millions)'; 1 if none."""
    return detect_unit_multiplier(text) or Decimal(1)


@dataclass
class TableCandidate:
    id: str          # "p1t1": page 1, first table
    page: int
    rows: list[list[str]]  # cells as printed; None cells become ""


_TEXT_STRATEGY = {"vertical_strategy": "text", "horizontal_strategy": "text"}
_CURRENCY = {"$", "€", "£", "₹"}


def _realign(rows: list[list[str]]) -> list[list[str]]:
    """Undo column splits caused by a currency sign in its own cell.

    Statements print "$" only on some rows, often in a cell of its own, so the
    same year's figures fall into two neighbouring columns:
        ["Cash", "$", "36,305", "", "$", "35,934"]
        ["Marketable securities", "20,417", "", "", "18,763", ""]
    Two neighbouring columns are merged only when a lone sign caused the split:
    some row has the sign in the left one and a figure in the right one, and no
    row has figures in both. Columns that are then empty everywhere are dropped.
    Columns like Debit and Credit (complementary, but no lone sign) are kept.
    """
    width = max((len(r) for r in rows), default=0)
    grid = [list(r) + [""] * (width - len(r)) for r in rows]
    lone = {(i, j) for i, r in enumerate(grid) for j, c in enumerate(r) if c in _CURRENCY}
    if not lone:
        return rows
    for i, j in lone:
        grid[i][j] = ""
    j = 0
    while j < len(grid[0]) - 1:
        caused = any((i, j) in lone and grid[i][j + 1] for i in range(len(grid)))
        clash = any(r[j] and r[j + 1] for r in grid)
        if caused and not clash:
            for r in grid:
                r[j] = r[j] or r[j + 1]
                del r[j + 1]
            lone = {(i, c - 1 if c > j else c) for i, c in lone}
        else:
            j += 1
    keep = [j for j in range(len(grid[0])) if any(r[j] for r in grid)]
    return [[r[j] for j in keep] for r in grid]


def _text_tables(page) -> list[list[list[str]]]:
    """Tables found by text alignment, with each cell rebuilt from whole words.

    pdfplumber crops this strategy's cells by character, so a word that crosses
    a column edge is cut in two ("1010 Checking" read as "10" and "10 Checking",
    "(1,250,000)" losing its brackets). The pieces are not in the document and
    would be rejected as not found. Each word goes to the cell holding its
    center instead, so a cell only ever holds whole words.
    """
    words = page.extract_words()
    out = []
    for table in page.find_tables(_TEXT_STRATEGY):
        rows = []
        for row in table.rows:
            cells = []
            for c in row.cells:
                if c is None:
                    cells.append("")
                    continue
                x0, top, x1, bottom = c
                cells.append(" ".join(
                    w["text"] for w in words
                    if x0 <= (w["x0"] + w["x1"]) / 2 < x1
                    and top <= (w["top"] + w["bottom"]) / 2 < bottom))
            rows.append(cells)
        out.append(rows)
    return out


def table_candidates(data: bytes, pages: int) -> list[TableCandidate]:
    """pdfplumber tables on the first `pages` pages. Ruled tables first; if a
    page has none, the text-alignment strategy is tried (common in annual
    reports). Never raises: a page that fails gives no candidates."""
    out: list[TableCandidate] = []
    try:
        pdf = pdfplumber.open(io.BytesIO(data))
    except Exception:
        return out
    with pdf:
        for i in range(min(pages, len(pdf.pages))):
            try:
                page = pdf.pages[i]
                tables = page.extract_tables() or _text_tables(page)
            except Exception:
                log.exception("table extraction failed on page %d", i + 1)
                continue
            k = 0
            for t in tables:
                rows = _realign([[(c or "").strip() for c in row] for row in t if row])
                if len(rows) < 2 or not any(any(c for c in r) for r in rows):
                    continue
                k += 1
                out.append(TableCandidate(id=f"p{i + 1}t{k}", page=i + 1, rows=rows))
    return out


# Verdict colors as RGB 0..1 for PyMuPDF drawing.
VERDICT_COLORS = {
    "verified": (0.13, 0.55, 0.27),
    "flagged": (0.85, 0.55, 0.0),
    "rejected": (0.80, 0.12, 0.12),
}
SELECTED_COLOR = (0.10, 0.35, 0.85)


def render_overlay(data: bytes, page_no: int, boxes: list[tuple[tuple, str]],
                   selected: tuple | None = None, dpi: int = 110) -> bytes | None:
    """PNG of one page with a box per value, colored by verdict.
    boxes: [(bbox, verdict)]. selected: bbox to draw as the highlighted one.
    The drawing happens on an in-memory copy; nothing is saved. None on failure."""
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            page = doc[page_no - 1]
            for bbox, verdict in boxes:
                color = VERDICT_COLORS.get(verdict, (0.4, 0.4, 0.4))
                r = pymupdf.Rect(bbox) + (-1.5, -1.5, 1.5, 1.5)
                page.draw_rect(r, color=color, fill=color, fill_opacity=0.15, width=1.2)
            if selected is not None:
                r = pymupdf.Rect(selected) + (-4, -4, 4, 4)
                page.draw_rect(r, color=SELECTED_COLOR, width=2.5)
            return page.get_pixmap(dpi=dpi, clip=_content_rect(page)).tobytes("png")
    except Exception:
        log.exception("overlay render failed")
        return None


def _content_rect(page, margin: float = 24) -> "pymupdf.Rect":
    """The part of the page that has text or images, plus a margin, so the
    rendered image is not mostly blank paper. Whole page if nothing is found."""
    rect = pymupdf.Rect()
    for w in page.get_text("words"):
        rect |= pymupdf.Rect(w[:4])
    for info in page.get_image_info():
        rect |= pymupdf.Rect(info["bbox"])
    if rect.is_empty:
        return page.rect
    return (rect + (-margin, -margin, margin, margin)) & page.rect
