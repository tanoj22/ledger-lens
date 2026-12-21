import json
import os
import random
from decimal import Decimal as D
from pathlib import Path

import pymupdf
import pytest

from core.pdf import NO_TEXT_MESSAGE, intake, render_page, unit_multiplier_for_page

SAMPLES = Path(__file__).parent.parent / "samples"


def _bytes(name: str) -> bytes:
    return (SAMPLES / f"{name}.pdf").read_bytes()


def _text_pdf(pages: int, text: str = "Total $100.00") -> bytes:
    with pymupdf.open() as doc:
        for i in range(pages):
            doc.new_page().insert_text((72, 72), f"Page {i + 1}. {text}")
        return doc.tobytes()


# ---- every sample's intake status matches its expected JSON ----

@pytest.mark.parametrize("name", ["invoice_clean", "invoice_wrong_line",
                                  "bank_statement_break", "scanned_invoice", "not_a_pdf"])
def test_sample_status(name):
    exp = json.loads((SAMPLES / "expected" / f"{name}.json").read_text(encoding="utf-8"))
    r = intake(_bytes(name))
    assert r.status == exp["status"]
    if "status_reason_contains" in exp:
        assert exp["status_reason_contains"] in r.reason


def test_token_index_has_values_and_bboxes():
    r = intake(_bytes("invoice_wrong_line"))
    hits = [t for t in r.tokens if t.text == "$504.00"]
    assert len(hits) == 1
    t = hits[0]
    assert t.page == 1 and t.value == D("504.00") and t.decimals == 2
    x0, top, x1, bottom = t.bbox
    assert 0 < x0 < x1 and 0 < top < bottom
    assert any(t.text == "INV-1042" and t.value is None for t in r.tokens)


def test_bank_statement_tokens():
    r = intake(_bytes("bank_statement_break"))
    assert any(t.text == "6,120.48" and t.value == D("6120.48") for t in r.tokens)


def test_scanned_is_no_text_layer_with_zero_tokens():
    r = intake(_bytes("scanned_invoice"))
    assert r.status == "no_text_layer"
    assert r.reason == NO_TEXT_MESSAGE
    assert r.tokens == []
    assert render_page(_bytes("scanned_invoice"), 1)[:8] == b"\x89PNG\r\n\x1a\n"


def test_merged_scale_and_currency_tokens():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Revenue was 4.2 billion and fees were $ 1,234.56")
        data = doc.tobytes()
    texts = {t.text: t for t in intake(data).tokens}
    assert texts["4.2 billion"].value == D("4200000000")
    assert texts["$1,234.56"].value == D("1234.56")


def test_unit_multiplier_from_header():
    assert unit_multiplier_for_page("Statement of Income (in millions)") == D(10) ** 6
    assert unit_multiplier_for_page("Invoice") == D(1)


# ---- invalid inputs: clean rejection, never an exception ----

def test_empty_file():
    r = intake(b"")
    assert r.status == "rejected" and "empty" in r.reason


@pytest.mark.parametrize("seed", range(5))
def test_random_bytes(seed):
    rng = random.Random(seed)
    r = intake(bytes(rng.getrandbits(8) for _ in range(4096)))
    assert r.status == "rejected" and "not a PDF" in r.reason


def test_pdf_header_then_garbage():
    r = intake(b"%PDF-1.7\n" + os.urandom(2048))
    assert r.status == "rejected"


def test_truncated_pdf():
    data = _bytes("invoice_clean")
    r = intake(data[: len(data) // 3])
    assert r.status in {"rejected", "ok"}  # some readers recover partial files; must not raise


def test_oversize():
    r = intake(_text_pdf(1), max_bytes=100)
    assert r.status == "rejected" and "limit" in r.reason


def test_password_protected():
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Total $100.00")
        data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256,
                           user_pw="secret", owner_pw="owner")
    r = intake(data)
    assert r.status == "rejected" and "password" in r.reason


def test_encrypted_without_open_password_is_read_with_warning():
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Total $100.00")
        data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner",
                           permissions=pymupdf.PDF_PERM_PRINT)
    r = intake(data)
    assert r.status == "ok" and r.warnings


def test_zero_pages():
    # A hand-written PDF whose page tree is empty.
    data = (b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
            b"2 0 obj<</Type/Pages/Kids[]/Count 0>>endobj\n"
            b"trailer<</Root 1 0 R>>\n%%EOF")
    r = intake(data)
    assert r.status == "rejected"


def test_fifty_pages_processes_first_three():
    r = intake(_text_pdf(50))
    assert r.status == "ok" and r.page_count == 50 and r.pages_processed == 3
    assert any("first 3 of 50" in w for w in r.warnings)
    assert {t.page for t in r.tokens} == {1, 2, 3}


def test_mixed_text_and_image_pages_warns():
    scanned = pymupdf.open(stream=_bytes("scanned_invoice"), filetype="pdf")
    with pymupdf.open(stream=_text_pdf(1), filetype="pdf") as doc, scanned:
        doc.insert_pdf(scanned)
        data = doc.tobytes()
    r = intake(data)
    assert r.status == "ok"
    assert any("Page 2 is an image" in w for w in r.warnings)


def test_render_bad_input_returns_none():
    assert render_page(b"not a pdf", 1) is None


# ---------- columns split by a lone currency sign ----------

def test_realign_merges_columns_split_by_lone_dollar():
    from core.pdf import _realign
    rows = [["ASSETS:", "", "", "", "", ""],
            ["Cash", "$", "36,305", "", "$", "35,934"],
            ["Marketable securities", "20,417", "", "", "18,763", ""],
            ["Total", "$", "56,722", "", "$", "54,697"]]
    assert _realign(rows) == [["ASSETS:", "", ""], ["Cash", "36,305", "35,934"],
                              ["Marketable securities", "20,417", "18,763"],
                              ["Total", "56,722", "54,697"]]


def test_realign_keeps_debit_and_credit_apart():
    from core.pdf import _realign
    rows = [["Date", "Description", "Debit", "Credit", "Balance"],
            ["03/01", "Payroll", "", "3,200.00", "8,200.00"],
            ["03/03", "Rent", "1,850.00", "", "6,350.00"]]
    assert _realign(rows) == rows  # complementary columns, but no lone sign


def test_realign_keeps_attached_signs():
    from core.pdf import _realign
    rows = [["Item", "Amount"], ["Fee", "$540.00"]]
    assert _realign(rows) == rows


def test_annual_report_page_columns_line_up():
    from core.pdf import table_candidates
    from tests.structures import SAMPLES
    cands = table_candidates((SAMPLES / "annual_report_page.pdf").read_bytes(), 1)
    assert len(cands) == 1
    rows = {r[0]: r[1:] for r in cands[0].rows}
    assert rows["Cash and cash equivalents"] == ["36,305", "35,934"]
    assert rows["Total assets"] == ["404,548", "359,241"]
    assert rows["Accumulated other comprehensive loss"] == ["(6,422)", "(5,571)"]
