from decimal import Decimal as D

import pymupdf
import pytest

from core.matching import match_quote
from core.pdf import intake
from core.schemas import ExtractedValue
from specialists.math_checker import run as math_run
from specialists.source_verifier import verify
from tests.structures import SAMPLES, bank, invoice


def _intake(name):
    return intake((SAMPLES / f"{name}.pdf").read_bytes())


def _val(raw, value, page=1, vid="x", label="", bbox=None):
    return ExtractedValue(id=vid, raw_text=raw, value=D(value), page=page, label=label,
                          location_kind="text", bbox=bbox)


def _pdf(pages: list[str]) -> bytes:
    with pymupdf.open() as doc:
        for text in pages:
            doc.new_page().insert_text((72, 72), text)
        return doc.tobytes()


def _one(values, r):
    return verify(values, r.tokens, r.page_texts)


# ---------- the four outcomes ----------

def test_found_exact():
    v, = _one([_val("$504.00", "504.00")], _intake("invoice_wrong_line"))
    assert v.source_status == "found_exact" and v.source_page == 1
    assert v.bbox is not None and v.decimals == 2


def test_found_normalized():
    r = intake(_pdf(["Opening balance 1,234.56 and costs (320)"]))
    a, b = verify([_val("1234.56", "1234.56", vid="a"), _val("-320", "-320", vid="b")],
                  r.tokens, r.page_texts)
    assert a.source_status == "found_normalized"
    assert b.source_status == "found_normalized"


def test_found_other_page():
    r = intake(_pdf(["Summary page", "Total due $77.10"]))
    v, = verify([_val("$77.10", "77.10", page=1)], r.tokens, r.page_texts)
    assert v.source_status == "found_other_page" and v.source_page == 2
    assert "page 2" in v.source_note


def test_not_found_injected_value():
    v, = _one([_val("$999.99", "999.99")], _intake("invoice_wrong_line"))
    assert v.source_status == "not_found" and v.bbox is None
    assert "not on any processed page" in v.source_note


def test_llm_silent_fix_is_not_accepted():
    # The extractor "corrected" the wrong line: text says $504.00, value says 540.
    v, = _one([_val("$504.00", "540.00")], _intake("invoice_wrong_line"))
    assert v.source_status == "not_found" and "Not corrected" in v.source_note


def test_misread_digits_not_found():
    # Model read $540.00 where the page prints $504.00.
    v, = _one([_val("$540.00", "540.00")], _intake("invoice_wrong_line"))
    assert v.source_status == "not_found"


def test_precision_must_match():
    r = intake(_pdf(["Amount 540.00"]))
    v, = verify([_val("540", "540")], r.tokens, r.page_texts)
    assert v.source_status == "not_found"


def test_percent_inside_parentheses_is_a_positive_rate():
    v, = _one([_val("8.25%", "8.25", label="Tax (8.25%)")], _intake("invoice_clean"))
    assert v.source_status == "found_exact"


def test_scale_word_phrase_and_merged_token():
    r = intake(_pdf(["Revenue grew to 4.2 billion this year."]))
    a, = verify([_val("4.2 billion", "4200000000")], r.tokens, r.page_texts)
    b, = verify([_val("Revenue grew to 4.2 billion", "4200000000")], r.tokens, r.page_texts)
    assert a.source_status == "found_exact"
    assert b.source_status == "found_exact" and b.bbox is not None


def test_one_printed_figure_backs_one_value():
    r = intake(_pdf(["Revenue grew to 4.2 billion this year."]))
    a, b = verify([_val("4.2 billion", "4200000000", vid="a"),
                   _val("4.2 billion", "4200000000", vid="b")], r.tokens, r.page_texts)
    assert a.source_status == "found_exact"
    assert b.source_status == "not_found" and "already matched" in b.source_note


def test_phrase_not_on_page():
    r = intake(_pdf(["Revenue grew to 4.2 billion this year."]))
    v, = verify([_val("Revenue fell to 4.2 billion", "4200000000")], r.tokens, r.page_texts)
    assert v.source_status == "not_found"


def test_input_list_unchanged():
    values = [_val("$504.00", "504.00")]
    r = _intake("invoice_wrong_line")
    verify(values, r.tokens, r.page_texts)
    assert values[0].source_status is None


# ---------- duplicates map to distinct boxes ----------

def test_identical_figures_on_one_line_get_distinct_boxes():
    values, _ = invoice("invoice_clean")
    r = _intake("invoice_clean")
    out = {v.id: v for v in verify(values, r.tokens, r.page_texts)}
    price, amount = out["t1.r4.c2"], out["t1.r4.c3"]  # Support plan: $250.00 and $250.00
    assert price.bbox != amount.bbox
    assert price.bbox[0] < amount.bbox[0]
    assert abs(price.bbox[1] - amount.bbox[1]) < 3


def test_bbox_hint_picks_nearest():
    # The same figure twice on one page; the extractor's bbox points at the lower one.
    with pymupdf.open() as doc:
        p = doc.new_page()
        p.insert_text((72, 72), "Fee 10.00")
        p.insert_text((72, 400), "Fee 10.00")
        r = intake(doc.tobytes())
    v, = verify([_val("10.00", "10.00", bbox=(90, 390, 120, 402))], r.tokens, r.page_texts)
    assert v.bbox[1] > 300


# ---------- verifier feeding the math checker on real samples ----------

@pytest.mark.parametrize("name,builder", [("invoice_clean", invoice),
                                          ("invoice_wrong_line", invoice),
                                          ("bank_statement_break", lambda n: bank(n))])
def test_all_sample_values_found_exact(name, builder):
    values, table = builder(name)
    for v in values:
        v.source_status = None
    r = _intake(name)
    out = verify(values, r.tokens, r.page_texts)
    assert {v.source_status for v in out} == {"found_exact"}
    assert len({v.bbox for v in out}) == len(out)  # every value has its own box


def test_wrong_line_end_to_end_through_verifier():
    values, table = invoice("invoice_wrong_line")
    for v in values:
        v.source_status = None
    r = _intake("invoice_wrong_line")
    checks = math_run(verify(values, r.tokens, r.page_texts), [table])
    sum_check = next(c for c in checks if c.rule_id == "sum_lines")
    assert sum_check.blame == ["t1.r3.c3"]


def test_not_found_input_skips_math():
    values, table = invoice("invoice_clean")
    for v in values:
        v.source_status = None
        if v.id == "t1.r1.c3":  # claim line 1 amount is $1,600.00
            v.raw_text, v.value = "$1,600.00", D("1600.00")
    r = _intake("invoice_clean")
    out = verify(values, r.tokens, r.page_texts)
    assert next(v for v in out if v.id == "t1.r1.c3").source_status == "not_found"
    checks = {c.id: c for c in math_run(out, [table])}
    assert checks["qty_x_price:t1:r1"].status == "skipped"
    assert checks["sum_lines:t1"].status == "skipped"


# ---------- ported matcher ----------

def test_match_quote_modes():
    text = "Payment due within 30 days. All amounts in US dollars."
    assert match_quote("within 30 days", text)[0] == "exact"
    assert match_quote("within  30\u00a0days", text)[0] == "normalized"
    assert match_quote("Payment due withn 30 days. All amounts", text)[0] == "fuzzy"
    assert match_quote("Payment due within 60 days. All amounts", text) is None
