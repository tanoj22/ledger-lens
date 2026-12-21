import hashlib
import json
from decimal import Decimal as D

import pytest

from core.pdf import intake
from core.schemas import ExtractionOut
from llm.base import call_validated, get_mode, get_provider
from core.pdf import table_candidates
from llm import heuristic
from llm.heuristic import column_role, row_role
from llm.mock_provider import MockProvider, fixture_path, record
from specialists.extractor import extract
from specialists.math_checker import run as math_run
from specialists.source_verifier import verify
from tests.structures import SAMPLES


def _load(name):
    data = (SAMPLES / f"{name}.pdf").read_bytes()
    return data, intake(data), hashlib.sha256(data).hexdigest()


def _pipeline(name, provider=None):
    data, r, _ = _load(name)
    ex = extract(data, r, provider)
    values = verify(ex.values, r.tokens, r.page_texts)
    return ex, values, math_run(values, ex.tables)


# ---------- heuristic fallback on the samples ----------

def test_heuristic_wrong_line_reaches_blame():
    ex, values, checks = _pipeline("invoice_wrong_line")
    assert ex.mode == "degraded" and any("rules only" in w for w in ex.warnings)
    assert {v.source_status for v in values} == {"found_exact"}
    s = next(c for c in checks if c.rule_id == "sum_lines")
    assert s.blame == ["p1t1.r3.c3"]
    assert next(c for c in checks if c.rule_id == "tax_rate").status == "pass"


def test_heuristic_clean_invoice_all_pass():
    _, _, checks = _pipeline("invoice_clean")
    assert len(checks) == 7 and all(c.status == "pass" for c in checks)


def test_heuristic_bank_blames_misprinted_balance():
    _, _, checks = _pipeline("bank_statement_break")
    failed = [c for c in checks if c.status == "fail"]
    assert len(failed) == 2 and all(c.blame == ["p1t1.r5.c4"] for c in failed)


def test_scanned_has_nothing_to_extract():
    data, r, _ = _load("scanned_invoice")
    ex = extract(data, r, None)
    assert ex.values == [] and ex.tables == []


@pytest.mark.parametrize("header,role", [
    ("Qty", "quantity"), ("Hours", "quantity"), ("Unit Price", "unit_price"),
    ("Rate", "unit_price"), ("Tax rate", "tax_rate"), ("Amount", "amount"),
    ("Line Total", "amount"), ("Withdrawals", "debit"), ("Deposits", "credit"),
    ("Balance", "balance"), ("Description", "label"), ("Date", "other"), ("2025", "other")])
def test_column_keywords(header, role):
    assert column_role(header) == role


@pytest.mark.parametrize("label,bal,role", [
    ("Subtotal", False, "subtotal"), ("Tax (8.25%)", False, "tax"), ("Sales tax", False, "tax"),
    ("Income before taxes", False, "line_item"), ("Discount", False, "discount"),
    ("Total", False, "total"), ("Amount due", False, "total"), ("Total revenue", False, "total"),
    ("Opening balance", True, "opening_balance"), ("Closing balance", True, "closing_balance"),
    ("Rent payment", True, "transaction"), ("Consulting hours", False, "line_item")])
def test_row_keywords(label, bal, role):
    assert row_role(label, bal) == role


# ---------- mock provider ----------

def _fixture(tmp_path, doc_hash, payload):
    p = fixture_path(doc_hash, "extract", tmp_path)
    p.write_text(json.dumps(payload), encoding="utf-8")
    return MockProvider(doc_hash, tmp_path)


def _invoice_payload(line3_raw="$504.00", line3_value="504.00"):
    """A complete AI-style reading of invoice_wrong_line: the rules' output with
    a confidence, no kind fields, and line 3's amount as given."""
    data, r, _ = _load("invoice_wrong_line")
    out = heuristic.extract(table_candidates(data, r.pages_processed), r.page_texts)
    payload = out.model_dump(mode="json")
    payload["_note"] = "hand-written test fixture"
    for v in payload["values"]:
        v.pop("kind", None)
        v["confidence"] = 0.95
        if (v["row"], v["col"]) == (3, 3):
            v["raw_text"], v["value"] = line3_raw, line3_value
    return payload


def test_mock_fixture_used(tmp_path):
    data, r, h = _load("invoice_wrong_line")
    ex = extract(data, r, _fixture(tmp_path, h, _invoice_payload()))
    assert ex.mode == "mock" and not ex.warnings
    assert len(ex.values) == 16 and ex.values[0].role_confidence == 0.95
    assert not any(v.role_notes for v in ex.values)  # AI and rules agree
    checks = math_run(verify(ex.values, r.tokens, r.page_texts), ex.tables)
    line3 = next(c for c in checks if c.id == "qty_x_price:p1t1:r3")
    assert line3.status == "fail" and "invoice says $504.00" in line3.detail


def test_mock_fixture_with_silent_fix_is_caught_downstream(tmp_path):
    # The recorded model "fixed" line 3 to 540: the extractor passes it on as is,
    # and the source verifier rejects it.
    data, r, h = _load("invoice_wrong_line")
    ex = extract(data, r, _fixture(tmp_path, h, _invoice_payload("$540.00", "540.00")))
    v = next(v for v in verify(ex.values, r.tokens, r.page_texts) if v.id == "p1t1.r3.c3")
    assert v.raw_text == "$540.00" and v.source_status == "not_found"


def test_mock_bad_schema_falls_back(tmp_path):
    data, r, h = _load("invoice_clean")
    ex = extract(data, r, _fixture(tmp_path, h, {"tables": [{"id": "p1t1", "page": "one"}]}))
    assert ex.mode == "degraded" and "format" in ex.warnings[0]
    assert len(ex.values) == 16  # heuristic took over


def test_one_unusable_value_is_dropped_not_the_whole_reading(tmp_path):
    # Gemini gave an invoice date as value "2026-03-14": that one value is
    # dropped with a warning, and the rest of the AI reading is still used.
    data, r, h = _load("invoice_wrong_line")
    payload = _invoice_payload()
    payload["values"].append({"raw_text": "March 14, 2026", "value": "2026-03-14", "page": 1,
                              "location_kind": "text", "label": "Date", "kind": "date"})
    ex = extract(data, r, _fixture(tmp_path, h, payload))
    assert ex.mode == "mock" and len(ex.values) == 16
    assert ex.warnings == ["Dropped March 14, 2026: the AI gave it in a form that is not a number."]
    checks = math_run(verify(ex.values, r.tokens, r.page_texts), ex.tables)
    assert next(c for c in checks if c.id == "qty_x_price:p1t1:r3").status == "fail"


def test_mock_missing_fixture_falls_back(tmp_path):
    data, r, h = _load("invoice_clean")
    ex = extract(data, r, MockProvider(h, tmp_path))
    assert ex.mode == "degraded" and "No recorded AI response" in ex.warnings[0]


def test_mock_unreadable_fixture_falls_back(tmp_path):
    data, r, h = _load("invoice_clean")
    fixture_path(h, "extract", tmp_path).write_text("{not json", encoding="utf-8")
    ex = extract(data, r, MockProvider(h, tmp_path))
    assert ex.mode == "degraded"


def test_record_round_trip(tmp_path):
    out = ExtractionOut.model_validate(_invoice_payload())
    record("abc123", "extract", out, note="test", directory=tmp_path)
    again = MockProvider("abc123", tmp_path).complete_json("extract", "", ExtractionOut)
    assert again == out


# ---------- code checks on the extractor output ----------

def test_bad_references_dropped(tmp_path):
    data, r, h = _load("invoice_clean")
    payload = _invoice_payload()
    payload["tables"].append({"id": "p9t9", "page": 1, "column_roles": [], "row_roles": []})
    payload["values"] += [
        {"raw_text": "$1.00", "value": "1.00", "page": 1, "location_kind": "table",
         "table_id": "p1t1", "row": 40, "col": 3},
        {"raw_text": "$1.00", "value": "1.00", "page": 7, "location_kind": "text"},
        dict(payload["values"][0]),  # duplicate cell
    ]
    ex = extract(data, r, _fixture(tmp_path, h, payload))
    assert ex.mode == "mock" and len(ex.values) == 16
    assert sum("Dropped" in w for w in ex.warnings) == 3


def test_short_roles_padded_with_warning(tmp_path):
    data, r, h = _load("invoice_clean")
    payload = _invoice_payload()
    payload["tables"][0]["row_roles"] = ["header", "line_item"]
    ex = extract(data, r, _fixture(tmp_path, h, payload))
    assert len(ex.tables[0].row_roles) == 8
    assert any("did not cover" in w for w in ex.warnings)
    # The padded rows hold figures, so the rules' reading is used and they are flagged.
    assert ex.tables[0].row_roles[5] == "subtotal" and ex.tables[0].row_roles[3] == "line_item"
    sub = next(v for v in ex.values if v.row == 5)
    assert sub.role_notes and "label says subtotal" in sub.role_notes[0]


# ---------- provider plumbing ----------

class _Flaky:
    name, retries = "live", 1

    def __init__(self, failures):
        self.failures, self.calls = failures, 0

    def complete_json(self, kind, prompt, schema):
        self.calls += 1
        if self.calls <= self.failures:
            raise TimeoutError("slow")
        return {"tables": [], "values": []}  # a dict is validated by the caller


def test_retry_once_then_succeed():
    p = _Flaky(1)
    out, reason = call_validated(p, "extract", "", ExtractionOut)
    assert out is not None and p.calls == 2 and reason == ""


def test_retry_once_then_give_up():
    p = _Flaky(5)
    out, reason = call_validated(p, "extract", "", ExtractionOut)
    assert out is None and p.calls == 2 and "TimeoutError" in reason


def test_mode_defaults(monkeypatch):
    monkeypatch.delenv("REVIEWBOARD_LLM_MODE", raising=False)
    assert get_mode() == "mock"
    monkeypatch.setenv("REVIEWBOARD_LLM_MODE", "nonsense")
    assert get_mode() == "mock"
    monkeypatch.setenv("REVIEWBOARD_LLM_MODE", "LIVE")
    assert get_mode() == "live"


def test_live_without_provider_is_degraded(monkeypatch):
    data, r, h = _load("invoice_clean")
    ex = extract(data, r, get_provider(h, "live"))
    assert ex.mode == "degraded" and len(ex.values) == 16


def test_extractor_never_raises_on_garbage():
    ex = extract(b"garbage", intake(b"garbage"), None)
    assert ex.values == []


# ---------- value kinds ----------

def _kind_payload(extra_values):
    p = _invoice_payload()
    p["values"] += extra_values
    return p


def test_kinds_split_financial_from_ignored(tmp_path):
    from core.pipeline import run
    data, r, h = _load("invoice_wrong_line")
    extra = [
        {"raw_text": "2026", "value": "2026", "page": 1, "location_kind": "text",
         "label": "Invoice date", "kind": "date"},
        {"raw_text": "1042", "value": "1042", "page": 1, "location_kind": "text",
         "label": "Invoice number", "kind": "identifier"},
    ]
    rep = run(data, provider=_fixture(tmp_path, h, _kind_payload(extra)))
    assert {v.raw_text for v in rep.ignored} == {"2026", "1042"}
    assert all(d.value_id not in {v.id for v in rep.ignored} for d in rep.verdicts)
    assert len(rep.verdicts) == 16


def test_heuristic_sets_kinds():
    data, r, _ = _load("invoice_clean")
    ex = extract(data, r, None)
    kinds = {v.raw_text: v.kind for v in ex.values}
    assert kinds["12"] == "quantity" and kinds["8.25%"] == "rate" and kinds["$540.00"] == "amount"


def test_kind_cannot_hide_a_figure_in_an_amount_column(tmp_path):
    data, r, h = _load("invoice_wrong_line")
    p = _invoice_payload()
    for v in p["values"]:
        if v["raw_text"] == "$504.00":
            v["kind"] = "identifier"  # e.g. a model talked into hiding the wrong line
    ex = extract(data, r, _fixture(tmp_path, h, p))
    v = next(v for v in ex.values if v.raw_text == "$504.00")
    assert v.kind == "amount"
    assert any("labeled identifier" in w for w in ex.warnings)


def test_currency_text_value_cannot_be_hidden(tmp_path):
    data, r, h = _load("invoice_wrong_line")
    p = _invoice_payload()
    p["values"].append({"raw_text": "$3,128.40", "value": "3128.40", "page": 1,
                        "location_kind": "text", "kind": "other"})
    ex = extract(data, r, _fixture(tmp_path, h, p))
    assert next(v for v in ex.values if v.location_kind == "text").kind == "amount"


def test_missing_kind_inferred_from_role(tmp_path):
    data, r, h = _load("invoice_wrong_line")
    ex = extract(data, r, _fixture(tmp_path, h, _invoice_payload()))  # no kind fields
    assert {v.kind for v in ex.values} == {"quantity", "amount", "rate"}
