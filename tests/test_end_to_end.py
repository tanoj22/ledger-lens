"""Every sample through the whole pipeline (mock mode, no network) matches its
expected JSON. Plus robustness: nothing an upload can contain makes run() raise."""
import json
import os
from collections import Counter

import pymupdf
import pytest

from core.pipeline import run
from core.schemas import Report
from tests.structures import SAMPLES

NAMES = ["invoice_clean", "invoice_wrong_line", "invoice_wrong_qty", "invoice_injection",
         "bank_statement_break", "income_statement_break", "balance_sheet_break",
         "annual_report_page",
         "scanned_invoice", "not_a_pdf"]


@pytest.fixture(autouse=True)
def _mock_mode(monkeypatch):
    monkeypatch.setenv("REVIEWBOARD_LLM_MODE", "mock")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.mark.parametrize("name", NAMES)
def test_sample_matches_expected(name):
    exp = json.loads((SAMPLES / "expected" / f"{name}.json").read_text(encoding="utf-8"))
    rep = run((SAMPLES / f"{name}.pdf").read_bytes())
    assert rep.status == exp["status"]
    if "status_reason_contains" in exp:
        assert exp["status_reason_contains"] in rep.status_reason
    assert rep.extraction_note == exp.get("extraction_note", "")
    assert exp["complete"]
    counts = Counter(v.verdict for v in rep.verdicts)
    assert {k: counts.get(k, 0) for k in exp["verdict_counts"]} == exp["verdict_counts"]
    checks = Counter(c.status for c in rep.checks)
    assert {k: checks.get(k, 0) for k in exp["check_counts"]} == exp["check_counts"]

    by_id = {v.id: v for v in rep.values}
    for kv in exp["key_verdicts"]:
        matches = [d for d in rep.verdicts if by_id[d.value_id].raw_text == kv["raw_text"]
                   and by_id[d.value_id].label == kv.get("row_label", by_id[d.value_id].label)]
        assert len(matches) == 1, f"{kv['raw_text']} should match one value (add row_label)"
        d = matches[0]
        assert d.verdict == kv["verdict"], (kv["label"], d.rule_id, d.reasons)
        if "coverage" in kv:
            assert d.coverage == kv["coverage"]
        if "rule_id" in kv:
            assert d.rule_id == kv["rule_id"]
        if "reason_contains" in kv:
            assert any(kv["reason_contains"] in r for r in d.reasons), d.reasons


def test_every_verdict_traces_to_page_location_and_rule():
    rep = run((SAMPLES / "invoice_wrong_line.pdf").read_bytes())
    by_id = {v.id: v for v in rep.values}
    for d in rep.verdicts:
        v = by_id[d.value_id]
        assert v.source_page == 1 and v.bbox is not None
        assert v.table_id and v.row is not None and v.col is not None
        assert d.rule_id and d.reasons


def test_report_round_trips_as_json():
    rep = run((SAMPLES / "invoice_wrong_line.pdf").read_bytes())
    again = Report.model_validate_json(rep.model_dump_json())
    assert again == rep


def test_no_text_layer_gives_zero_verdicts():
    rep = run((SAMPLES / "scanned_invoice.pdf").read_bytes())
    assert rep.status == "no_text_layer" and rep.values == [] and rep.verdicts == []


# ---------- robustness: none of these raise ----------

def _encrypted() -> bytes:
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Total $100.00")
        return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="o")


def _many_pages(n=50) -> bytes:
    with pymupdf.open() as doc:
        for i in range(n):
            doc.new_page().insert_text((72, 72), f"Page {i + 1} total $1{i}.00")
        return doc.tobytes()


@pytest.mark.parametrize("data,status", [
    (b"", "rejected"),
    (os.urandom(5000), "rejected"),
    (b"%PDF-1.7\n" + os.urandom(3000), "rejected"),
    (None, "rejected"),  # replaced below by the encrypted file
])
def test_bad_inputs_never_raise(data, status):
    data = _encrypted() if data is None else data
    rep = run(data)
    assert rep.status == status and rep.status_reason and rep.verdicts == []


def test_fifty_page_pdf():
    rep = run(_many_pages())
    assert rep.status == "ok" and rep.pages_processed == 3
    assert any("first 3 of 50" in w for w in rep.warnings)


def test_internal_crash_becomes_error_status(monkeypatch):
    import core.pipeline as p
    monkeypatch.setattr(p.math_checker, "run", lambda *a: 1 / 0)
    rep = run((SAMPLES / "invoice_clean.pdf").read_bytes())
    assert rep.status == "error" and "No verdicts" in rep.status_reason
