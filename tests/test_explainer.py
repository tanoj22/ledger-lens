from core.pipeline import run
from board.explainer import SummaryOut, payload_numbers, summarize, text_is_grounded
from tests.structures import SAMPLES


def _report(name="invoice_wrong_line"):
    return run((SAMPLES / f"{name}.pdf").read_bytes(), use_provider=False)


class _Live:
    name, retries = "live", 0

    def __init__(self, text):
        self.text = text

    def complete_json(self, kind, prompt, schema):
        return SummaryOut(summary=self.text)


def _summ(text):
    r = _report()
    return summarize(r.values, r.checks, r.verdicts, r.pages_processed, _Live(text))


def test_template_names_the_line_error():
    r = _report()
    assert "Line 3: 12 x $45.00 = $540.00, invoice says $504.00." in r.summary
    assert "1 flagged, 1 rejected" in r.summary
    assert "\u2014" not in r.summary  # no em dashes


def test_grounded_llm_summary_kept():
    text = ("Line 3 is wrong: 12 x $45.00 is $540.00 but the invoice prints $504.00. "
            "The subtotal of $2,889.98 matches the corrected line.")
    summary, ai, warnings = _summ(text)
    assert ai == text and warnings == []
    assert summary.startswith("Reviewed")  # the template is always there too


def test_llm_summary_with_invented_number_rejected():
    summary, ai, warnings = _summ("Line 3 should be $560.00, not $504.00.")
    assert "Line 3: 12 x $45.00 = $540.00" in summary and ai == ""
    assert "not in the checks" in warnings[0]


def test_llm_summary_with_invented_percentage_rejected():
    summary, ai, warnings = _summ("Tax was charged at 9.5% instead of the stated rate.")
    assert warnings and summary.startswith("Reviewed") and ai == ""


def test_mock_provider_never_rewrites_summary():
    r = _report()

    class _Mock(_Live):
        name = "mock"
    summary, ai, _ = summarize(r.values, r.checks, r.verdicts, 1, _Mock("Anything"))
    assert summary.startswith("Reviewed") and ai == ""


def test_payload_includes_check_figures():
    r = _report()
    nums = payload_numbers(r.values, r.checks, r.verdicts, 1)
    assert text_is_grounded("$540.00 vs $504.00, difference $36.00, line 3", nums)
    assert not text_is_grounded("$41.00", nums)


def test_empty_report_summary():
    r = _report("scanned_invoice")
    assert r.verdicts == [] and r.summary == ""


def test_ui_shows_template_first_and_ai_summary_below(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from core.schemas import Report
    rep = _report()
    rep = rep.model_copy(update={"ai_summary": "Line 3 is off by $36.00.", "mode": "live"})
    from tests.test_app import APP
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.session_state["result"] = {"name": "x.pdf", "report": rep,
                                  "data": (SAMPLES / "invoice_wrong_line.pdf").read_bytes(),
                                  "note": ""}
    at.run()
    md = [m.value for m in at.markdown]
    i_tmpl = next(i for i, m in enumerate(md) if m.startswith("Reviewed"))
    i_ai = md.index("**AI summary**")
    assert i_tmpl < i_ai
    assert any(c.value == "Line 3 is off by $36.00." for c in at.caption)
