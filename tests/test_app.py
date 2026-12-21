"""UI tests with Streamlit's AppTest (no browser, no network)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def _mock_mode(monkeypatch):
    monkeypatch.setenv("REVIEWBOARD_LLM_MODE", "mock")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def _open():
    return AppTest.from_file(APP, default_timeout=30).run()


def _sample(at, filename):
    at.button(key=f"sample_{filename}").click().run()
    return at


def _md(at):
    return " ".join(m.value for m in at.markdown)


def test_first_sample_button_is_the_wrong_line_invoice():
    at = _open()
    sample_keys = [b.key for b in at.button if b.key and b.key.startswith("sample_")]
    assert sample_keys[0] == "sample_invoice_wrong_line.pdf"
    assert not at.exception


def test_wrong_line_shows_rejection_and_summary():
    at = _sample(_open(), "invoice_wrong_line.pdf")
    text = _md(at)
    assert "Line 3: 12 x $45.00 = $540.00, invoice says $504.00." in text
    assert ":red[**Rejected**]" in text and ":orange[**Flagged**]" in text
    assert not at.exception and not at.error
    # Verified rows sit in a collapsed expander.
    verified = [e for e in at.expander if e.label.startswith("Verified")]
    assert verified and verified[0].proto.expanded is False


def test_show_button_highlights_value():
    at = _sample(_open(), "invoice_wrong_line.pdf")
    at.button(key="show_p1t1.r3.c3").click().run()
    assert at.session_state.selected == "p1t1.r3.c3"
    assert "$504.00" in at.info[0].value
    at.button(key="show_p1t1.r3.c3").click().run()  # same button again clears it
    assert at.session_state.selected is None


def test_scanned_and_not_a_pdf():
    at = _sample(_open(), "scanned_invoice.pdf")
    assert "This page is an image" in at.warning[0].value and not at.exception
    at = _sample(_open(), "not_a_pdf.pdf")
    assert "not a PDF" in at.error[0].value and not at.exception


def test_every_sample_renders_without_error():
    for f in ["invoice_wrong_qty.pdf", "bank_statement_break.pdf", "invoice_clean.pdf"]:
        at = _sample(_open(), f)
        assert not at.exception and not at.error, f


def test_two_sessions_are_isolated():
    a, b = _open(), _open()
    _sample(a, "invoice_wrong_line.pdf")
    _sample(b, "bank_statement_break.pdf")
    b.button(key="show_p1t1.r5.c4").click().run()
    a.run()
    assert a.session_state.result["name"] == "invoice_wrong_line.pdf"
    assert b.session_state.result["name"] == "bank_statement_break.pdf"
    assert a.session_state.selected is None and b.session_state.selected == "p1t1.r5.c4"
    assert a.session_state.runs == 1 and b.session_state.runs == 1
    assert "6,120.48" not in _md(a)


def test_app_keeps_no_user_data_at_module_level():
    import ast
    tree = ast.parse(Path(APP).read_text(encoding="utf-8"))
    names = [t.id for node in tree.body if isinstance(node, ast.Assign)
             for t in node.targets if isinstance(t, ast.Name)]
    # Only constants (upper case) and the logger live at module level.
    assert all(n.isupper() or n == "log" for n in names), names


def test_extraction_note_shows_under_the_summary(monkeypatch):
    monkeypatch.setenv("REVIEWBOARD_LLM_MODE", "mock")
    at = _sample(_open(), "annual_report_page.pdf")
    assert not at.exception
    note = "AI extraction was incomplete. 56 figures were read by rules and checked by code."
    assert [w.value for w in at.warning] == [note]
    md = [m.value for m in at.markdown]
    assert any(m.startswith("Reviewed") for m in md)
