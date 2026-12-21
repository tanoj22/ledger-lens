import hashlib
import json
from pathlib import Path

import pytest

from samples.generate_samples import main as generate

SAMPLES = Path(__file__).parent.parent / "samples"
NAMES = ["invoice_clean", "invoice_wrong_line", "invoice_wrong_qty", "invoice_injection",
         "bank_statement_break", "income_statement_break", "balance_sheet_break",
         "annual_report_page",
         "scanned_invoice", "not_a_pdf"]

SUPPLIED = {"annual_report_page"}  # a real filing page, not generated


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_generator_is_reproducible(tmp_path):
    # Mock fixtures are keyed by sha256(pdf_bytes), so committed samples must
    # match a fresh run byte for byte.
    generate(tmp_path)
    for n in NAMES:
        if n in SUPPLIED:
            continue
        assert _sha(tmp_path / f"{n}.pdf") == _sha(SAMPLES / f"{n}.pdf"), n


@pytest.mark.parametrize("name", NAMES)
def test_expected_json_present(name):
    exp = json.loads((SAMPLES / "expected" / f"{name}.json").read_text(encoding="utf-8"))
    assert exp["status"] in {"ok", "no_text_layer", "rejected"}
    assert isinstance(exp["key_verdicts"], list)
