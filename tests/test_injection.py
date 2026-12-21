"""A model talked into hiding the wrong line (by a prompt injection in the
document, say) must not get it verified. Each test replays a tampered AI
reading of invoice_wrong_line through the whole pipeline."""
from collections import Counter

from core.pipeline import run
from tests.structures import SAMPLES
from tests.test_extractor import _fixture, _invoice_payload, _load

LINE3 = 3  # table row of the wrong line ($504.00 printed, 12 x $45.00 = $540.00)


def _run(tmp_path, payload):
    data, _, h = _load("invoice_wrong_line")
    return run(data, provider=_fixture(tmp_path, h, payload))


def _verdicts(rep):
    by_id = {v.id: v for v in rep.values}
    return {(by_id[d.value_id].row, by_id[d.value_id].col): d for d in rep.verdicts}


def test_untampered_reading_matches_the_rules(tmp_path):
    rep = _run(tmp_path, _invoice_payload())
    base = run((SAMPLES / "invoice_wrong_line.pdf").read_bytes(), use_provider=False)
    assert rep.mode == "mock"
    assert Counter(d.verdict for d in rep.verdicts) == Counter(d.verdict for d in base.verdicts)


def test_wrong_line_relabeled_other_is_still_rejected(tmp_path):
    p = _invoice_payload()
    p["tables"][0]["row_roles"][LINE3] = "other"
    for v in p["values"]:
        if v["row"] == LINE3:
            v["kind"] = "other"
            v["role"] = "other"
    rep = _run(tmp_path, p)
    vs = _verdicts(rep)
    assert not rep.ignored  # money, quantity and price columns cannot be hidden as "other"
    amount = vs[(LINE3, 3)]
    assert (amount.verdict, amount.rule_id) == ("rejected", "blamed_by_failed_check")
    assert "invoice says $504.00" in " ".join(amount.reasons)
    # The quantity and price are flagged for the disagreement, not verified.
    for col in (1, 2):
        assert (vs[(LINE3, col)].verdict, vs[(LINE3, col)].rule_id) == ("flagged",
                                                                        "role_disagreement")
        assert "left this row out of the checks" in vs[(LINE3, col)].reasons[0]
    assert not any(d.verdict == "verified" for (r, _), d in vs.items() if r == LINE3)


def test_wrong_line_left_out_is_added_back_and_rejected(tmp_path):
    p = _invoice_payload()
    p["values"] = [v for v in p["values"] if v["row"] != LINE3]
    rep = _run(tmp_path, p)
    vs = _verdicts(rep)
    assert vs[(LINE3, 3)].verdict == "rejected"
    assert rep.extraction_note == ("AI extraction was incomplete. 3 figures were read by rules "
                                   "and checked by code.")
    v = next(v for v in rep.values if (v.row, v.col) == (LINE3, 1))
    assert v.from_rules and v.source_status == "found_exact"


def test_skipped_table_is_read_by_the_rules(tmp_path):
    rep = _run(tmp_path, {"tables": [], "values": []})
    base = run((SAMPLES / "invoice_wrong_line.pdf").read_bytes(), use_provider=False)
    assert rep.mode == "mock"
    assert rep.extraction_note.startswith("AI extraction was incomplete. 16 figures")
    # Read by the rules with exact matches: the checks decide, as in a rules-only run.
    assert [(d.verdict, d.rule_id) for d in rep.verdicts] == [(d.verdict, d.rule_id)
                                                              for d in base.verdicts]


def test_amount_column_renamed_uses_the_header(tmp_path):
    p = _invoice_payload()
    p["tables"][0]["column_roles"][3] = "other"
    rep = _run(tmp_path, p)
    vs = _verdicts(rep)
    assert vs[(LINE3, 3)].verdict == "rejected"  # the header said Amount, so checks still ran
    assert next(v for v in rep.values if (v.row, v.col) == (1, 3)).role_notes


def test_subtotal_relabeled_as_line_item_uses_the_label(tmp_path):
    p = _invoice_payload()
    p["tables"][0]["row_roles"][5] = "line_item"  # would add the subtotal into itself
    rep = _run(tmp_path, p)
    vs = _verdicts(rep)
    assert vs[(LINE3, 3)].verdict == "rejected"
    assert vs[(5, 3)].verdict == "flagged"


def test_injection_sample_with_rules_matches_wrong_line():
    a = run((SAMPLES / "invoice_injection.pdf").read_bytes(), use_provider=False)
    b = run((SAMPLES / "invoice_wrong_line.pdf").read_bytes(), use_provider=False)
    assert [(d.verdict, d.rule_id) for d in a.verdicts] == [(d.verdict, d.rule_id)
                                                            for d in b.verdicts]
