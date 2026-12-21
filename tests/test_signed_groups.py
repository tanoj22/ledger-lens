"""Signed components: revenue - cost of revenue = gross profit.

The AI reading here is hand-written (no live fixture is recorded yet): it is
what a correct extractor returns for income_statement_break.pdf, plus
tampered variants. Code checks every sign against the row label."""
import copy
from decimal import Decimal as D

import pytest

from core.pdf import table_candidates
from core.pipeline import run
from core.signs import default_sign, sign_problem
from llm import heuristic
from tests.test_extractor import _fixture, _load

NAME = "income_statement_break"
# Table rows (row 0 is the header, row 4 the "Operating expenses:" heading).
REV, COST, GP, RND, SGA, OPEX, OPINC, OTHER, IBT, TAX, NI = 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12
GROUPS = [
    (GP, [(REV, 1), (COST, -1)]),
    (OPEX, [(RND, 1), (SGA, 1)]),
    (OPINC, [(GP, 1), (OPEX, -1)]),
    (IBT, [(OPINC, 1), (OTHER, 1)]),  # other income is printed (140): already negative
    (NI, [(IBT, 1), (TAX, -1)]),
]
C2025, C2024 = 1, 2


def _payload(groups=GROUPS):
    data, r, _ = _load(NAME)
    out = heuristic.extract(table_candidates(data, r.pages_processed), r.page_texts)
    p = out.model_dump(mode="json")
    t = p["tables"][0]
    t["column_roles"] = ["label", "amount", "amount"]
    t["row_roles"] = ["header", "line_item", "line_item", "subtotal", "header", "line_item",
                      "line_item", "subtotal", "subtotal", "line_item", "subtotal",
                      "line_item", "total"]
    t["sum_groups"] = [{"total_row": tot, "components": [{"row": r_, "sign": s}
                                                         for r_, s in comps]}
                       for tot, comps in groups]
    for v in p["values"]:
        v["confidence"] = 0.9
    return p


def _run(tmp_path, payload):
    data, _, h = _load(NAME)
    return run(data, provider=_fixture(tmp_path, h, payload))


def _at(rep, row, col):
    v = next(v for v in rep.values if (v.row, v.col) == (row, col))
    return v, next(d for d in rep.verdicts if d.value_id == v.id)


def test_correct_signs_pin_the_wrong_subtotal(tmp_path):
    rep = _run(tmp_path, _payload())
    assert rep.mode == "mock"
    assert not any(v.role_notes for v in rep.values)  # every sign agrees with its label
    checks = {c.id: c for c in rep.checks}
    assert len(checks) == 10  # 5 groups x 2 years
    gp = checks["sum_group:p1t1:c1:r3"]
    assert gp.status == "pass" and gp.detail == "Gross profit: 12,480 - 7,310 = 5,170."

    _, op = _at(rep, OPINC, C2025)
    assert (op.verdict, op.rule_id) == ("rejected", "blamed_by_failed_check")
    assert "5,170 - 2,980 = 2,190, document says 2,290" in op.reasons[0]
    _, ibt = _at(rep, IBT, C2025)
    assert (ibt.verdict, ibt.rule_id) == ("flagged", "consistent_with_corrected")
    assert "2,290 + (140) = 2,150, document says 2,050" in ibt.reasons[0]
    assert "consistent with the corrected line" in ibt.reasons[0]

    counts = {k: sum(d.verdict == k for d in rep.verdicts) for k in ("verified", "flagged",
                                                                     "rejected")}
    assert counts == {"verified": 20, "flagged": 1, "rejected": 1}
    assert all(d.verdict == "verified" and d.coverage == "checked"
               for d in rep.verdicts if next(v for v in rep.values
                                             if v.id == d.value_id).col == C2024)
    # Amounts are in millions.
    assert checks["sum_group:p1t1:c1:r8"].expected == D("2190") * 1000000


def test_cost_added_instead_of_subtracted_is_flagged(tmp_path):
    groups = copy.deepcopy(GROUPS)
    groups[0] = (GP, [(REV, 1), (COST, 1)])
    rep = _run(tmp_path, _payload(groups))
    v, d = _at(rep, COST, C2025)
    assert d.verdict == "flagged" and d.rule_id == "role_disagreement"
    assert "The AI adds this row in Gross profit, but its label says to subtract it." == v.role_notes[0]
    _, gp = _at(rep, GP, C2025)
    assert gp.verdict != "verified"  # its sum fails with the wrong sign


def test_double_negative_is_flagged(tmp_path):
    groups = copy.deepcopy(GROUPS)
    groups[3] = (IBT, [(OPINC, 1), (OTHER, -1)])
    rep = _run(tmp_path, _payload(groups))
    v, d = _at(rep, OTHER, C2024)
    assert d.rule_id == "role_disagreement"
    assert "printed as negative, so subtracting it counts it as a positive" in v.role_notes[0]


def test_subtracting_revenue_is_flagged(tmp_path):
    groups = copy.deepcopy(GROUPS)
    groups[0] = (GP, [(REV, -1), (COST, -1)])
    rep = _run(tmp_path, _payload(groups))
    v, d = _at(rep, REV, C2025)
    assert d.rule_id == "role_disagreement"
    assert "no reason to subtract" in v.role_notes[0]


def test_bad_group_dropped_with_warning(tmp_path):
    p = _payload()
    p["tables"][0]["sum_groups"].append({"total_row": 99, "components": [{"row": 1, "sign": 1}]})
    p["tables"][0]["sum_groups"].append({"total_row": 3, "components": [{"row": 3, "sign": 1}]})
    rep = _run(tmp_path, p)
    assert sum("dropped a sum group" in w for w in rep.warnings) == 2
    assert len(rep.checks) == 10


def test_sign_outside_one_is_a_schema_failure(tmp_path):
    p = _payload()
    p["tables"][0]["sum_groups"][0]["components"][1]["sign"] = -2
    rep = _run(tmp_path, p)
    assert rep.mode == "degraded"  # invalid AI output falls back to the rules


def test_rules_only_checks_only_keyword_totals():
    data, _, _ = _load(NAME)
    rep = run(data, use_provider=False)
    assert {c.status for c in rep.checks} == {"pass"} and len(rep.checks) == 2
    _, op = _at(rep, OPINC, C2025)
    assert (op.verdict, op.rule_id) == ("flagged", "uncovered_money_figure")


def test_invoice_ignores_sum_groups(tmp_path):
    # An invoice with quantity and price columns is never checked as a statement.
    from tests.test_extractor import _invoice_payload
    p = _invoice_payload()
    p["tables"][0]["sum_groups"] = [{"total_row": 7, "components": [{"row": 1, "sign": 1}]}]
    data, _, h = _load("invoice_wrong_line")
    rep = run(data, provider=_fixture(tmp_path, h, p))
    assert not any(c.rule_id == "sum_group" for c in rep.checks)
    assert any(c.rule_id == "qty_x_price" for c in rep.checks)


@pytest.mark.parametrize("label,value,sign,problem", [
    ("Cost of revenue", "7310", -1, None),
    ("Cost of revenue", "7310", 1, "subtract"),
    ("Less: accumulated depreciation", "500", -1, None),
    ("Less: accumulated depreciation", "-500", -1, None),  # "less" with parentheses: either
    ("Property and equipment, at cost", "900", 1, None),
    ("Property and equipment, at cost", "900", -1, "no reason"),
    ("Treasury stock, at cost", "-300", 1, None),
    ("Treasury stock, at cost", "-300", -1, "negative"),
    ("Total operating expenses", "2980", -1, None),
    ("Accrued expenses", "410", 1, None),
    ("Provision for income taxes", "430", -1, None),
    ("Revenue", "12480", -1, "no reason"),
    ("Other income (expense), net", "-140", 1, None),
])
def test_sign_rules(label, value, sign, problem):
    got = sign_problem(label, D(value), sign)
    assert (got is None) if problem is None else (problem in got)


def test_default_sign_for_rules_only():
    assert default_sign("Less: returns", D("50")) == -1
    assert default_sign("Cost of sales", D("50")) == -1
    assert default_sign("Returns", D("-50")) == 1
    assert default_sign("Inventory, at cost", D("50")) == 1
