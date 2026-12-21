from decimal import Decimal as D

from specialists.math_checker import run as _run


def run(values, table):
    return _run(values, table if isinstance(table, list) else [table])
from tests.structures import (BANK_COLS, INVOICE_COLS, bank, invoice, make_table,
                              sample_rows)


def by_rule(checks, rule):
    return [c for c in checks if c.rule_id == rule]


def one(checks, cid):
    return next(c for c in checks if c.id == cid)


# ---------- sample invoices ----------

def test_invoice_clean_all_pass():
    checks = run(*invoice("invoice_clean"))
    assert [c.rule_id for c in checks].count("qty_x_price") == 4
    assert {c.rule_id for c in checks} == {"qty_x_price", "sum_lines", "subtotal_tax_total",
                                           "tax_rate"}
    assert all(c.status == "pass" for c in checks), [c.detail for c in checks]
    assert not any(c.within_tolerance for c in checks)


def test_invoice_wrong_line_blames_line_3():
    checks = run(*invoice("invoice_wrong_line"))
    line3 = one(checks, "qty_x_price:t1:r3")
    assert line3.status == "fail"
    assert "Line 3: 12 x $45.00 = $540.00, invoice says $504.00." in line3.detail
    assert line3.expected == D("540.00") and line3.difference == D("-36.00")
    assert line3.blame == ["t1.r3.c3"]

    s = one(checks, "sum_lines:t1")
    assert s.status == "fail" and s.blame == ["t1.r3.c3"] and s.target_id == "t1.r5.c3"
    assert "consistent with the corrected line" in s.detail

    for cid in ("qty_x_price:t1:r1", "qty_x_price:t1:r2", "qty_x_price:t1:r4",
                "subtotal_tax_total:t1", "tax_rate:t1:r6"):
        assert one(checks, cid).status == "pass", cid


# ---------- sample bank statement ----------

def test_bank_break_blames_one_balance():
    checks = run(*bank())
    roll = by_rule(checks, "rollforward")
    assert len(roll) == 7
    failed = [c for c in roll if c.status == "fail"]
    assert [c.id for c in failed] == ["rollforward:t1:r5", "rollforward:t1:r6"]
    assert all(c.blame == ["t1.r5.c4"] for c in failed)
    assert "6,111.48" in failed[0].detail and "6,120.48" in failed[0].detail
    assert one(checks, "opening_closing:t1").status == "pass"


def test_bank_single_break_at_end_not_isolated():
    rows = sample_rows("bank_statement_break")
    rows = [list(r) for r in rows]
    rows[5][4] = "6,111.48"   # fix the misprint
    rows[8][4] = "5,999.18"   # break only the closing balance
    checks = run(*make_table(rows, BANK_COLS, ["header", "opening_balance"]
                             + ["transaction"] * 6 + ["closing_balance"]))
    failed = [c for c in checks if c.status == "fail"]
    assert {c.rule_id for c in failed} == {"rollforward", "opening_closing"}
    assert all(c.blame == [] for c in failed)
    assert "Could not isolate" in one(checks, "rollforward:t1:r8").detail


# ---------- tolerance edges ----------

LINE = ["header", "line_item", "subtotal"]


def test_qty_price_rounding_edge():
    # 3 x 3.335 = 10.005; amount printed to cents. Half a cent is allowed.
    ok = run(*make_table([["", "", "", ""], ["Item", "3", "3.335", "10.01"], ["Subtotal", "", "", "10.01"]],
                         INVOICE_COLS, LINE))
    assert one(ok, "qty_x_price:t1:r1").status == "pass"
    bad = run(*make_table([["", "", "", ""], ["Item", "3", "3.335", "10.02"], ["Subtotal", "", "", "10.02"]],
                          INVOICE_COLS, LINE))
    assert one(bad, "qty_x_price:t1:r1").status == "fail"


def _sum_table(subtotal: str):
    return make_table([["", "", "", ""], ["A", "", "", "1.00"], ["B", "", "", "2.00"],
                       ["Subtotal", "", "", subtotal]],
                      INVOICE_COLS, ["header", "line_item", "line_item", "subtotal"])


def test_sum_within_n_half_units_passes_but_is_marked():
    c = one(run(*_sum_table("3.01")), "sum_lines:t1")  # 2 addends x 0.005 = 0.01
    assert c.status == "pass" and c.within_tolerance and c.tolerance == D("0.010")
    exact = one(run(*_sum_table("3.00")), "sum_lines:t1")
    assert exact.status == "pass" and not exact.within_tolerance


def test_sum_beyond_tolerance_fails():
    assert one(run(*_sum_table("3.02")), "sum_lines:t1").status == "fail"


def test_whole_unit_tolerance():
    c = one(run(*make_table([["", "", "", ""], ["A", "", "", "100"], ["Total", "", "", "100"]],
                            INVOICE_COLS, ["header", "line_item", "total"])), "sum_lines:t1")
    assert c.tolerance == D("0.5")


def test_tolerance_scaled_by_unit_multiplier():
    values, table = make_table([["", "2026", "2025"], ["Product", "3,000", "2,800"],
                                ["Services", "1,213", "1,100"], ["Total revenue", "4,213", "3,901"]],
                               ["label", "other", "other"],
                               ["header", "line_item", "line_item", "total"], mult=D(10) ** 6)
    checks = run(values, table)
    c26 = one(checks, "sum_column:t1:c1:r3")
    assert c26.status == "pass" and c26.actual == D("4213000000")
    assert c26.tolerance == 2 * D("500000")
    # 2,800 + 1,100 = 3,900 vs 3,901: one unit off, inside 2 x half a unit (rounding).
    c25 = one(checks, "sum_column:t1:c2:r3")
    assert c25.status == "pass" and c25.within_tolerance


def test_column_sum_beyond_rounding_fails():
    values, table = make_table([["", "2025"], ["Product", "2,800"], ["Services", "1,100"],
                                ["Total revenue", "3,905"]], ["label", "other"],
                               ["header", "line_item", "line_item", "total"], mult=D(10) ** 6)
    c = one(run(values, table), "sum_column:t1:c1:r3")
    assert c.status == "fail" and c.difference == D("5000000")
    assert "3,900" in c.detail and "3,905" in c.detail


def test_parentheses_negatives_in_column_sum():
    values, table = make_table([["", "FY"], ["Revenue", "500"], ["Costs", "(320)"],
                                ["Operating income", "180"]],
                               ["label", "other"], ["header", "line_item", "line_item", "subtotal"])
    c = one(run(values, table), "sum_column:t1:c1:r3")
    assert c.status == "pass" and c.expected == D("180")


# ---------- skipped, blame, other invoice shapes ----------

def test_unverified_input_skips_check():
    values, table = invoice("invoice_clean")
    for v in values:
        if v.id == "t1.r2.c1":
            v.source_status = "not_found"
    checks = run(values, [table])
    c = one(checks, "qty_x_price:t1:r2")
    assert c.status == "skipped" and "not found" in c.detail
    assert "t1.r2.c1" in c.value_ids
    assert one(checks, "qty_x_price:t1:r1").status == "pass"


def test_missing_price_skips_line_check():
    rows = [list(r) for r in sample_rows("invoice_clean")]
    rows[2][2] = ""
    values, table = make_table(rows, INVOICE_COLS, ["header"] + ["line_item"] * 4
                               + ["subtotal", "tax", "total"])
    c = one(run(values, [table]), "qty_x_price:t1:r2")
    assert c.status == "skipped" and "missing" in c.detail


def test_two_wrong_lines_cannot_isolate():
    rows = [list(r) for r in sample_rows("invoice_clean")]
    rows[1][3], rows[3][3] = "$1,400.00", "$504.00"
    values, table = make_table(rows, INVOICE_COLS, ["header"] + ["line_item"] * 4
                               + ["subtotal", "tax", "total"])
    checks = run(values, [table])
    s = one(checks, "sum_lines:t1")
    assert s.status == "fail" and s.blame == []
    assert "Could not isolate" in s.detail
    assert one(checks, "qty_x_price:t1:r1").blame == []


def test_line_wrong_but_subtotal_matches_printed_lines_not_blamed():
    # Subtotal includes the wrong amount: qty, price or amount could be the typo.
    rows = [list(r) for r in sample_rows("invoice_wrong_line")]
    rows[5][3] = "$2,853.98"
    values, table = make_table(rows, INVOICE_COLS, ["header"] + ["line_item"] * 4
                               + ["subtotal", "tax", "total"])
    checks = run(values, [table])
    assert one(checks, "sum_lines:t1").status == "pass"
    line3 = one(checks, "qty_x_price:t1:r3")
    assert line3.status == "fail" and line3.blame == []
    # The subtotal used the printed amount: qty or price is the suspect, not the amount.
    assert set(line3.suspects) == {"t1.r3.c1", "t1.r3.c2"}
    assert "t1.r3.c3" in line3.corroborated


def test_no_subtotal_sums_lines_plus_tax_to_total():
    values, table = make_table(
        [["", "", "", ""], ["A", "2", "$10.00", "$20.00"], ["Tax (10%)", "", "", "$2.00"],
         ["Total", "", "", "$22.00"]],
        INVOICE_COLS, ["header", "line_item", "tax", "total"])
    checks = run(values, [table])
    s = one(checks, "sum_lines:t1")
    assert s.status == "pass" and s.target_id == "t1.r3.c3"
    assert not by_rule(checks, "tax_rate")  # no subtotal to apply the rate to


def test_discount_subtracted():
    values, table = make_table(
        [["", "", "", ""], ["A", "1", "$100.00", "$100.00"], ["Subtotal", "", "", "$100.00"],
         ["Discount", "", "", "($10.00)"], ["Tax (5%)", "", "", "$5.00"], ["Total", "", "", "$95.00"]],
        INVOICE_COLS, ["header", "line_item", "subtotal", "discount", "tax", "total"])
    checks = run(values, [table])
    assert one(checks, "subtotal_tax_total:t1").status == "pass"
    assert one(checks, "tax_rate:t1:r4").status == "pass"


def test_tax_rate_mismatch_fails():
    rows = [list(r) for r in sample_rows("invoice_clean")]
    rows[6][0] = "Tax (8.5%)"
    values, table = make_table(rows, INVOICE_COLS, ["header"] + ["line_item"] * 4
                               + ["subtotal", "tax", "total"])
    c = one(run(values, [table]), "tax_rate:t1:r6")
    assert c.status == "fail" and "$245.65" in c.detail
