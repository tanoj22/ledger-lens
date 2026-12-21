"""Total assets = total liabilities and equity, per year column."""
from collections import Counter

from core.pipeline import run
from tests.structures import SAMPLES


def _identity(rep):
    return {c.id.rsplit(":", 1)[1]: c for c in rep.checks if c.rule_id == "balance_identity"}


def test_apple_page_balances_in_both_years():
    rep = run((SAMPLES / "annual_report_page.pdf").read_bytes(), use_provider=False)
    ids = _identity(rep)
    assert set(ids) == {"c1", "c2"}  # September 2026 and September 2025 columns
    assert ids["c1"].status == "pass" and "404,548 equal" in ids["c1"].detail
    assert ids["c2"].status == "pass" and "359,241 equal" in ids["c2"].detail


def test_balance_sheet_break_fails_only_in_2025():
    rep = run((SAMPLES / "balance_sheet_break.pdf").read_bytes(), use_provider=False)
    ids = _identity(rep)
    assert ids["c1"].status == "fail" and ids["c2"].status == "pass"
    assert ("total assets are 13,140 but total liabilities and equity is 13,020, "
            "a difference of 120") in ids["c1"].detail
    by = {v.id: v for v in rep.values}
    flagged = {by[d.value_id].raw_text for d in rep.verdicts
               if set(d.check_ids) & {ids["c1"].id}}
    assert {"13,140", "13,020"} <= flagged


def test_identity_uses_liabilities_plus_equity_without_combined_row():
    from decimal import Decimal as D
    from core.schemas import ExtractedValue, Table
    from specialists.math_checker import run as math_run

    def v(row, raw, label):
        return ExtractedValue(id=f"t.r{row}.c1", raw_text=raw, value=D(raw.replace(",", "")),
                              page=1, table_id="t", row=row, col=1, label=label,
                              location_kind="table", source_status="found_exact")
    vals = [v(1, "500", "Total assets"), v(2, "300", "Total liabilities"),
            v(3, "200", "Total stockholders' equity")]
    t = Table(id="t", page=1, column_roles=["label", "amount"],
              row_roles=["header", "total", "total", "total"])
    c = next(c for c in math_run(vals, [t]) if c.rule_id == "balance_identity")
    assert c.status == "pass" and "total liabilities plus total equity 500" in c.detail


def test_rules_only_statement_miss_is_worded_as_a_guess():
    rep = run((SAMPLES / "balance_sheet_break.pdf").read_bytes(), use_provider=False)
    misses = [c for c in rep.checks if c.rule_id == "sum_column" and c.status == "fail"]
    assert misses and all("cannot tell whether a figure is wrong" in c.detail for c in misses)
    assert not any("document says" in c.detail and "Could not isolate" in c.detail
                   for c in misses)
