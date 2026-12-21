"""Math checker (code only). Runs arithmetic checks on extracted table structure.

Only checks whose inputs are present and found in the source run. A check whose
inputs exist but were not found in the document is emitted as "skipped".

All comparisons are in absolute units (value x unit_multiplier). Tolerance is
half a unit of the least precise money figure involved (quantities and rates
are treated as exact). Sums allow n x half unit, where n is the number of
addends; a sum that passes with a nonzero difference is marked within_tolerance.
"""
import re
from dataclasses import dataclass, field
from decimal import Decimal

from core.numbers import parse_number
from core.schemas import Check, ExtractedValue, Table
from core.signs import default_sign

SPECIALIST = "math_checker"
USABLE = {"found_exact", "found_normalized", "found_other_page"}
NOT_MONEY = {"quantity", "tax_rate"}
ZERO = Decimal(0)


# ---------- helpers ----------

def absval(v: ExtractedValue) -> Decimal:
    return v.value * v.unit_multiplier


def half_unit(v: ExtractedValue) -> Decimal:
    p = parse_number(v.raw_text)
    if p is not None:
        return p.half_unit(v.unit_multiplier)
    d = v.decimals or 0
    return Decimal(1).scaleb(-d) * v.unit_multiplier / 2


def usable(v: ExtractedValue | None) -> bool:
    return v is not None and v.source_status in USABLE


def rate_of(v: ExtractedValue) -> Decimal:
    """Tax rate as a fraction. '8.25%' and a bare 8.25 both mean 8.25 percent."""
    if "%" in v.raw_text or v.value >= 1:
        return v.value / 100
    return v.value


def fmt(amount: Decimal, like: ExtractedValue | None) -> str:
    """Format an absolute amount the way the document prints `like`."""
    if like is None:
        return f"{amount:,}"
    mult = like.unit_multiplier or Decimal(1)
    p = parse_number(like.raw_text)
    dec = p.decimals if p else (like.decimals or 0)
    shown = amount / mult
    if p and p.scale != 1:
        shown = shown / p.scale
    sym = next((c for c in like.raw_text if c in "$€£₹"), "")
    sign = "-" if shown < 0 else ""
    text = f"{sign}{sym}{abs(shown):,.{dec}f}"
    if p and p.scale != 1:  # keep the document's scale word: "4.2 billion", "$4.2B"
        suffix = re.search(r"[A-Za-z]+\W*$", like.raw_text)
        text += (" " if " " in like.raw_text.strip() else "") + suffix.group(0) if suffix else ""
    return text


@dataclass
class Grid:
    table: Table
    cells: dict[tuple[int, int], ExtractedValue] = field(default_factory=dict)

    def row_role(self, r: int) -> str:
        roles = self.table.row_roles
        return roles[r] if 0 <= r < len(roles) else "other"

    def col_role(self, c: int) -> str:
        roles = self.table.column_roles
        return roles[c] if 0 <= c < len(roles) else "other"

    def rows(self, *roles: str) -> list[int]:
        rows = sorted({r for r, _ in self.cells} | set(range(len(self.table.row_roles))))
        return [r for r in rows if self.row_role(r) in roles]

    def cell(self, r: int, role: str) -> ExtractedValue | None:
        for c, cr in enumerate(self.table.column_roles):
            if cr == role and (r, c) in self.cells:
                return self.cells[(r, c)]
        # Values can carry their own role (e.g. a rate inside a label cell).
        for (rr, _), v in self.cells.items():
            if rr == r and v.role == role:
                return v
        return None

    def label(self, r: int) -> str:
        v = next((v for (rr, _), v in self.cells.items() if rr == r and v.label), None)
        return v.label if v else f"Row {r}"


def _compare(rule: str, cid: str, inputs: list[ExtractedValue], target: ExtractedValue,
             expected: Decimal, tol: Decimal, detail_ok: str, detail_fail: str,
             sum_rule: bool = False) -> Check:
    actual = absval(target)
    diff = actual - expected
    ok = abs(diff) <= tol
    return Check(id=cid, specialist=SPECIALIST, rule_id=rule,
                 status="pass" if ok else "fail",
                 value_ids=[v.id for v in inputs] + [target.id], target_id=target.id,
                 expected=expected, actual=actual, difference=diff, tolerance=tol,
                 within_tolerance=ok and diff != 0 and sum_rule,
                 detail=detail_ok if ok else detail_fail)


def _skipped(rule: str, cid: str, present: list[ExtractedValue | None], why: str,
             target: ExtractedValue | None = None) -> Check:
    return Check(id=cid, specialist=SPECIALIST, rule_id=rule, status="skipped",
                 value_ids=[v.id for v in present if v is not None],
                 target_id=target.id if target else None, detail=why)


def _unusable_reason(vals: list[ExtractedValue | None]) -> str | None:
    if any(v is None for v in vals):
        return "missing"
    if not all(usable(v) for v in vals):
        return "not found in the document"
    return None


# ---------- entry point ----------

def run(values: list[ExtractedValue], tables: list[Table]) -> list[Check]:
    checks: list[Check] = []
    for t in tables:
        g = Grid(t)
        for v in values:
            if v.table_id == t.id and v.row is not None and v.col is not None:
                g.cells[(v.row, v.col)] = v
        roles = set(t.column_roles)
        if "balance" in roles:
            checks += _bank(g)
        elif "amount" in roles and roles & {"quantity", "unit_price"}:
            checks += _invoice(g)  # line items with qty x price: never a statement
        elif t.sum_groups:
            checks += _sum_groups(g)
        elif "amount" in roles:
            checks += _invoice(g)
        else:
            checks += _columns(g)
        checks += _balance_identity(g)
    return checks


# ---------- balance sheet identity ----------

_TOTAL_ASSETS = re.compile(r"^total assets$", re.I)
_TOTAL_LE = re.compile(r"^total liabilities\b.*\b(equity|deficit)\b", re.I)
_TOTAL_L = re.compile(r"^total liabilities$", re.I)
_TOTAL_E = re.compile(r"^total (\S+ )?(equity|deficit)$", re.I)


def _norm_label(text: str) -> str:
    return " ".join(text.replace("\u2019", "'").split()).rstrip(":").strip()


def _find_row(g: Grid, pattern: re.Pattern) -> int | None:
    rows = sorted({r for r, _ in g.cells})
    hits = [r for r in rows if pattern.search(_norm_label(g.label(r)))]
    return hits[-1] if hits else None


def _balance_identity(g: Grid) -> list[Check]:
    """Total assets = total liabilities and equity, per numeric column. Found by
    the printed labels (code, not the AI), so it runs whatever the extractor
    said about sum groups. Uses the combined row if printed, else total
    liabilities + total equity. A failure cannot be pinned on one side."""
    ta_row = _find_row(g, _TOTAL_ASSETS)
    if ta_row is None:
        return []
    le_row = _find_row(g, _TOTAL_LE)
    l_row, e_row = _find_row(g, _TOTAL_L), _find_row(g, _TOTAL_E)
    checks: list[Check] = []
    for col in _numeric_cols(g):
        ta = g.cells.get((ta_row, col))
        if ta is None:
            continue
        if le_row is not None and (le_row, col) in g.cells:
            parts = [g.cells[(le_row, col)]]
        elif l_row is not None and e_row is not None and (l_row, col) in g.cells \
                and (e_row, col) in g.cells:
            parts = [g.cells[(l_row, col)], g.cells[(e_row, col)]]
        else:
            continue
        cid = f"balance_identity:{g.table.id}:c{col}"
        why = _unusable_reason(parts + [ta])
        if why:
            checks.append(_skipped("balance_identity", cid, parts,
                                   f"Total assets, liabilities or equity is {why}.", ta))
            continue
        expected = sum(absval(v) for v in parts)
        tol = len(parts) * max(half_unit(v) for v in parts + [ta])
        side = ("total liabilities and equity" if len(parts) == 1
                else "total liabilities plus total equity")
        c = _compare("balance_identity", cid, parts, ta, expected, tol,
                     f"Balance sheet balances: total assets {fmt(absval(ta), ta)} equal "
                     f"{side} {fmt(expected, ta)}.",
                     f"The balance sheet does not balance: total assets are "
                     f"{fmt(absval(ta), ta)} but {side} is {fmt(expected, ta)}, a difference "
                     f"of {fmt(abs(absval(ta) - expected), ta)}. Could not isolate which side "
                     f"is wrong.")
        checks.append(c)
    return checks


# ---------- invoices ----------

def _invoice(g: Grid) -> list[Check]:
    tid = g.table.id
    checks: list[Check] = []
    line_rows = g.rows("line_item")
    line_fail: dict[int, tuple[Check, Decimal]] = {}  # row -> (check, amount - qty*price)

    for n, r in enumerate(line_rows, start=1):
        q, p, a = g.cell(r, "quantity"), g.cell(r, "unit_price"), g.cell(r, "amount")
        if a is None or (q is None and p is None):
            continue  # no qty x price on this line: the rule does not apply
        cid = f"qty_x_price:{tid}:r{r}"
        why = _unusable_reason([q, p, a])
        if why:
            checks.append(_skipped("qty_x_price", cid, [q, p, a],
                                   f"Line {n}: quantity or unit price is {why}.", a))
            continue
        expected = q.value * absval(p)
        tol = max(half_unit(p), half_unit(a))
        c = _compare("qty_x_price", cid, [q, p], a, expected, tol,
                     f"Line {n}: {q.raw_text} x {fmt(absval(p), p)} = {fmt(absval(a), a)}.",
                     f"Line {n}: {q.raw_text} x {fmt(absval(p), p)} = {fmt(expected, a)}, "
                     f"invoice says {fmt(absval(a), a)}.")
        checks.append(c)
        if c.status == "fail":
            line_fail[r] = (c, c.difference)

    amounts = [g.cell(r, "amount") for r in line_rows]
    subtotal = next((g.cell(r, "amount") for r in g.rows("subtotal")), None)
    total = next((g.cell(r, "amount") for r in g.rows("total")), None)
    taxes = [g.cell(r, "amount") for r in g.rows("tax")]
    discounts = [g.cell(r, "amount") for r in g.rows("discount")]

    # sum(line_items) = subtotal, or = total (after tax and discount) if no subtotal
    sum_target = subtotal or total
    if line_rows and sum_target is not None:
        extra = [] if subtotal else taxes + discounts
        cid = f"sum_lines:{g.table.id}"
        why = _unusable_reason(amounts + extra + [sum_target])
        if why:
            checks.append(_skipped("sum_lines", cid, amounts + extra, f"A line amount is {why}.",
                                   sum_target))
        else:
            expected = sum(absval(a) for a in amounts)
            if not subtotal:
                expected += sum(absval(t) for t in taxes) - sum(abs(absval(d)) for d in discounts)
            parts = amounts + extra
            tol = len(parts) * max(half_unit(v) for v in parts + [sum_target])
            name = "Subtotal" if subtotal else "Total"
            c = _compare("sum_lines", cid, parts, sum_target, expected, tol,
                         f"Lines add up to {fmt(expected, sum_target)}, matching the {name.lower()}.",
                         f"Lines add up to {fmt(expected, sum_target)}, "
                         f"{name.lower()} says {fmt(absval(sum_target), sum_target)}.",
                         sum_rule=True)
            if c.status == "fail":
                _attribute_line(c, line_fail, g, line_rows, sum_target, name)
            else:
                _amount_confirmed(line_fail, g, line_rows, name)
            checks.append(c)

    # subtotal + tax - discount = total
    if subtotal is not None and total is not None:
        cid = f"subtotal_tax_total:{g.table.id}"
        parts = [subtotal] + taxes + discounts
        why = _unusable_reason(parts + [total])
        if why:
            checks.append(_skipped("subtotal_tax_total", cid, parts,
                                   f"Subtotal, tax or discount is {why}.", total))
        else:
            expected = (absval(subtotal) + sum(absval(t) for t in taxes)
                        - sum(abs(absval(d)) for d in discounts))
            tol = len(parts) * max(half_unit(v) for v in parts + [total])
            checks.append(_compare(
                "subtotal_tax_total", cid, parts, total, expected, tol,
                f"Subtotal plus tax less discount is {fmt(expected, total)}, matching the total.",
                f"Subtotal plus tax less discount is {fmt(expected, total)}, "
                f"total says {fmt(absval(total), total)}.", sum_rule=True))

    # subtotal x tax_rate = tax, when a rate is shown
    for r in g.rows("tax"):
        rate, tax = g.cell(r, "tax_rate"), g.cell(r, "amount")
        if rate is None or tax is None or subtotal is None:
            continue
        cid = f"tax_rate:{g.table.id}:r{r}"
        why = _unusable_reason([subtotal, rate, tax])
        if why:
            checks.append(_skipped("tax_rate", cid, [subtotal, rate, tax],
                                   f"Subtotal, tax rate or tax is {why}.", tax))
            continue
        expected = absval(subtotal) * rate_of(rate)
        tol = max(half_unit(subtotal), half_unit(tax))
        checks.append(_compare(
            "tax_rate", cid, [subtotal, rate], tax, expected, tol,
            f"{fmt(absval(subtotal), subtotal)} x {rate.raw_text} = {fmt(expected, tax)}, "
            f"matching the tax.",
            f"{fmt(absval(subtotal), subtotal)} x {rate.raw_text} = {fmt(expected, tax)}, "
            f"tax says {fmt(absval(tax), tax)}."))
    return checks


def _attribute_line(c: Check, line_fail: dict, g: Grid, line_rows: list[int],
                    target: ExtractedValue, name: str) -> None:
    """Blame: if the sum's residual equals exactly one line's qty x price
    discrepancy, blame that line's amount; the target is consistent with the
    corrected line. Otherwise the failure cannot be isolated."""
    residual = c.expected - c.actual  # sum of printed lines minus printed target
    matches = [r for r, (_, d) in line_fail.items() if abs(residual - d) <= c.tolerance]
    if len(matches) == 1:
        r = matches[0]
        line_check, _ = line_fail[r]
        amount = g.cell(r, "amount")
        n = line_rows.index(r) + 1
        c.blame = [amount.id]
        line_check.blame = [amount.id]
        q, p = g.cell(r, "quantity"), g.cell(r, "unit_price")
        why = (f"Confirmed indirectly: the {name.lower()} matches "
               f"{q.raw_text} x {fmt(absval(p), p)}.")
        line_check.corroborated = {q.id: why, p.id: why}
        c.detail += (f" The difference of {fmt(abs(residual), target)} is exactly line {n}'s "
                     f"error. {name} is consistent with the corrected line.")
        line_check.detail += f" The {name.lower()} agrees with the corrected amount."
    else:
        c.detail += " Could not isolate which line is wrong."


def _amount_confirmed(line_fail: dict, g: Grid, line_rows: list[int], name: str) -> None:
    """The sum passed but exactly one line's qty x price failed: the printed
    amount is what the subtotal used, so the quantity or the unit price is
    wrong. Which of the two cannot be told, so both are suspects (flagged)."""
    if len(line_fail) != 1:
        return
    r, (line_check, _) = next(iter(line_fail.items()))
    q, p, a = g.cell(r, "quantity"), g.cell(r, "unit_price"), g.cell(r, "amount")
    why = ("The line check failed, the subtotal confirms the amount, so the quantity "
           "or unit price is wrong.") if name == "Subtotal" else (
           f"The line check failed, the {name.lower()} confirms the amount, so the "
           f"quantity or unit price is wrong.")
    line_check.suspects = {q.id: why, p.id: why}
    line_check.corroborated = {
        a.id: f"Confirmed indirectly: the {name.lower()} matches the line amount "
              f"{fmt(absval(a), a)}."}
    line_check.detail += (f" The {name.lower()} confirms the amount, so the quantity or "
                          f"unit price is wrong.")


# ---------- bank statements ----------

def _bank(g: Grid) -> list[Check]:
    tid = g.table.id
    checks: list[Check] = []
    bal_rows = [r for r in sorted({r for r, _ in g.cells}) if g.cell(r, "balance") is not None
                and g.row_role(r) != "header"]
    roll: list[Check] = []
    for prev, cur in zip(bal_rows, bal_rows[1:]):
        b0, b1 = g.cell(prev, "balance"), g.cell(cur, "balance")
        d, cr = g.cell(cur, "debit"), g.cell(cur, "credit")
        cid = f"rollforward:{tid}:r{cur}"
        present = [b0] + [v for v in (d, cr) if v is not None]
        why = _unusable_reason(present + [b1])
        if why:
            c = _skipped("rollforward", cid, present, f"{g.label(cur)}: an input is {why}.", b1)
            checks.append(c)
            roll.append(c)
            continue
        expected = absval(b0) + (absval(cr) if cr else ZERO) - (abs(absval(d)) if d else ZERO)
        tol = max(half_unit(v) for v in present + [b1])
        c = _compare("rollforward", cid, present, b1, expected, tol,
                     f"{g.label(cur)}: balance {fmt(absval(b1), b1)} rolls forward.",
                     f"{g.label(cur)}: previous balance {fmt(absval(b0), b0)}"
                     f"{' plus ' + fmt(absval(cr), cr) if cr else ''}"
                     f"{' less ' + fmt(abs(absval(d)), d) if d else ''} is {fmt(expected, b1)}, "
                     f"statement says {fmt(absval(b1), b1)}.")
        checks.append(c)
        roll.append(c)
    _attribute_balance(roll, g)

    # opening + sum(credits) - sum(debits) = closing
    opening_rows = g.rows("opening_balance") or bal_rows[:1]
    closing_rows = g.rows("closing_balance") or bal_rows[-1:]
    if opening_rows and closing_rows and opening_rows[0] != closing_rows[-1]:
        o, cl = g.cell(opening_rows[0], "balance"), g.cell(closing_rows[-1], "balance")
        between = [r for r in sorted({r for r, _ in g.cells})
                   if opening_rows[0] < r <= closing_rows[-1]]
        credits = [v for r in between if (v := g.cell(r, "credit")) is not None]
        debits = [v for r in between if (v := g.cell(r, "debit")) is not None]
        cid = f"opening_closing:{tid}"
        parts = [o] + credits + debits
        why = _unusable_reason(parts + [cl])
        if why:
            checks.append(_skipped("opening_closing", cid, parts,
                                   f"Opening balance, a debit or a credit is {why}.", cl))
        else:
            expected = (absval(o) + sum(absval(v) for v in credits)
                        - sum(abs(absval(v)) for v in debits))
            tol = len(parts) * max(half_unit(v) for v in parts + [cl])
            checks.append(_compare(
                "opening_closing", cid, parts, cl, expected, tol,
                f"Opening balance plus credits less debits is {fmt(expected, cl)}, "
                f"matching the closing balance.",
                f"Opening balance plus credits less debits is {fmt(expected, cl)}, "
                f"closing balance says {fmt(absval(cl), cl)}.", sum_rule=True))
    return checks


def _attribute_balance(roll: list[Check], g: Grid) -> None:
    """One misprinted balance breaks two neighbouring roll-forwards with equal
    and opposite differences. If so, and only then, blame that balance."""
    for a, b in zip(roll, roll[1:]):
        if a.status != "fail" or b.status != "fail":
            continue
        tol = a.tolerance + b.tolerance
        if abs(a.difference + b.difference) <= tol:
            a.blame = [a.target_id]
            b.blame = [a.target_id]
            a.detail += " The next row agrees with the corrected balance, so this balance is misprinted."
            like = next(v for v in g.cells.values() if v.id == a.target_id)
            b.detail += (f" From the corrected balance {fmt(a.expected, like)} it rolls forward, "
                         f"so this balance is consistent with the corrected line.")
    for c in roll:
        if c.status == "fail" and not c.blame:
            c.detail += " Could not isolate which figure is wrong."


# ---------- generic column sums (annual report style) ----------

def _numeric_cols(g: Grid) -> list[int]:
    return sorted({c for _, c in g.cells if g.col_role(c) not in ("label", "quantity",
                                                                   "unit_price", "tax_rate")})


def _signed_sum(rule: str, cid: str, g: Grid, total_row: int,
                parts: list[tuple[ExtractedValue, int]], target: ExtractedValue) -> Check:
    expected = sum(sign * absval(v) for v, sign in parts)
    tol = len(parts) * max(half_unit(x) for x in [v for v, _ in parts] + [target])
    terms = " ".join(("" if i == 0 and sign == 1 else "+ " if sign == 1 else "- ") + v.raw_text
                     for i, (v, sign) in enumerate(parts))
    name = g.label(total_row)
    return _compare(rule, cid, [v for v, _ in parts], target, expected, tol,
                    f"{name}: {terms} = {fmt(expected, target)}.",
                    f"{name}: {terms} = {fmt(expected, target)}, document says "
                    f"{fmt(absval(target), target)}.", sum_rule=True)


def _sum_groups(g: Grid) -> list[Check]:
    """Statement sums from the extractor's sum groups (signs already checked
    against labels by the extractor): total = sum(sign x component), per column.
    A subtotal can be a component of a later total."""
    checks: list[Check] = []
    for col in _numeric_cols(g):
        own: dict[int, Check] = {}  # total row -> its own sum check
        ran: list[tuple[object, Check]] = []
        for grp in g.table.sum_groups:
            target = g.cells.get((grp.total_row, col))
            comps = [(g.cells.get((c.row, col)), c.sign) for c in grp.components]
            present = [(v, s) for v, s in comps if v is not None]
            if target is None or not present:
                continue  # this column is not part of the group
            cid = f"sum_group:{g.table.id}:c{col}:r{grp.total_row}"
            why = ("missing" if len(present) < len(comps)
                   else _unusable_reason([v for v, _ in present] + [target]))
            if why:
                checks.append(_skipped("sum_group", cid, [v for v, _ in present],
                                       f"{g.label(grp.total_row)}: a component is {why}.",
                                       target))
                continue
            c = _signed_sum("sum_group", cid, g, grp.total_row, present, target)
            own[grp.total_row] = c
            ran.append((grp, c))
            checks.append(c)
        _attribute_subtotal(ran, own, g)
    return checks


def _attribute_subtotal(ran: list, own: dict[int, Check], g: Grid) -> None:
    """A misprinted subtotal breaks its own sum and, with the opposite
    difference, the later sum it feeds. If so, and only then, blame it."""
    for grp, c in ran:
        if c.status != "fail" or c.blame:
            continue
        for comp in grp.components:
            sub = own.get(comp.row)
            if sub is None or sub.status != "fail":
                continue
            if abs(c.difference + comp.sign * sub.difference) <= c.tolerance + sub.tolerance:
                sub.blame = [sub.target_id]
                c.blame = [sub.target_id]
                sub.detail += (f" The next sum agrees with the corrected figure, so "
                               f"{g.label(comp.row)} is misprinted.")
                c.detail += (f" With {g.label(comp.row)} corrected to "
                             f"{fmt(sub.expected, g.cells.get((comp.row, _col_of(sub, g))))} "
                             f"it adds up, so this figure is consistent with the corrected line.")
                break
    for _, c in ran:
        if c.status == "fail" and not c.blame:
            c.detail += " Could not isolate which component is wrong."


def _col_of(c: Check, g: Grid) -> int:
    return next(col for (_, col), v in g.cells.items() if v.id == c.target_id)


def _columns(g: Grid) -> list[Check]:
    """Rules-only fallback: sum(components) = total row, per numeric column.
    Components are the line_item rows since the previous subtotal, total or
    section heading, each signed by its label ("Less ...", "Cost of ...")."""
    checks: list[Check] = []
    rows = sorted({r for r, _ in g.cells} | set(range(len(g.table.row_roles))))
    for col in _numeric_cols(g):
        segment: list[ExtractedValue] = []
        missing = False
        for r in rows:
            role = g.row_role(r)
            v = g.cells.get((r, col))
            if role == "line_item":
                if v is None:
                    missing = True
                else:
                    segment.append(v)
            elif role == "header":
                segment, missing = [], False
            elif role in ("subtotal", "total"):
                if v is not None and segment:
                    cid = f"sum_column:{g.table.id}:c{col}:r{r}"
                    why = "missing" if missing else _unusable_reason(segment + [v])
                    if why:
                        checks.append(_skipped("sum_column", cid, segment,
                                               f"{g.label(r)}: a component is {why}.", v))
                    else:
                        c = _signed_sum("sum_column", cid, g, r,
                                        [(x, default_sign(x.label, x.value)) for x in segment], v)
                        if c.status == "fail":
                            # The rules guessed which rows make up this total. A
                            # miss may be the guess, not the document: say so.
                            c.detail = (f"{g.label(r)}: the rows since the previous total add "
                                        f"up to {fmt(c.expected, v)}, but the document says "
                                        f"{fmt(absval(v), v)}. Without the document's structure "
                                        f"the rules cannot tell whether a figure is wrong or "
                                        f"this total also includes other rows.")
                        checks.append(c)
                segment, missing = [], False
    return checks
