"""Signs of components in a summed group, checked against the row label.

A statement row is added or subtracted in its group: revenue - cost of revenue
= gross profit. The extractor proposes a sign per component; code checks it
against what the label and the printed number say:

  - "less ..." or "cost(s)" (but not "at cost") means subtract a figure printed
    as positive. A sign of +1 there disagrees.
  - A figure printed negative, "(140)", already carries its sign, so it is
    added. A sign of -1 there subtracts a negative (double negative) and
    disagrees, unless the label also says "less".
  - "expense(s)", "tax(es)", "depreciation", "amortization" allow either sign
    ("Total operating expenses" is subtracted from gross profit, "Accrued
    expenses" is added into current liabilities).
  - Any other label gives no reason to subtract, so -1 disagrees.
"""
import re
from decimal import Decimal

SUBTRACT = re.compile(r"^\s*less\b|\bcosts?\b", re.I)
NOT_SUBTRACT = re.compile(r"\bat cost\b", re.I)
EITHER = re.compile(r"\bexpenses?\b|\btax(es)?\b|\bdepreciation\b|\bamortization\b|"
                    r"\bdeductions?\b|\bdividends?\b|\bwithdrawals?\b", re.I)


def _says_subtract(label: str) -> bool:
    return bool(SUBTRACT.search(label)) and not NOT_SUBTRACT.search(label)


def default_sign(label: str, value: Decimal) -> int:
    """The sign the label implies, for the rules-only path."""
    return -1 if _says_subtract(label) and value >= 0 else 1


def sign_problem(label: str, value: Decimal, sign: int) -> str | None:
    """Why `sign` disagrees with the label and the printed figure, or None."""
    subtract = _says_subtract(label)
    if value < 0:
        if sign == -1 and not re.match(r"^\s*less\b", label, re.I):
            return ("it is printed as negative and also subtracted, which would count it "
                    "as a positive")
        return None
    if subtract and sign == 1:
        return "its label says to subtract it, but it is added"
    if sign == -1 and not subtract and not EITHER.search(label):
        return "it is subtracted, but its label gives no reason to subtract it"
    return None
