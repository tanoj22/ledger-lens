"""Parse numbers as they appear in financial documents. Decimal only, never float.

parse_number("$(1,234.50)") -> ParsedNumber(value=Decimal("-1234.50"), decimals=2, ...)
Returns None for anything that is not a single number (dates, IDs, words).

Separator rules (US-first, documented as a known limit in the README):
- "1,234.56" and "1.234,56": the last separator is the decimal point.
- "1,234" / "12,345,678": commas in groups of three are thousands.
- "1.234.567": repeated dots in groups of three are thousands.
- "1.234": one dot then exactly three digits. Parsed as written (1.234) and
  flagged ambiguous_format, since it could be European thousands.
- "1,5" / "12,34": one comma then one or two digits. Parsed as a decimal comma
  (1.5) and flagged ambiguous_format.
Percentages keep the written value: "12%" -> 12 with is_percent=True.
"""
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR"}

SCALE_WORDS = {
    "thousand": Decimal(10) ** 3, "thousands": Decimal(10) ** 3, "k": Decimal(10) ** 3,
    "million": Decimal(10) ** 6, "millions": Decimal(10) ** 6, "mn": Decimal(10) ** 6,
    "mm": Decimal(10) ** 6, "m": Decimal(10) ** 6,
    "billion": Decimal(10) ** 9, "billions": Decimal(10) ** 9, "bn": Decimal(10) ** 9,
    "b": Decimal(10) ** 9,
    "trillion": Decimal(10) ** 12, "tn": Decimal(10) ** 12, "t": Decimal(10) ** 12,
}

_MINUS = "-\u2212\u2013"  # hyphen, unicode minus, en dash
_BODY = re.compile(r"^\d[\d,.]*$|^[.,]\d+$")


@dataclass(frozen=True)
class ParsedNumber:
    raw: str
    value: Decimal          # sign and scale word applied; table multiplier is not
    decimals: int           # digits after the decimal separator as written
    scale: Decimal = Decimal(1)  # from a suffix like "billion" or "B"
    currency: str | None = None
    is_percent: bool = False
    ambiguous_format: bool = False

    @property
    def unit(self) -> Decimal:
        """Size of one step in the last written digit, in the value's units."""
        return Decimal(1).scaleb(-self.decimals) * self.scale

    def half_unit(self, multiplier: Decimal = Decimal(1)) -> Decimal:
        """Rounding tolerance for this figure: half its last written digit."""
        return self.unit * multiplier / 2


def _parse_body(body: str) -> tuple[Decimal, int, bool] | None:
    """Digits with separators -> (value, decimals, ambiguous)."""
    if not _BODY.match(body):
        return None
    dots, commas = body.count("."), body.count(",")
    ambiguous = False
    if dots and commas:
        dec_sep = "." if body.rfind(".") > body.rfind(",") else ","
        thou_sep = "," if dec_sep == "." else "."
        int_part, _, frac = body.rpartition(dec_sep)
        if body.count(dec_sep) != 1 or not _grouped(int_part, thou_sep):
            return None
        digits_int = int_part.replace(thou_sep, "")
    elif commas:
        groups = body.split(",")
        if _grouped(body, ","):
            digits_int, frac = body.replace(",", ""), ""
        elif commas == 1 and 1 <= len(groups[1]) <= 2 and groups[0]:
            digits_int, frac, ambiguous = groups[0], groups[1], True
        else:
            return None
    elif dots:
        if dots > 1:
            if not _grouped(body, "."):
                return None
            digits_int, frac = body.replace(".", ""), ""
        else:
            digits_int, _, frac = body.partition(".")
            if len(frac) == 3 and digits_int not in ("", "0"):
                ambiguous = True
    else:
        digits_int, frac = body, ""
    if not frac and body[-1] in ".,":
        return None
    digits_int = digits_int or "0"
    try:
        value = Decimal(f"{digits_int}.{frac}" if frac else digits_int)
    except InvalidOperation:
        return None
    return value, len(frac), ambiguous


def _grouped(s: str, sep: str) -> bool:
    """True if s is digits with sep every three digits: 1,234,567."""
    parts = s.split(sep)
    if len(parts) < 2:
        return False
    return (1 <= len(parts[0]) <= 3 and parts[0].isdigit()
            and all(len(p) == 3 and p.isdigit() for p in parts[1:]))


def parse_number(text: str) -> ParsedNumber | None:
    raw = text
    s = text.strip().replace("\u00a0", " ")
    if not s:
        return None
    negative = False
    currency = None

    # Parentheses around the whole figure mean negative: (1,234) or ($1,234).
    if s.startswith("(") and s.endswith(")"):
        negative, s = True, s[1:-1].strip()
    if s and s[0] in _MINUS:
        negative, s = not negative, s[1:].strip()
    if s and s[-1] in _MINUS:  # trailing minus: 1,234-
        negative, s = not negative, s[:-1].strip()

    for _ in range(2):  # currency may sit outside or inside the sign: -$5 or $-5
        if s and s[0] in CURRENCY_SYMBOLS:
            currency, s = CURRENCY_SYMBOLS[s[0]], s[1:].strip()
        if s and s[0] in _MINUS:
            negative, s = not negative, s[1:].strip()
    if s and s[-1] in CURRENCY_SYMBOLS:  # 1.234,56 € style
        currency, s = CURRENCY_SYMBOLS[s[-1]], s[:-1].strip()

    is_percent = s.endswith("%")
    if is_percent:
        s = s[:-1].strip()

    scale = Decimal(1)
    m = re.match(r"^([\d.,]+)\s*([A-Za-z]+)$", s)
    if m:
        word = m.group(2).lower()
        if word not in SCALE_WORDS or is_percent:
            return None
        # A bare lowercase "m"/"b"/"t" is too easy to confuse with other text;
        # accept single letters only as capitals (4.2B, 3M, 5K) or lowercase k.
        if len(m.group(2)) == 1 and m.group(2) not in "KMBTk":
            return None
        s, scale = m.group(1), SCALE_WORDS[word]

    parsed = _parse_body(s)
    if parsed is None:
        return None
    value, decimals, ambiguous = parsed
    value = value * scale
    if negative:
        value = -value
    return ParsedNumber(raw=raw, value=value, decimals=decimals, scale=scale,
                        currency=currency, is_percent=is_percent,
                        ambiguous_format=ambiguous)


def scale_word(text: str) -> Decimal | None:
    """Multiplier for a standalone scale word token like 'billion' (for '4.2 billion')."""
    w = text.strip().lower().rstrip(".,;)")
    return SCALE_WORDS[w] if w in SCALE_WORDS and len(w) > 1 else None


_UNIT_HEADER = re.compile(
    r"\bin\s+(thousands|millions|billions)\b|\((?:[$€£₹]\s*)?(?:amounts\s+)?in\s+"
    r"(thousands|millions|billions)", re.IGNORECASE)


def detect_unit_multiplier(text: str) -> Decimal | None:
    """'(in millions)', '($ in thousands, except per share)' -> 10**6, 10**3.

    Returns None when no unit header is present (caller treats that as 1).
    """
    m = _UNIT_HEADER.search(text)
    if not m:
        return None
    return SCALE_WORDS[(m.group(1) or m.group(2)).lower()]


def digits_of(text: str) -> str:
    """Digit string used for number-preserving matches: '$1,234.50' -> '123450'."""
    return re.sub(r"\D", "", text)
