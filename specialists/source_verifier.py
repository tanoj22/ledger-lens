"""Source verifier (code only). Finds every extracted value in the token index.

Result per value (source_status):
  found_exact       a token on the claimed page reads exactly as raw_text
  found_normalized  a token on the claimed page has the same number written
                    differently ("1234.56" vs "1,234.56", "-320" vs "(320)")
  found_other_page  the number is only on another processed page
  not_found         the number is nowhere in the text layer, or the extractor's
                    value disagrees with its own raw_text. Never fixed silently.

Number-preserving: a token counts only if it parses to the same value with the
same number of decimals. "540" never matches "540.00" (different precision) and
"$504.00" never matches 540.00.

Each token backs at most one value, so two identical figures on one line
(unit price $250.00 and amount $250.00) map to two different boxes. Values are
taken in reading order (page, table, row, column), and candidates are ranked by
distance to the extractor's bbox when it gave one, else by being on the same
line as the value's label, else by reading order.
"""
from decimal import Decimal

from core.matching import match_quote, normalize
from core.numbers import ParsedNumber, parse_number
from core.schemas import ExtractedValue, Token

SPECIALIST = "source_verifier"


def _variants(text: str) -> list[str]:
    """Readings of a token: as is, without stray punctuation, and a percent in
    parentheses like '(8.25%)' as a positive rate."""
    out = [text]
    stripped = text.strip("[]{},;:")
    if stripped != text:
        out.append(stripped)
    if stripped.startswith("(") and stripped.endswith(")") and "%" in stripped:
        out.append(stripped[1:-1])
    return out


def _token_match(tok: Token, want: ParsedNumber | None, value: Decimal) -> str | None:
    """'exact', 'normalized' or None for one token against one extracted value."""
    raw = want.raw.strip() if want else None
    for text in _variants(tok.text):
        p = parse_number(text)
        if p is None or p.value != value:
            continue
        if want is not None and p.decimals != want.decimals:
            continue
        if raw is not None and (text == raw or raw == tok.text):
            return "exact"
        return "normalized"
    return None


def _center(b) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _rank(v: ExtractedValue, tok: Token, label_tops: list[float]) -> tuple:
    if v.bbox is not None:
        (x1, y1), (x2, y2) = _center(v.bbox), _center(tok.bbox)
        return (0, (x1 - x2) ** 2 + (y1 - y2) ** 2, 0)
    on_label_line = any(abs(tok.bbox[1] - t) < 3 for t in label_tops)
    return (0 if on_label_line else 1, tok.bbox[1], tok.bbox[0])


def _label_tops(v: ExtractedValue, tokens: list[Token], page: int) -> list[float]:
    words = normalize(v.label).split()
    if not words:
        return []
    return [t.bbox[1] for t in tokens if t.page == page and normalize(t.text) == words[0]]


def verify(values: list[ExtractedValue], tokens: list[Token],
           page_texts: list[str]) -> list[ExtractedValue]:
    """Return copies of values with source_status, source_page, bbox and
    source_note set. The input list is not changed."""
    used: set[int] = set()
    order = sorted(range(len(values)), key=lambda i: (
        values[i].page, values[i].table_id or "", values[i].row if values[i].row is not None else -1,
        values[i].col if values[i].col is not None else -1, i))
    out: list[ExtractedValue | None] = [None] * len(values)
    for i in order:
        out[i] = _verify_one(values[i], tokens, page_texts, used)
    return out  # type: ignore[return-value]


def _verify_one(v: ExtractedValue, tokens: list[Token], page_texts: list[str],
                used: set[int]) -> ExtractedValue:
    want = parse_number(v.raw_text)

    def result(status: str, idx: int | None = None, note: str = "", **kw) -> ExtractedValue:
        upd = {"source_status": status, "source_note": note, **kw}
        if idx is not None:
            used.add(idx)
            tok = tokens[idx]
            upd.update(bbox=tok.bbox, source_page=tok.page,
                       ambiguous_format=v.ambiguous_format or tok.ambiguous_format)
        else:
            upd.update(bbox=None, source_page=None)
        if want is not None:
            upd.update(decimals=want.decimals,
                       ambiguous_format=upd.get("ambiguous_format", v.ambiguous_format)
                       or want.ambiguous_format)
        return v.model_copy(update=upd)

    if want is not None and want.value != v.value:
        return result("not_found", note=(
            f"The extracted value {v.value} does not match its own text '{v.raw_text}'. "
            f"Not corrected."))

    # Phrase-style raw text ("revenue of $4.2 billion"): the phrase must be on
    # the page (number-preserving match), then the number is located by value.
    phrase_method = None
    if want is None:
        if not (1 <= v.page <= len(page_texts)):
            return result("not_found", note=f"Page {v.page} was not processed.")
        m = match_quote(v.raw_text, page_texts[v.page - 1])
        if m is None:
            return _elsewhere(v, tokens, None, used, result,
                              f"'{v.raw_text}' is not on page {v.page}.")
        phrase_method = m[0]

    cands = []
    taken = False
    for idx, tok in enumerate(tokens):
        if tok.page != v.page:
            continue
        how = _token_match(tok, want, v.value)
        if how and idx in used:
            taken = True
        elif how:
            cands.append((idx, how))
    if cands:
        tops = _label_tops(v, tokens, v.page)
        idx, how = min(cands, key=lambda c: (_rank(v, tokens[c[0]], tops),
                                             0 if c[1] == "exact" else 1))
        if phrase_method is not None:
            how = "exact" if phrase_method == "exact" else "normalized"
        return result("found_exact" if how == "exact" else "found_normalized", idx)
    if taken:
        return result("not_found", note=(
            f"{v.raw_text} is on page {v.page}, but every copy of it is already matched "
            f"to another extracted value."))
    return _elsewhere(v, tokens, want, used, result,
                      f"{v.raw_text} is not on page {v.page}.")


def _elsewhere(v, tokens, want, used, result, missing_note: str) -> ExtractedValue:
    for idx, tok in enumerate(tokens):
        if idx not in used and tok.page != v.page and _token_match(tok, want, v.value):
            return result("found_other_page", idx,
                          f"Found on page {tok.page}, not on page {v.page} as extracted.")
    return result("not_found", note=f"{missing_note} It is not on any processed page.")
