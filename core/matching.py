"""Number-preserving text match. Ported from renter-evidence-ledger/verify.py.

Order of attempts (unchanged from the legacy module):
  exact       quote is a substring of the text
  normalized  substring after normalize(): smart quotes -> straight, dashes -> "-",
              NBSP and thin spaces -> space, whitespace collapsed
  fuzzy       similarity >= FUZZY_MIN_SCORE on normalized text, quote at least
              FUZZY_MIN_LEN chars, and every digit run in the quote identical to
              the matched span. Fuzzy may forgive a typo in a word, never a
              different number.

Port change: the legacy code used rapidfuzz.partial_ratio_alignment. rapidfuzz
is not an approved dependency here, so the alignment uses stdlib difflib over
word-boundary windows. Same thresholds, same digit guard.
"""
import re
import unicodedata
from difflib import SequenceMatcher

FUZZY_MIN_SCORE = 95.0
FUZZY_MIN_LEN = 20
_DIGITS = re.compile(r"\d+")

_CHAR_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u2033": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u00a0": " ", "\u2009": " ", "\u202f": " ",
    "\u2026": "...",
})


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_CHAR_MAP)
    return re.sub(r"\s+", " ", text).strip()


def digit_runs(text: str) -> list[str]:
    return _DIGITS.findall(text)


def _best_window(q: str, t: str) -> tuple[float, int, int]:
    """Best-scoring span of t (word-aligned, about len(q) long) for q.
    Returns (score 0-100, start, end)."""
    starts = [0] + [m.end() for m in re.finditer(r"\s+", t)]
    best = (0.0, 0, 0)
    n = len(q)
    for s in starts:
        for end in {min(len(t), s + n + d) for d in (-2, -1, 0, 1, 2)}:
            if end <= s:
                continue
            score = SequenceMatcher(None, q, t[s:end], autojunk=False).ratio() * 100
            if score > best[0]:
                best = (score, s, end)
    return best


def _widen(text: str, start: int, end: int) -> tuple[int, int]:
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    while end < len(text) and not text[end].isspace():
        end += 1
    return start, end


def match_quote(quote: str, text: str) -> tuple[str, str, float] | None:
    """Return (method, matched_text, score) or None if the quote is not in text.
    matched_text is always text that is really in the document."""
    if quote and quote in text:
        return "exact", quote, 100.0
    q, t = normalize(quote), normalize(text)
    if not q:
        return None
    if q in t:
        return "normalized", q, 100.0
    if len(q) >= FUZZY_MIN_LEN:
        score, s, e = _best_window(q, t)
        if score >= FUZZY_MIN_SCORE:
            s, e = _widen(t, s, e)
            span = t[s:e]
            if digit_runs(span) == digit_runs(q):
                return "fuzzy", span, round(score, 1)
    return None
