"""Quote verification and photo date trust. Pure code, no LLM.

Quotes
  Every Source is checked against the text it cites: the email body (source_type
  email) or the portal card (source_type portal). Order of attempts:
    exact       quote is a substring of the raw text
    normalized  substring after normalize(): smart quotes -> straight, dashes -> "-",
                NBSP -> space, whitespace collapsed
    fuzzy       rapidfuzz partial_ratio >= FUZZY_MIN_SCORE on normalized text, quote at
                least FUZZY_MIN_LEN chars, and every number in the quote identical to
                the matched span (fuzzy never changes a date or amount).
                The quote is then REPLACED by the matched
                span of the message (widened to whole words), so the ledger only ever
                shows text that is really in the message.
  Anything else is rejected with reason "quote not found". Role checks: a report,
  follow-up or confirmation must cite a tenant email, a claim a landlord email.
  Rejected facts are removed: a rejected report drops the whole issue (no source,
  no row); a rejected claim, follow-up or confirmation drops just that fact.

Photos
  Date trust: EXIF DateTimeOriginal ("exif") > user-entered ("user_entered") > "none".
  A date before the first record or after as_of_date is implausible: date_trust is
  downgraded to "none", the date is dropped, and date_note says why.
  An unreadable image is skipped with a warning.
"""
import datetime as dt
import json
import re
import unicodedata
from pathlib import Path

import piexif
from PIL import Image, UnidentifiedImageError
from rapidfuzz import fuzz

from models import (
    Evidence,
    Issue,
    Message,
    Rejection,
    Source,
    SourceCheck,
    VerifyResult,
)
from portal import PortalRequest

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


def _widen(text: str, start: int, end: int) -> tuple[int, int]:
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    while end < len(text) and not text[end].isspace():
        end += 1
    return start, end


def match_quote(quote: str, text: str) -> tuple[str, str, float] | None:
    """Return (method, quote_to_store, score) or None if the quote is not in text."""
    if quote and quote in text:
        return "exact", quote, 100.0
    q, t = normalize(quote), normalize(text)
    if not q:
        return None
    if q in t:
        return "normalized", q, 100.0
    if len(q) >= FUZZY_MIN_LEN:
        a = fuzz.partial_ratio_alignment(q, t)
        if a.score >= FUZZY_MIN_SCORE:
            start, end = _widen(t, a.dest_start, a.dest_end)
            span = t[start:end]
            # Fuzzy may forgive a typo in a word, never a different date or number.
            if _DIGITS.findall(span) == _DIGITS.findall(q):
                return "fuzzy", span, round(a.score, 1)
    return None


# Which role each field must cite (email sources only).
_EXPECTED_ROLE = {"report": "tenant", "tenant_followups": "tenant",
                  "tenant_confirmed_fixed": "tenant", "claims": "landlord"}


def verify_issues(issues: list[Issue], messages: list[Message],
                  portal: list[PortalRequest] | None = None) -> VerifyResult:
    emails = {m.id: m for m in messages}
    cards = {r.id: r for r in (portal or [])}
    rejected: list[Rejection] = []
    checks: list[SourceCheck] = []

    def check(issue_id: str, field: str, src: Source) -> Source | None:
        def reject(reason: str) -> None:
            rejected.append(Rejection(issue_id=issue_id, field=field, message_id=src.message_id,
                                      quote=src.quote, reason=reason))

        if src.source_type == "email":
            msg = emails.get(src.message_id)
            if msg is None:
                return reject("unknown message_id")
            expected = _EXPECTED_ROLE[field.split("[")[0]]
            if msg.role != expected:
                return reject(f"cites a {msg.role} message, expected {expected}")
            text = msg.body
        else:
            card = cards.get(src.message_id)
            if card is None:
                return reject("unknown portal request")
            text = card.text
        found = match_quote(src.quote, text)
        if found is None:
            return reject("quote not found")
        method, quote, score = found
        checks.append(SourceCheck(issue_id=issue_id, field=field, source_type=src.source_type,
                                  message_id=src.message_id, method=method, score=score))
        return src.model_copy(update={"quote": quote, "verified": True})

    verified: list[Issue] = []
    for issue in issues:
        report = check(issue.id, "report", issue.report_source)
        if report is None:
            continue  # no source, no row
        claims = []
        for n, c in enumerate(issue.claims):
            s = check(issue.id, f"claims[{n}]", c.source)
            if s:
                claims.append(c.model_copy(update={"source": s}))
        followups = []
        for n, f in enumerate(issue.tenant_followups):
            s = check(issue.id, f"tenant_followups[{n}]", f.source)
            if s:
                followups.append(f.model_copy(update={"source": s}))
        confirmed = None
        if issue.tenant_confirmed_fixed:
            confirmed = check(issue.id, "tenant_confirmed_fixed", issue.tenant_confirmed_fixed)
        verified.append(issue.model_copy(update={
            "report_source": report, "claims": claims,
            "tenant_followups": followups, "tenant_confirmed_fixed": confirmed,
        }))
    return VerifyResult(issues=verified, rejected=rejected, checks=checks)


# ---------------------------------------------------------------------------
# Photos
# ---------------------------------------------------------------------------
def _exif_date(img: Image.Image) -> dt.date | None:
    raw = img.info.get("exif")
    if not raw:
        return None
    try:
        stamp = piexif.load(raw).get("Exif", {}).get(piexif.ExifIFD.DateTimeOriginal)
        return dt.datetime.strptime(stamp.decode("ascii").strip("\x00 "), "%Y:%m:%d %H:%M:%S").date()
    except Exception:  # malformed EXIF block or timestamp: treat as no EXIF date
        return None


def read_photo(path: Path, issue_id: str, user_entered_date: dt.date | None,
               earliest: dt.date, as_of: dt.date) -> tuple[Evidence | None, str | None]:
    """Return (evidence, warning). Evidence is None when the image is unreadable."""
    path = Path(path)
    try:
        with Image.open(path) as img:
            img.verify()  # structural check; the image must be reopened after verify()
        with Image.open(path) as img:
            img.load()
            exif = _exif_date(img)
    except (FileNotFoundError, UnidentifiedImageError, OSError, SyntaxError) as e:
        return None, f"{path.name}: not a readable image, skipped ({type(e).__name__})"

    if exif:
        date, trust, label = exif, "exif", "EXIF date"
    elif user_entered_date:
        date, trust, label = user_entered_date, "user_entered", "user-entered date"
    else:
        return Evidence(file=path.name, issue_id=issue_id, date=None, date_trust="none"), None

    note = None
    if date > as_of:
        note = f"{label} {date} is after the as-of date {as_of}; date ignored"
    elif date < earliest:
        note = f"{label} {date} is before the first record ({earliest}); date ignored"
    if note:
        return (Evidence(file=path.name, issue_id=issue_id, date=None, date_trust="none", date_note=note),
                f"{path.name}: {note}")
    return Evidence(file=path.name, issue_id=issue_id, date=date, date_trust=trust), None


def load_photos(tags_file: Path, photo_dir: Path, earliest: dt.date,
                as_of: dt.date) -> tuple[list[Evidence], list[str]]:
    """Read photo_tags.json ([{file, issue_id, user_entered_date}]) and every tagged photo."""
    tags = json.loads(Path(tags_file).read_text(encoding="utf-8"))
    evidence, warnings = [], []
    for tag in tags:
        user = dt.date.fromisoformat(tag["user_entered_date"]) if tag.get("user_entered_date") else None
        ev, warning = read_photo(Path(photo_dir) / tag["file"], tag["issue_id"], user, earliest, as_of)
        if warning:
            warnings.append(warning)
        if ev:
            evidence.append(ev)
    return evidence, warnings


def attach_evidence(issues: list[Issue], evidence: list[Evidence]) -> tuple[list[Issue], list[str]]:
    by_id = {i.id: i.model_copy(update={"evidence": list(i.evidence)}) for i in issues}
    warnings = []
    for ev in evidence:
        if ev.issue_id in by_id:
            by_id[ev.issue_id].evidence.append(ev)
        else:
            warnings.append(f"{ev.file}: tagged to unknown issue {ev.issue_id}, not attached")
    return [by_id[i.id] for i in issues], warnings


def earliest_record(messages: list[Message], portal: list[PortalRequest] | None = None) -> dt.date:
    dates = [m.date for m in messages] + [r.requested_on for r in (portal or [])]
    return min(dates)
