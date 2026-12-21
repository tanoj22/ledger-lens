"""Status, days_since_report and status_rule. Pure Python, no LLM; thresholds from rules.yaml.

Only verified facts count: claims, follow-ups and confirmations whose Source is
not verified are ignored, so a rejected quote can never change a status.
A "fixed" claim is an email claim of type fixed or a portal completion; "later"
means a strictly later date than the latest verified fixed claim.

days_since_report = as_of_date - first_reported, for every issue.
For resolved: resolved_in_days = confirmation date - first_reported.
For completed_unconfirmed: closed_in_days = completion - first_reported and
unconfirmed_days = as_of_date - completion (completion = latest verified fixed claim).
"""
import datetime as dt
from pathlib import Path
from typing import Callable, get_args

import yaml
from pydantic import BaseModel, field_validator

from models import Issue, LandlordClaim, Status

RULES_FILE = Path(__file__).resolve().parent / "rules.yaml"


class RulesConfig(BaseModel):
    as_of_date: dt.date
    stale_after_days: int
    status_priority: list[Status]

    @field_validator("stale_after_days")
    @classmethod
    def _non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("stale_after_days must be >= 0")
        return v

    @field_validator("status_priority")
    @classmethod
    def _every_status_once(cls, v: list[str]) -> list[str]:
        if sorted(v) != sorted(get_args(Status)):
            raise ValueError(f"status_priority must list every status exactly once: {sorted(get_args(Status))}")
        return v


def load_config(path: Path = RULES_FILE, **overrides) -> RulesConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return RulesConfig.model_validate({**data, **overrides})


# ---------------------------------------------------------------------------
def _describe(claim: LandlordClaim) -> str:
    ref = claim.source.message_id
    if claim.source.source_type == "portal" and claim.claim_type == "fixed":
        return f"{ref} marked completed on {claim.date}"
    verb = {"fixed": "claims fixed", "will_fix": "promised a fix", "scheduled": "scheduled a repair",
            "denied": "denied the request", "info_request": "asked for information"}[claim.claim_type]
    return f"{ref} {verb} on {claim.date}"


class _Facts:
    """The verified facts of one issue, as rules see them."""

    def __init__(self, issue: Issue):
        self.issue = issue
        self.claims = sorted((c for c in issue.claims if c.source.verified), key=lambda c: c.date)
        self.followups = [f for f in issue.tenant_followups if f.source.verified]
        c = issue.tenant_confirmed_fixed
        self.confirmed = c if c and c.verified else None
        fixed = [c for c in self.claims if c.claim_type == "fixed"]
        self.fixed = fixed[-1] if fixed else None
        after = self.fixed.date if self.fixed else None
        self.trusted_photos = [e for e in issue.evidence
                               if after and e.date_trust == "exif" and e.date and e.date > after]
        self.untrusted_photos = [e for e in issue.evidence
                                 if after and e.date_trust != "exif" and e.date and e.date > after]
        self.persists = [f for f in self.followups
                         if after and f.followup_type == "problem_persists" and f.date > after]


Rule = Callable[[_Facts, RulesConfig, dict[str, dt.date]], str | None]


def _resolved(f: _Facts, cfg, dates) -> str | None:
    if f.confirmed:
        return f"Resolved: {f.confirmed.message_id} on {dates[f.confirmed.message_id]} confirms the fix."


def _conflict(f: _Facts, cfg, dates) -> str | None:
    if f.fixed and (f.trusted_photos or f.persists):
        later = [f"{e.file} (EXIF {e.date})" for e in f.trusted_photos]
        later += [f"{p.source.message_id} on {p.date} reports the problem persists" for p in f.persists]
        return f"Conflict: {_describe(f.fixed)}; later evidence: {', '.join(later)}."


def _conflict_unverified(f: _Facts, cfg, dates) -> str | None:
    if f.fixed and f.untrusted_photos:
        later = ", ".join(f"{e.file} ({e.date_trust.replace('_', '-')} {e.date})" for e in f.untrusted_photos)
        return (f"Conflict (unverified): {_describe(f.fixed)}; later photo {later} "
                "has no camera-verified date.")


def _completed_unconfirmed(f: _Facts, cfg, dates) -> str | None:
    if f.fixed:
        return f"Completed, unconfirmed: {_describe(f.fixed)}; no tenant confirmation and no later evidence."


def _promise_outstanding(f: _Facts, cfg, dates) -> str | None:
    if f.claims and f.claims[-1].claim_type in ("will_fix", "scheduled"):
        last = f.claims[-1]
        age = (cfg.as_of_date - last.date).days
        if age > cfg.stale_after_days:
            return (f"Promise outstanding: {_describe(last)}; no later landlord claim; "
                    f"{age} days old (> {cfg.stale_after_days}).")


def _no_response(f: _Facts, cfg, dates) -> str | None:
    if not f.claims:
        r = f.issue.report_source
        return f"No response: no verified landlord claim since {r.message_id} reported it on {f.issue.first_reported}."


def _open(f: _Facts, cfg, dates) -> str:
    detail = f"latest landlord claim: {_describe(f.claims[-1])}" if f.claims else "no landlord claim"
    return f"Open: {detail}; no other rule applies."


RULES: dict[str, Rule] = {
    "resolved": _resolved,
    "conflict": _conflict,
    "conflict_unverified": _conflict_unverified,
    "completed_unconfirmed": _completed_unconfirmed,
    "promise_outstanding": _promise_outstanding,
    "no_response": _no_response,
    "open": _open,
}


def apply_rules(issues: list[Issue], record_dates: dict[str, dt.date],
                config: RulesConfig | None = None) -> list[Issue]:
    """record_dates: email/portal id -> date, used for the confirmation date."""
    cfg = config or load_config()
    out = []
    for issue in issues:
        if not issue.report_source.verified:
            raise ValueError(f"{issue.id}: report_source is not verified; run verify.py first")
        facts = _Facts(issue)
        status, sentence = next((s, r) for s in cfg.status_priority
                                if (r := RULES[s](facts, cfg, record_dates)))
        resolved = status == "resolved"
        unconfirmed = status == "completed_unconfirmed"
        out.append(issue.model_copy(update={
            "status": status, "status_rule": sentence,
            "days_since_report": (cfg.as_of_date - issue.first_reported).days,
            "resolved_in_days": ((record_dates[facts.confirmed.message_id] - issue.first_reported).days
                                 if resolved else None),
            "closed_in_days": (facts.fixed.date - issue.first_reported).days if unconfirmed else None,
            "unconfirmed_days": (cfg.as_of_date - facts.fixed.date).days if unconfirmed else None,
        }))
    return out
