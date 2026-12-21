"""Pydantic v2 schemas for the Renter Evidence Ledger.

Rule: no source, no row. Every extracted fact carries a Source
(message_id + exact quote). Status fields on Issue are set only by rules.py.
"""
import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["tenant", "landlord"]
ClaimType = Literal["fixed", "scheduled", "will_fix", "denied", "info_request"]
# problem_persists: tenant says the problem is still there or came back.
# status_request: tenant chases a reply or a promise ("still waiting").
FollowupType = Literal["problem_persists", "status_request", "other"]
SourceType = Literal["email", "portal"]
DateTrust = Literal["exif", "user_entered", "none"]
Status = Literal[
    "open",
    "no_response",
    "promise_outstanding",
    "conflict",
    "conflict_unverified",
    "completed_unconfirmed",
    "resolved",
]


class Message(BaseModel):
    """One email in the thread (output of parse.py)."""

    id: str
    sender: str
    role: Role
    date: dt.date
    subject: str | None = None
    body: str


class Source(BaseModel):
    source_type: SourceType  # email: message_id is an email id (m01); portal: a request id (MR-48213-1)
    message_id: str
    quote: str  # must appear verbatim (after normalization) in the message body
    verified: bool = False


class LandlordClaim(BaseModel):
    claim_type: ClaimType
    date: dt.date
    source: Source


class TenantFollowup(BaseModel):
    followup_type: FollowupType  # labeled by the LLM, quote verified by code
    date: dt.date                # date of the cited message (code, not LLM)
    source: Source


class Evidence(BaseModel):
    file: str
    issue_id: str  # user-tagged
    date: dt.date | None
    date_trust: DateTrust
    date_note: str | None = None  # why a date was ignored or downgraded (verify.py)


class Issue(BaseModel):
    id: str
    title: str
    room: str | None
    first_reported: dt.date
    report_source: Source
    # Later tenant messages about this same issue ("still waiting", "it's back").
    # Linked to the existing issue, never extracted as a new one.
    tenant_followups: list[TenantFollowup] = Field(default_factory=list)
    claims: list[LandlordClaim] = Field(default_factory=list)
    tenant_confirmed_fixed: Source | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    # Set by rules.py, never by the LLM.
    status: Status | None = None
    days_since_report: int | None = None  # as_of_date - first_reported, every issue
    resolved_in_days: int | None = None   # resolved only: report -> tenant confirmation
    closed_in_days: int | None = None     # completed_unconfirmed only: report -> landlord completion
    unconfirmed_days: int | None = None   # completed_unconfirmed only: completion -> as_of_date
    status_rule: str | None = None  # human-readable rule that produced status


# ---------------------------------------------------------------------------
# LLM extraction contract. The LLM returns only ids and verbatim quotes: no
# dates, no status. extract.py derives dates from the cited messages.
# extra="forbid" so stray keys fail validation (and the JSON schema sent to
# the provider has additionalProperties: false).
# ---------------------------------------------------------------------------
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RawSource(_Strict):
    message_id: str
    quote: str


class RawClaim(_Strict):
    claim_type: ClaimType
    message_id: str
    quote: str


class RawFollowup(_Strict):
    followup_type: FollowupType
    message_id: str
    quote: str


class RawIssue(_Strict):
    id: str
    title: str
    room: str | None
    report: RawSource
    tenant_followups: list[RawFollowup]
    claims: list[RawClaim]
    tenant_confirmed_fixed: RawSource | None


class RawPortalLink(_Strict):
    """Email facts the LLM proposes attaching to an EXISTING portal issue."""

    issue_id: str  # a portal issue id, e.g. MR-48213-1
    tenant_followups: list[RawFollowup]
    claims: list[RawClaim]
    tenant_confirmed_fixed: RawSource | None


class ExtractionOutput(_Strict):
    issues: list[RawIssue]           # issues first reported by email
    portal_links: list[RawPortalLink]


class Rejection(BaseModel):
    """A fact the pipeline refused to put in the ledger, kept for the UI."""

    issue_id: str | None
    field: str  # e.g. "claims[1]", "report", "tenant_followups[0]"
    message_id: str
    quote: str
    reason: str  # e.g. "unknown message_id", "quote not found"


class ExtractionResult(BaseModel):
    provider: str
    issues: list[Issue]
    rejected: list[Rejection] = Field(default_factory=list)


class SourceCheck(BaseModel):
    """How one Source passed verification (shown in the UI trace)."""

    issue_id: str
    field: str
    source_type: SourceType
    message_id: str
    method: Literal["exact", "normalized", "fuzzy"]
    score: float  # 100 for exact/normalized, rapidfuzz partial_ratio for fuzzy


class VerifyResult(BaseModel):
    issues: list[Issue]                  # only verified facts; every Source.verified is True
    rejected: list[Rejection] = Field(default_factory=list)
    checks: list[SourceCheck] = Field(default_factory=list)


class Ledger(BaseModel):
    """Full pipeline output: the ledger plus everything the UI needs to trace it."""

    as_of_date: dt.date
    record_dates: dict[str, dt.date] = Field(default_factory=dict)  # email/portal id -> date
    issues: list[Issue]
    rejected: list[Rejection] = Field(default_factory=list)
    checks: list[SourceCheck] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    provider: str
