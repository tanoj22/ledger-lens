"""Review Board (code only). Turns source results and checks into verdicts.

Pattern ported from renter-evidence-ledger/rules.py: the order and thresholds
live in rules.yaml, each rule id maps to one function here, the config is
validated on load, and the first matching rule wins per value.
"""
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator

from core.schemas import Check, ExtractedValue, Verdict

RULES_FILE = Path(__file__).resolve().parent / "rules.yaml"


class RuleSpec(BaseModel):
    id: str
    verdict: Literal["verified", "flagged", "rejected"]
    coverage: Literal["checked", "source_only"] = "checked"


class BoardConfig(BaseModel):
    low_confidence_below: float
    rules: list[RuleSpec]

    @model_validator(mode="after")
    def _every_rule_once(self) -> "BoardConfig":
        ids = [r.id for r in self.rules]
        if sorted(ids) != sorted(RULES):
            raise ValueError(f"rules.yaml must list every rule exactly once: {sorted(RULES)}")
        if self.rules[-1].verdict != "verified" or self.rules[-1].coverage != "source_only":
            raise ValueError("the last rule must be the source_only fallback")
        return self


def load_config(path: Path = RULES_FILE) -> BoardConfig:
    return BoardConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


@dataclass
class Facts:
    """What the board knows about one value."""
    value: ExtractedValue
    checks: list[Check]  # every check that involves this value
    cfg: BoardConfig

    def where(self, status: str) -> list[Check]:
        return [c for c in self.checks if c.status == status]


Hit = tuple[list[str], list[str]] | None  # (reasons, check ids) when the rule matches


def _ids(checks: list[Check]) -> list[str]:
    return [c.id for c in checks]


def _not_found(f: Facts) -> Hit:
    v = f.value
    if v.source_status in (None, "not_found"):
        note = v.source_note or "Not checked against the document."
        return [f"Not found in the document. {note}".strip()], []


def _blamed(f: Facts) -> Hit:
    cs = [c for c in f.where("fail") if f.value.id in c.blame]
    if cs:
        return [c.detail for c in cs], _ids(cs)


def _suspect(f: Facts) -> Hit:
    cs = [c for c in f.where("fail") if f.value.id in c.suspects]
    if cs:
        return [c.suspects[f.value.id] for c in cs], _ids(cs)


def _not_isolated(f: Facts) -> Hit:
    cs = [c for c in f.where("fail")
          if not c.blame and not c.suspects and c.specialist != "crossref"]
    if cs:
        return [c.detail for c in cs], _ids(cs)


def _crossref(f: Facts) -> Hit:
    cs = [c for c in f.where("fail") if c.specialist == "crossref"]
    if cs:
        return [c.detail for c in cs], _ids(cs)


def _consistent(f: Facts) -> Hit:
    cs = [c for c in f.where("fail") if c.blame and c.target_id == f.value.id]
    if cs:
        return [c.detail for c in cs], _ids(cs)


def _other_page(f: Facts) -> Hit:
    if f.value.source_status == "found_other_page":
        return [f.value.source_note], []


def _ambiguous(f: Facts) -> Hit:
    if f.value.ambiguous_format:
        return [f"The format of {f.value.raw_text} is ambiguous: it could use a comma or a "
                f"dot as the decimal point. It was read as {f.value.value}."], []


def _rounding(f: Facts) -> Hit:
    cs = [c for c in f.where("pass") if c.within_tolerance and c.target_id == f.value.id]
    if cs:
        return [f"{c.detail} Matches only within rounding (off by {abs(c.difference)})."
                for c in cs], _ids(cs)


def _disagree(f: Facts) -> Hit:
    if f.value.role_notes:
        failed = [c for c in f.where("fail") if not c.blame]
        return list(f.value.role_notes) + [c.detail for c in failed], _ids(failed)


def _omitted_inexact(f: Facts) -> Hit:
    v = f.value
    if v.from_rules and v.source_status != "found_exact":
        how = {"found_normalized": "only after normalizing its format",
               "found_other_page": "only on another page"}.get(v.source_status, "not exactly")
        return [f"The AI did not report this figure. The rules read it from the table, but it "
                f"matched the document {how}, so it is not verified on the rules' reading "
                f"alone."], []


def _uncovered(f: Facts) -> Hit:
    v = f.value
    if v.location_kind == "table" and v.kind == "amount" and not f.checks:
        return ["Found in the document, but no arithmetic check covers this money figure, "
                "so it is not verified."], []


def _low_conf(f: Facts) -> Hit:
    c = f.value.role_confidence
    if c is not None and c < f.cfg.low_confidence_below:
        return [f"The extractor was unsure this is a {f.value.role or 'value'} "
                f"(confidence {c:.2f})."], []


def _skipped(f: Facts) -> Hit:
    cs = f.where("skipped")
    if cs:
        return [f"A check could not run: {c.detail}" for c in cs], _ids(cs)


def _checked(f: Facts) -> Hit:
    cs = f.where("pass")
    if cs:
        return [c.detail for c in cs], _ids(cs)


def _corroborated(f: Facts) -> Hit:
    vid = f.value.id
    # An explicit confirmation from the math checker always counts. The generic
    # one applies only when the value has no passing check of its own, so a
    # directly checked value keeps its direct reason.
    generic_ok = not f.where("pass")
    cs = [c for c in f.where("fail") if vid in c.corroborated
          or (generic_ok and (c.blame or c.suspects)
              and vid not in c.blame and vid not in c.suspects)]
    if cs:
        return [c.corroborated.get(vid, "Confirmed indirectly: the check that pinned the "
                                         "error on another figure agrees with this one.")
                for c in cs], _ids(cs)


def _source_only(f: Facts) -> Hit:
    return ["Found in document. No arithmetic check applies."], []


RULES: dict[str, Callable[[Facts], Hit]] = {
    "not_found_in_source": _not_found,
    "blamed_by_failed_check": _blamed,
    "suspect_input": _suspect,
    "ai_omitted_inexact": _omitted_inexact,
    "math_failed_not_isolated": _not_isolated,
    "crossref_mismatch": _crossref,
    "consistent_with_corrected": _consistent,
    "found_other_page": _other_page,
    "ambiguous_format": _ambiguous,
    "within_rounding_tolerance": _rounding,
    "role_disagreement": _disagree,
    "low_role_confidence": _low_conf,
    "check_skipped": _skipped,
    "verified_checked": _checked,
    "corroborated_by_blame": _corroborated,
    "uncovered_money_figure": _uncovered,
    "verified_source_only": _source_only,
}


def decide(values: list[ExtractedValue], checks: list[Check],
           config: BoardConfig | None = None) -> list[Verdict]:
    cfg = config or load_config()
    involved: dict[str, list[Check]] = {v.id: [] for v in values}
    for c in checks:
        for vid in dict.fromkeys(c.value_ids + c.blame + ([c.target_id] if c.target_id else [])):
            if vid in involved:
                involved[vid].append(c)
    out = []
    for v in values:
        facts = Facts(v, involved[v.id], cfg)
        for spec in cfg.rules:
            hit = RULES[spec.id](facts)
            if hit is not None:
                reasons, check_ids = hit
                out.append(Verdict(value_id=v.id, verdict=spec.verdict, coverage=spec.coverage,
                                   reasons=reasons, rule_id=spec.id, check_ids=check_ids))
                break
    return out
