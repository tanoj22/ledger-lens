from decimal import Decimal as D

import pytest
import yaml
from pydantic import ValidationError

from board.review_board import RULES_FILE, BoardConfig, decide, load_config
from core.schemas import Check, ExtractedValue


def V(vid, status="found_exact", **kw):
    kw.setdefault("location_kind", "table")
    return ExtractedValue(id=vid, raw_text="1.00", value=D("1.00"), page=1, label="x",
                          source_status=status, **kw)


def C(cid, status, ids, target=None, blame=(), within=False, specialist="math_checker"):
    return Check(id=cid, specialist=specialist, rule_id=cid, status=status, value_ids=list(ids),
                 target_id=target, blame=list(blame), within_tolerance=within,
                 difference=D("0.01") if within else D(0), detail=f"detail {cid}")


def verdict(values, checks, vid="a"):
    return next(v for v in decide(values, checks) if v.value_id == vid)


def test_not_found_beats_everything():
    v = verdict([V("a", "not_found", source_note="Gone.")],
                [C("f", "fail", ["a"], target="a", blame=["a"])])
    assert (v.verdict, v.rule_id) == ("rejected", "not_found_in_source")
    assert "Gone." in v.reasons[0]


def test_unverified_value_is_rejected():
    v = verdict([V("a", None)], [])
    assert v.verdict == "rejected"


def test_blamed_beats_not_isolated():
    checks = [C("f1", "fail", ["a"], target="a", blame=["a"]), C("f2", "fail", ["a", "b"])]
    v = verdict([V("a"), V("b")], checks)
    assert (v.verdict, v.rule_id, v.check_ids) == ("rejected", "blamed_by_failed_check", ["f1"])


def test_not_isolated_flags_all_involved():
    checks = [C("f", "fail", ["a", "b", "t"], target="t")]
    vs = decide([V("a"), V("b"), V("t")], checks)
    assert {v.verdict for v in vs} == {"flagged"}
    assert {v.rule_id for v in vs} == {"math_failed_not_isolated"}


def test_target_of_isolated_failure_is_consistent_with_corrected():
    checks = [C("sum", "fail", ["l1", "l3", "sub"], target="sub", blame=["l3"]),
              C("next", "pass", ["sub", "tax", "tot"], target="tot")]
    vs = {v.value_id: v for v in decide([V("l1"), V("l3"), V("sub"), V("tax"), V("tot")], checks)}
    assert (vs["sub"].verdict, vs["sub"].rule_id) == ("flagged", "consistent_with_corrected")
    assert vs["l3"].verdict == "rejected"
    # l1 has no passing check of its own here, but the isolating check agrees with it.
    assert (vs["l1"].verdict, vs["l1"].rule_id) == ("verified", "corroborated_by_blame")
    assert vs["tot"].rule_id == "verified_checked"


def test_passing_check_does_not_override_flags():
    ok = C("p", "pass", ["a"], target="a")
    assert verdict([V("a", "found_other_page", source_note="Found on page 2.")], [ok]).rule_id == "found_other_page"
    assert verdict([V("a", ambiguous_format=True)], [ok]).rule_id == "ambiguous_format"
    assert verdict([V("a", role_confidence=0.3, role="amount")], [ok]).rule_id == "low_role_confidence"


def test_heuristic_without_confidence_not_flagged():
    assert verdict([V("a", role_confidence=None)], [C("p", "pass", ["a"])]).verdict == "verified"
    assert verdict([V("a", role_confidence=0.6)], [C("p", "pass", ["a"])]).verdict == "verified"


def test_within_tolerance_flags_target_only():
    checks = [C("s", "pass", ["x", "y", "t"], target="t", within=True)]
    vs = {v.value_id: v for v in decide([V("x"), V("y"), V("t")], checks)}
    assert vs["t"].rule_id == "within_rounding_tolerance" and vs["t"].verdict == "flagged"
    assert vs["x"].rule_id == "verified_checked"


def test_skipped_check_flags():
    v = verdict([V("a")], [C("s", "skipped", ["a"]), C("p", "pass", ["a"])])
    assert (v.verdict, v.rule_id) == ("flagged", "check_skipped")


def test_crossref_mismatch_flags():
    v = verdict([V("a")], [C("x", "fail", ["a", "b"], specialist="crossref")])
    assert v.rule_id == "crossref_mismatch"


def test_verified_checked_and_source_only():
    v = verdict([V("a")], [C("p", "pass", ["a"])])
    assert (v.verdict, v.coverage, v.check_ids) == ("verified", "checked", ["p"])
    # Source only: a prose figure, or a table figure that is not money.
    s = verdict([V("a", location_kind="text")], [])
    assert (s.verdict, s.coverage, s.rule_id) == ("verified", "source_only", "verified_source_only")
    assert s.reasons == ["Found in document. No arithmetic check applies."]
    assert verdict([V("a", kind="quantity")], []).rule_id == "verified_source_only"


def test_uncovered_money_figure_is_flagged_not_verified():
    s = verdict([V("a")], [])
    assert (s.verdict, s.rule_id) == ("flagged", "uncovered_money_figure")
    assert "no arithmetic check covers" in s.reasons[0]
    # Any check at all, even a skipped one, takes precedence with its own reason.
    assert verdict([V("a")], [C("s", "skipped", ["a"])]).rule_id == "check_skipped"


def test_role_disagreement_flags_but_never_outranks_rejection():
    v = verdict([V("a", role_notes=["The AI read this row as other."])], [C("p", "pass", ["a"])])
    assert (v.verdict, v.rule_id) == ("flagged", "role_disagreement")
    assert v.reasons == ["The AI read this row as other."]
    r = verdict([V("a", role_notes=["x"])], [C("f", "fail", ["a"], target="a", blame=["a"])])
    assert r.rule_id == "blamed_by_failed_check"


def test_every_value_gets_exactly_one_verdict():
    values = [V(str(i)) for i in range(5)]
    assert [v.value_id for v in decide(values, [])] == [str(i) for i in range(5)]


def test_config_must_list_every_rule(tmp_path):
    data = yaml.safe_load(RULES_FILE.read_text(encoding="utf-8"))
    data["rules"] = data["rules"][1:]
    with pytest.raises(ValidationError):
        BoardConfig.model_validate(data)


def test_config_last_rule_must_be_source_only():
    data = yaml.safe_load(RULES_FILE.read_text(encoding="utf-8"))
    data["rules"] = data["rules"][-1:] + data["rules"][:-1]
    with pytest.raises(ValidationError):
        BoardConfig.model_validate(data)


def test_order_comes_from_yaml():
    cfg = load_config()
    # Move verified_checked above found_other_page: a found-elsewhere value with a
    # passing check is then verified.
    ids = [r.id for r in cfg.rules]
    rules = list(cfg.rules)
    vc = rules.pop(ids.index("verified_checked"))
    rules.insert(0, vc)
    cfg2 = BoardConfig(low_confidence_below=cfg.low_confidence_below, rules=rules)
    v = decide([V("a", "found_other_page")], [C("p", "pass", ["a"])], cfg2)[0]
    assert v.rule_id == "verified_checked"


def test_explicit_corroboration_reason_and_direct_check_kept():
    line = C("line", "fail", ["q", "p", "a"], target="a", blame=["a"])
    line.corroborated = {"q": "Confirmed indirectly: the subtotal matches 12 x $45.00.",
                         "p": "Confirmed indirectly: the subtotal matches 12 x $45.00."}
    other = C("sum", "fail", ["l1", "a", "sub"], target="sub", blame=["a"])
    own = C("l1check", "pass", ["l1"], target="l1")
    vs = {v.value_id: v for v in decide([V("q"), V("p"), V("a"), V("l1"), V("sub")],
                                        [line, other, own])}
    assert vs["q"].reasons == ["Confirmed indirectly: the subtotal matches 12 x $45.00."]
    assert vs["q"].rule_id == "corroborated_by_blame"
    assert vs["l1"].rule_id == "verified_checked"  # its own passing check wins


def test_suspects_flagged_not_rejected():
    line = C("line", "fail", ["q", "p", "a"], target="a")
    line.suspects = {"q": "qty or price wrong", "p": "qty or price wrong"}
    line.corroborated = {"a": "Confirmed indirectly: the subtotal matches the line amount."}
    vs = {v.value_id: v for v in decide([V("q"), V("p"), V("a")], [line])}
    assert (vs["q"].verdict, vs["q"].rule_id) == ("flagged", "suspect_input")
    assert (vs["a"].verdict, vs["a"].rule_id) == ("verified", "corroborated_by_blame")


def test_rules_read_figure_needs_an_exact_match():
    # Option 2: a figure the AI left out, read by the rules with an exact match,
    # takes the verdict its checks earn.
    v = verdict([V("a", from_rules=True)], [C("p", "pass", ["a"])])
    assert (v.verdict, v.rule_id) == ("verified", "verified_checked")
    n = verdict([V("a", "found_normalized", from_rules=True)], [C("p", "pass", ["a"])])
    assert (n.verdict, n.rule_id) == ("flagged", "ai_omitted_inexact")
    assert "only after normalizing" in n.reasons[0]
    # An uncovered money figure stays flagged either way.
    assert verdict([V("a", from_rules=True)], []).rule_id == "uncovered_money_figure"
