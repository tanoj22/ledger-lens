"""Review Board: Streamlit UI.

All user data lives in st.session_state, so each browser session has its own
file, report and selection. Nothing about a run is kept at module level or in
a shared cache.
"""
import logging
from functools import partial
from pathlib import Path

import streamlit as st

from core.pdf import NO_TEXT_MESSAGE, render_overlay, render_page
from core.pipeline import run
from core.schemas import Report
from llm.base import get_mode

SESSION_LIVE_CAP = 10  # live uploads per browser session (spec)
SESSION_CAP_NOTE = ("This session has used its 10 AI reviews, so this file was checked "
                    "with rules only.")

log = logging.getLogger("review_board.app")

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
# (button label, file). The wrong-line invoice comes first: it is the main demo.
SAMPLES = [
    ("Invoice with a wrong line", "invoice_wrong_line.pdf"),
    ("Invoice with a wrong quantity", "invoice_wrong_qty.pdf"),
    ("Bank statement with a break", "bank_statement_break.pdf"),
    ("Income statement with a wrong subtotal", "income_statement_break.pdf"),
    ("Balance sheet that does not balance", "balance_sheet_break.pdf"),
    ("Clean invoice", "invoice_clean.pdf"),
    ("Scanned invoice", "scanned_invoice.pdf"),
    ("Not a PDF", "not_a_pdf.pdf"),
    ("Annual report page", "annual_report_page.pdf"),
]
MODE_BADGES = {
    "live": ("Live", "green"),
    "mock": ("Mock", "blue"),
    "degraded": ("Degraded (no AI, rules only)", "orange"),
    "none": ("No extraction ran", "gray"),
}
VERDICT_LABEL = {"rejected": "Rejected", "flagged": "Flagged", "verified": "Verified"}
VERDICT_ORDER = {"rejected": 0, "flagged": 1, "verified": 2}
ROLE_NAMES = {"quantity": "Qty", "unit_price": "Unit price", "amount": "Amount",
              "tax_rate": "Tax rate", "debit": "Debit", "credit": "Credit",
              "balance": "Balance", "other": "Value"}
CELL_STYLE = {"Rejected": "color: #b91c1c; font-weight: 600",
              "Flagged": "color: #b45309; font-weight: 600",
              "Verified": "color: #15803d"}


# ---------- session state ----------

def _state():
    ss = st.session_state
    ss.setdefault("runs", 0)
    ss.setdefault("result", None)      # {"name", "data", "report"}
    ss.setdefault("selected", None)    # value id highlighted on the page
    ss.setdefault("selected_from", None)
    ss.setdefault("page", 1)
    ss.setdefault("upload_id", None)
    ss.setdefault("live_runs", 0)      # uploads that were allowed to call the API
    return ss


def _daily_cap_left() -> int:
    from llm import live_common
    return live_common.DAILY_CAP.remaining()


def review(name: str, data: bytes, sample: bool = False) -> None:
    """Samples always replay recorded fixtures. Only uploads call the API, and
    only while the session cap and the app's daily cap allow it."""
    ss = _state()
    note = ""
    if sample:
        report = run(data, mode="mock")
    elif get_mode() != "live":
        report = run(data)
    elif ss.live_runs >= SESSION_LIVE_CAP:
        note = SESSION_CAP_NOTE
        report = run(data, use_provider=False)
    elif _daily_cap_left() <= 0:
        from llm.live_common import CAP_MESSAGE
        note = CAP_MESSAGE
        report = run(data, use_provider=False)
    else:
        ss.live_runs += 1
        report = run(data, mode="live")
        from llm.live_common import BUSY_MESSAGE, was_rate_limited
        if report.mode == "degraded" and was_rate_limited(report.warnings):
            note = BUSY_MESSAGE
    ss.runs += 1
    ss.result = {"name": name, "data": data, "report": report, "note": note}
    ss.selected, ss.selected_from, ss.page = None, None, 1


def load_sample(filename: str) -> None:
    path = SAMPLES_DIR / filename
    review(filename, path.read_bytes(), sample=True)


def select_value(vid: str | None, source: str) -> None:
    """Highlight one value's box and switch to its page. Same id again clears it."""
    ss = _state()
    if vid is None or (ss.selected == vid and source != "table"):
        ss.selected, ss.selected_from = None, None
        return
    ss.selected, ss.selected_from = vid, source
    report: Report = ss.result["report"]
    v = next((v for v in report.values if v.id == vid), None)
    if v is not None and v.source_page:
        ss.page = v.source_page


def on_row_select(key: str, ids: list[str]) -> None:
    ss = _state()
    rows = ss[key].selection.rows
    if rows:
        select_value(ids[rows[0]], "table")
    elif ss.selected_from == "table":
        select_value(None, "table")


# ---------- page ----------

def header() -> None:
    ss = _state()
    mode = ss.result["report"].mode if ss.result else get_mode()
    label, color = MODE_BADGES.get(mode, MODE_BADGES["degraded"])
    title, badge, runs = st.columns([5, 2, 2], vertical_alignment="center")
    title.markdown("## Review Board")
    with badge:
        st.badge(label, color=color)
    runs.caption(f"Reviews this session: {ss.runs}")
    if get_mode() == "live":
        runs.caption(f"AI reviews left: {max(0, SESSION_LIVE_CAP - ss.live_runs)}")
    st.caption("Specialist checkers test every number in an invoice, bank statement or annual "
               "report page. The board gives each one a verdict, verified, flagged or rejected, "
               "with the reason and where it is on the page.")


def sample_buttons() -> None:
    st.markdown("**Try a sample** (samples replay recorded AI output and never call the API)")
    available = [(label, f) for label, f in SAMPLES if (SAMPLES_DIR / f).exists()]
    cols = st.columns(len(available))
    for i, (col, (label, filename)) in enumerate(zip(cols, available)):
        col.button(label, key=f"sample_{filename}", on_click=load_sample, args=(filename,),
                   type="primary" if i == 0 else "secondary", width="stretch")


def on_upload() -> None:
    """Runs before the page is drawn, so the header shows this run's mode and count."""
    ss = _state()
    up = ss.get("upload")
    if up is not None and up.file_id != ss.upload_id:
        ss.upload_id = up.file_id
        review(up.name, up.getvalue())


def uploader() -> None:
    st.file_uploader("Or upload your own PDF (up to 10 MB; the first 3 pages are reviewed)",
                     key="upload", on_change=on_upload)


def where(v) -> str:
    page = v.source_page or v.page
    if v.location_kind == "text":
        return f"Page {page}, text"
    col = ROLE_NAMES.get(v.role or "other", "Value")
    return f"Page {page}, {v.label or 'row ' + str(v.row)}, {col}"


def value_table(rows: list[dict], key: str, height: int | None = None) -> None:
    ids = [r.pop("_id") for r in rows]
    import pandas as pd  # streamlit dependency, used only for cell styling
    df = pd.DataFrame(rows)
    styled = df.style.map(lambda x: CELL_STYLE.get(x, ""), subset=["Verdict"])
    st.dataframe(styled, key=key, hide_index=True, on_select=partial(on_row_select, key, ids),
                 selection_mode="single-row", width="stretch",
                 height=height or "auto",
                 column_config={"Reason": st.column_config.TextColumn(width="large")})


VERDICT_MD = {"rejected": ":red[**Rejected**]", "flagged": ":orange[**Flagged**]",
              "verified": ":green[**Verified**]"}


def problem_card(v, d, is_selected: bool) -> None:
    with st.container(border=True):
        text, button = st.columns([5, 1], vertical_alignment="center")
        text.markdown(f"{VERDICT_MD[d.verdict]} &nbsp; **{v.raw_text}** &nbsp; "
                      f":gray[{where(v)}]")
        text.markdown(" ".join(d.reasons))
        if v.bbox is not None:
            button.button("Shown" if is_selected else "Show", key=f"show_{v.id}",
                          on_click=select_value, args=(v.id, "card"),
                          type="primary" if is_selected else "secondary", width="stretch")


def show_report() -> None:
    ss = _state()
    res = ss.result
    report: Report = res["report"]
    st.markdown(f"#### {res['name']}")
    if res.get("note"):
        st.info(res["note"])

    if report.status in ("rejected", "error"):
        st.error(report.status_reason)
        return
    if report.status == "no_text_layer":
        st.warning(NO_TEXT_MESSAGE)
        png = render_page(res["data"], 1)
        if png:
            st.image(png, width=640)
        return

    values = {v.id: v for v in report.values}
    verdicts = sorted(report.verdicts, key=lambda d: (VERDICT_ORDER[d.verdict],
                                                      values[d.value_id].page,
                                                      values[d.value_id].row or 0,
                                                      values[d.value_id].col or 0))
    by_value = {d.value_id: d for d in verdicts}

    left, right = st.columns([6, 5], gap="large")
    with right:
        st.markdown(report.summary)
        if report.extraction_note:
            st.warning(report.extraction_note)
        if report.ai_summary:
            st.markdown("**AI summary**")
            st.caption(report.ai_summary)
        n = {k: sum(d.verdict == k for d in verdicts) for k in VERDICT_ORDER}
        st.markdown(f":red[**{n['rejected']} rejected**] &nbsp; :orange[**{n['flagged']} flagged**]"
                    f" &nbsp; :green[**{n['verified']} verified**]")
        for w in report.warnings:
            st.caption(w)

        shown = st.pills("Show", ["Rejected", "Flagged", "Verified"], selection_mode="multi",
                         default=["Rejected", "Flagged", "Verified"], key="verdict_filter")
        shown = {s.lower() for s in (shown or [])}

        def row(d):
            v = values[d.value_id]
            return {"_id": v.id, "Verdict": VERDICT_LABEL[d.verdict], "Value": v.raw_text,
                    "Where": where(v), "Reason": " ".join(d.reasons)}

        problems = [d for d in verdicts if d.verdict != "verified" and d.verdict in shown]
        if problems:
            st.markdown("**Needs attention**")
            for d in problems:
                problem_card(values[d.value_id], d, ss.selected == d.value_id)
        elif shown & {"rejected", "flagged"}:
            st.success("Nothing was rejected or flagged.")

        ok = [d for d in verdicts if d.verdict == "verified"]
        if ok and "verified" in shown:
            with st.expander(f"Verified ({len(ok)}). Select a row to see it on the page.",
                             expanded=False):
                rows = []
                for d in ok:
                    r = row(d)
                    r["Coverage"] = ("Arithmetic check" if d.coverage == "checked"
                                     else "Found in document only")
                    rows.append(r)
                value_table(rows, "tbl_verified")

        if report.ignored:
            with st.expander(f"Ignored (not financial figures) ({len(report.ignored)})",
                             expanded=False):
                st.caption("Dates, identifiers and other numbers get no verdict.")
                st.dataframe([{"Value": v.raw_text, "Kind": v.kind, "Where": where(v)}
                              for v in report.ignored], hide_index=True, width="stretch")

    with left:
        pages = report.pages_processed
        if pages > 1:
            st.segmented_control("Page", list(range(1, pages + 1)), key="page",
                                 format_func=lambda p: f"Page {p}")
        page = ss.page or 1
        boxes = [(v.bbox, by_value[v.id].verdict) for v in report.values
                 if v.bbox and v.source_page == page and v.id in by_value]
        sel = values.get(ss.selected)
        sel_box = sel.bbox if sel is not None and sel.source_page == page else None
        png = render_overlay(res["data"], page, boxes, sel_box)
        if png:
            st.image(png, width="stretch")
        else:
            st.warning("This page could not be drawn.")
        st.caption("Boxes: green verified, amber flagged, red rejected. "
                   "Blue outline: the selected row.")
        if sel is not None:
            d = by_value[sel.id]
            st.info(f"**{sel.raw_text}** ({where(sel)}): {VERDICT_LABEL[d.verdict]}. "
                    f"{' '.join(d.reasons)}")

    specialists(report)
    st.download_button("Download the full report (JSON)", report.model_dump_json(indent=2),
                       file_name=Path(res["name"]).stem + "_review.json",
                       mime="application/json")


def specialists(report: Report) -> None:
    st.markdown("#### What each specialist did")
    n_t, n_v = len(report.tables), len(report.values)
    with st.expander(f"Extractor: {n_t} table{'' if n_t == 1 else 's'}, "
                     f"{n_v} number{'' if n_v == 1 else 's'}"):
        mode = MODE_BADGES.get(report.mode, MODE_BADGES["degraded"])[0]
        st.write(f"Mode: {mode}.")
        for t in report.tables:
            st.write(f"Table {t.id} on page {t.page}: columns "
                     f"{', '.join(t.column_roles)}; unit multiplier {t.unit_multiplier}.")
    src = {}
    for v in report.values:
        src[v.source_status] = src.get(v.source_status, 0) + 1
    with st.expander("Source verifier: " + ", ".join(
            f"{n} {k.replace('_', ' ')}" for k, n in sorted(src.items(), key=lambda x: str(x[0])))):
        st.write("Each number is looked up in the page's own text. Digits must match exactly.")
        missing = [v for v in report.values if v.source_status != "found_exact"]
        for v in missing:
            st.write(f"{v.raw_text}: {v.source_status.replace('_', ' ')}. {v.source_note}")
    by = {s: [c for c in report.checks if c.status == s] for s in ("pass", "fail", "skipped")}
    with st.expander(f"Math checker: {len(report.checks)} checks, {len(by['pass'])} passed, "
                     f"{len(by['fail'])} failed, {len(by['skipped'])} skipped"):
        rows = [{"Result": c.status, "Rule": c.rule_id, "Detail": c.detail}
                for c in sorted(report.checks, key=lambda c: ("fail", "skipped", "pass").index(c.status))]
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch",
                         column_config={"Detail": st.column_config.TextColumn(width="large")})
    rules = {}
    for d in report.verdicts:
        rules[d.rule_id] = rules.get(d.rule_id, 0) + 1
    with st.expander(f"Review board: {len(report.verdicts)} verdicts"):
        st.write("Rules from board/rules.yaml, first match wins for each number.")
        for rid, n in rules.items():
            st.write(f"{rid}: {n}")


def main() -> None:
    st.set_page_config(page_title="Review Board", layout="wide")
    _state()
    header()
    sample_buttons()
    uploader()
    if st.session_state.result is not None:
        try:
            show_report()
        except Exception:
            log.exception("showing the report failed")
            st.error("Something went wrong showing this result. Try another file.")


main()
