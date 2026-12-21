# SPEC.md: Review Board for Financial Documents

## What this is
A case-study prototype for MiraFlores AI (AI Engineer, Tax). A user uploads a financial PDF (invoice, bank statement, annual report page). Specialist checkers test every number. A Review Board gives each number a verdict, **verified / flagged / rejected**, with reasons that trace to a page, a location, and a rule.

Design rule: **multi-specialist, not multi-chatbot.** Code makes every decision. The LLM is used only for (1) extraction structure, (2) finding cross-reference pairs, (3) writing explanations. Every LLM output is checked by code before it is used.

Time budget: 2 to 4 hours total. Ship the core path first. Anything marked CUT LINE can be dropped.

## Hard constraints
- Python 3.11, Streamlit, Pydantic v2, pdfplumber (text, words, tables), PyMuPDF (rendering, bbox overlays), PyYAML, pytest.
- Money is `Decimal`, never `float`.
- The app must never crash on any upload. Every failure becomes a visible, explained status.
- No tax forms (W-2, 1040, 1099, K-1). That is MiraFlores's core product.
- Per-session state only (`st.session_state`, per-session temp dirs). No module-level globals holding user data. One reviewer must never see or affect another's run.
- Do not build deferred features (see bottom) unless asked.
- Ask before adding a dependency not listed here.
- README and UI copy: plain language, no em dashes.

## LLM modes
Set by env `REVIEWBOARD_LLM_MODE` = `live` | `mock`. Default `mock` locally and in tests.

- `live`: real provider (Anthropic by default; model name from env `REVIEWBOARD_MODEL`). Key from Streamlit secrets or env. Account has a spending limit.
  - Per-session cap: 10 runs. Max 3 pages per document (process first 3, say so). Max 10 MB.
  - Timeout 45 s per call. On timeout, error, or invalid JSON: retry once, then fall back to heuristic mode.
- `mock`: replays recorded fixtures keyed by `sha256(pdf_bytes) + call_kind`. On an unrecorded input, use heuristic mode. Never raise.
- `heuristic` (fallback, no LLM): pdfplumber tables + header keyword matching for column roles (qty, unit price, rate, amount, debit, credit, balance, total). Templated explanations.

The UI always shows a mode badge: **Live**, **Mock**, or **Degraded (no AI, rules only)**.

Provider interface (`llm/base.py`):
```python
class LLMProvider(Protocol):
    def complete_json(self, kind: str, prompt: str, schema: type[BaseModel]) -> BaseModel: ...
```
Validate every response against its Pydantic schema. A schema failure is a fallback trigger, not an exception to the user.

## Pipeline
```
PDF bytes
  -> intake        (validate, open, build token index)
  -> extractor     (AI: tables, numbers, roles, page + bbox)
  -> source_verifier (code)
  -> math_checker  (code)
  -> crossref      (AI pairs, code compares)        [CUT LINE]
  -> review_board  (code decides, rules.yaml)
  -> explainer     (AI explains, code validates)    [templates if no AI]
  -> Report
```

### 1. Intake (`core/pdf.py`)
- Reject cleanly with a reason: not a PDF (check magic bytes, not extension), encrypted, zero pages, over size.
- No text layer (scanned image): return status `no_text_layer`. Show the page image and the message "This page is an image. No numbers can be traced to text, so nothing is verified." Produce **zero verdicts**. This is the designed hard-input case: the system refuses to guess.
- Build a **token index**: every word from `page.extract_words()` with page number and bbox. Parse numeric tokens with `core/numbers.py`.

### 2. Number parsing (`core/numbers.py`)
Handle: `$1,234.56`, `1234.56`, `(1,234)` as negative, `-1,234`, `1,234-`, `12%`, `4.2 billion`, `$4.2B`, currency symbols ($, €, £, ₹). Unit headers like "(in millions)" or "in thousands" set a table-level multiplier. Ambiguous formats (`1.234` could be 1234 or 1.234) are parsed as written and flagged `ambiguous_format`. Track decimal precision of each value; tolerance depends on it.

### 3. Extractor (`specialists/extractor.py`)
LLM receives page text plus pdfplumber table candidates and returns structure:
- tables with `column_roles` (quantity, unit_price, amount, tax_rate, debit, credit, balance, label, other) and `row_roles` (line_item, subtotal, tax, discount, total, opening_balance, transaction, closing_balance, header, other)
- every numeric value with `raw_text`, `page`, `table_id/row/col` or `text` location, `label`, `unit_multiplier`
The LLM may misread. That is the source verifier's job, so never "fix" LLM values silently.

### 4. Source verifier (`specialists/source_verifier.py`, code)
For each extracted value: find it in the token index on the claimed page. Reuse the renter-ledger **number-preserving fuzzy match**: surrounding text may differ, digits must match exactly after normalization. Attach the matched token bbox (this drives the overlay). Results: `found_exact`, `found_normalized` (e.g. `1,234` vs `1234`), `found_other_page`, `not_found`. `not_found` means the value was invented or misread.

### 5. Math checker (`specialists/math_checker.py`, code)
Run only checks whose inputs are present and source-verified:
- `qty x unit_price = amount` per line
- `sum(line_items) = subtotal` (or `= total` if no subtotal)
- `subtotal + tax - discount = total`
- `subtotal x tax_rate = tax` when a rate is shown
- bank roll-forward: `balance[i-1] + credit[i] - debit[i] = balance[i]`, and `opening + sum(credits) - sum(debits) = closing`
- annual report columns: `sum(components) = total row` when row roles say so
Tolerance: half a unit of the least precise input (0.005 for cents; 0.5 for whole units; scaled by unit multiplier). Sums allow rounding of `n x half unit`.

**Blame attribution:** when a sum fails, check whether the residual equals exactly one line's `qty x price` discrepancy. If so, blame that line and mark the total as consistent with the corrected line. Otherwise flag the total and list all lines as "could not isolate."

Each check emits a `Check` with expected, actual, difference, value_ids involved, and the rule id.

### 6. Cross-reference checker (`specialists/crossref.py`) [CUT LINE]
LLM proposes pairs: a number in prose and the table cell it refers to. Code compares after unit normalization, with tolerance from the prose figure's precision ("$4.2 billion" matches 4,213 in millions; 4,300 does not). LLM pairs whose values fail source verification are dropped.

### 7. Review Board (`board/review_board.py` + `board/rules.yaml`)
Code only. Rules in YAML, evaluated in order, first match wins per value:
- **rejected**: `not_found` in source; or a math check failed beyond tolerance and blame points to this value.
- **flagged**: math check failed but blame could not be isolated; crossref mismatch; `found_other_page`; `ambiguous_format`; passed only within rounding tolerance on a sum; extractor role low confidence; a check involving it was skipped for missing inputs.
- **verified**: source found and at least one independent check passed.
- Source found, no check applies: **verified** with `coverage = "source_only"` and reason "Found in document. No arithmetic check applies." UI shows coverage separately so it does not overclaim.
Every verdict lists the rule id and the checks that drove it.

### 8. Explainer (`board/explainer.py`)
Templates are the default and always work:
`Line 3: 12 x $45.00 = $540.00, invoice says $504.00.`
In live mode, the LLM may rewrite the summary paragraph only. Validate: every number in the LLM text must appear in the check payload (number-preserving match). If any does not, discard and use the template.

## Data model (`core/schemas.py`)
```python
class Token: page, text, bbox, value: Decimal | None
class ExtractedValue: id, raw_text, value: Decimal, unit_multiplier, page, bbox | None,
    table_id | None, row | None, col | None, role | None, label, location_kind: "table" | "text"
class Table: id, page, column_roles, row_roles, unit_multiplier
class Check: id, specialist, rule_id, status: "pass" | "fail" | "skipped",
    value_ids, expected, actual, difference, detail
class Verdict: value_id, verdict: "verified" | "flagged" | "rejected",
    coverage: "checked" | "source_only", reasons: list[str], rule_id, check_ids
class Report: doc_hash, status, mode, pages_processed, values, tables, checks, verdicts, summary, warnings
```
Report is downloadable as JSON.

## UI (`app.py`)
- Top: upload, or one-click sample buttons. A reviewer must get a result in under 30 seconds with their own file.
- Mode badge and run counter.
- Left: rendered page (PyMuPDF) with bboxes colored by verdict (green / amber / red).
- Right: summary counts, then a table of values (value, location, verdict, reason). Filter by verdict.
- Expander per specialist: which checks ran, passed, failed, skipped.
- Download JSON report.
- Errors appear as a clear message box, never a traceback.

## Repo layout
```
app.py
core/        schemas.py  pdf.py  numbers.py  pipeline.py  matching.py
specialists/ extractor.py  source_verifier.py  math_checker.py  crossref.py
board/       review_board.py  rules.yaml  explainer.py
llm/         base.py  anthropic_provider.py  mock_provider.py  heuristic.py  fixtures/
samples/     generate_samples.py  *.pdf  expected/*.json
tests/
legacy/      (optional) renter-ledger modules to port: matching, schemas, mock provider, YAML rules
```
If `legacy/` exists, port from it before writing new code for the same job.

## Samples (`samples/generate_samples.py`, reportlab)
1. `invoice_clean.pdf`: all checks pass.
2. `invoice_wrong_line.pdf`: line 3 is 12 x $45.00 shown as $504.00. Expected: line 3 rejected, total flagged as consistent with the corrected line. **Main demo.**
3. `bank_statement_break.pdf`: one running balance does not roll forward.
4. `annual_report_page.pdf`: one real public page (SEC 10-K income statement, "in millions", parentheses negatives). Record its live LLM output as a mock fixture.
5. `scanned_invoice.pdf`: image-only. Expected: `no_text_layer`, zero verdicts. **Hard-input demo.**
6. `not_a_pdf.pdf`: text file renamed. Expected: clean rejection.
Each sample has `samples/expected/<name>.json` with expected verdict counts and key verdicts.

## Tests (pytest, mock mode, no network)
- `numbers.py`: every format above, including parentheses, units, ambiguous cases.
- source verifier: exact, normalized, other page, not found (inject a fake value).
- math checker: each rule pass and fail, tolerance edges, blame attribution.
- review board: rule precedence.
- explainer: LLM text with an invented number is rejected and the template is used.
- end to end: every sample matches its expected JSON.
- robustness: random bytes, empty file, encrypted PDF, 50-page PDF; none raise.
Run `pytest -q` before marking any milestone done.

## Build order
Each milestone ends with passing tests and a one-line note in `TIMELOG.md`.
1. Scaffold, schemas, `numbers.py` + tests.
2. Sample generator.
3. Intake + token index + all invalid-input handling.
4. Math checker on hand-built structure for the invoice samples.
5. Source verifier (port fuzzy match).
6. LLM provider interface, mock provider, heuristic fallback, extractor.
7. Review Board + rules.yaml + template explainer.
8. Streamlit UI with overlay.
9. Live provider + caps; record fixtures for samples.
10. Deploy to Streamlit Community Cloud; verify two browser sessions are isolated.
11. README.
12. [CUT LINE] Cross-reference checker, LLM explainer.

## README must include
Setup (local, mock and live), sample inputs with expected outputs, how AI is used and how each AI output is checked, known limits, time spent (from `TIMELOG.md`), live URL.

## Deferred (do not build)
Consistency checker across documents, multi-page table stitching, three-way match (PO / receipt / invoice), OCR for scanned PDFs, user accounts, persistence beyond the session.
