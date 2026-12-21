# TIMELOG

| Milestone | Start | End | Minutes | Note |
|---|---|---|---|---|
| Setup: repo, venv, pinned requirements, legacy copies | 01:35 | 01:40 | 5 | Copied verify.py, models.py, llm.py, rules.py, rules.yaml into legacy/ unchanged. |
| M1 Scaffold, schemas, numbers.py | 01:40 | 01:41 | 1 | Parser handles signs, currency, scale words, unit headers; ambiguous separators flagged. 57 tests. |
| M2 Sample generator | 01:41 | 01:42 | 1 | Samples 1, 2, 3, 5, 6 built, byte-reproducible; partial expected JSON. Sample 4 left for user. |
| M3 Intake and token index | 01:42 | 01:44 | 2 | Rejects empty, non-PDF, oversize, password, zero pages, damaged; no_text_layer for scans; 3-page cap. 88 tests. |
| M4 Math checker | 01:46 | 01:50 | 4 | Invoice, bank roll-forward and column-sum rules; blame for one wrong line or one misprinted balance. 106 tests. |
| M5 Source verifier | 10:38 | 10:40 | 2 | Ported legacy match (difflib in place of rapidfuzz); exact, normalized, other page, not found; one token per value; bboxes attached. 126 tests. |
| M6 Provider, mock, heuristic, extractor | 10:40 | 10:43 | 3 | Mock ported (keyed by sha256 + kind); retry once then heuristic; extractor output checked by code, never corrected. No fixtures yet, so samples run degraded until M9. 168 tests. |
| M7 Review Board, explainer, pipeline | 10:47 | 10:51 | 4 | 13 YAML rules, first match wins; template summary, LLM summary kept only if every number is in the checks; pipeline never raises; expected JSON complete. 204 tests. |
| M7 follow-up: invoice_wrong_qty sample | 10:54 | 10:56 | 2 | Qty and price flagged as suspects when the subtotal confirms the amount; corroboration reasons reworded. 208 tests. |
| M8 Streamlit UI | 10:56 | 11:03 | 7 | Samples first, problem cards on top, verified collapsed, click to highlight, cropped overlay; two-session isolation checked in browser and AppTest. 215 tests. |
| M9 part 1: live provider and caps | 11:16 | 11:24 | 8 | Badge shows what ran; value kinds with an Ignored section; samples always replay; session cap 10 and daily cap 200; key never logged; invoice_injection sample. 235 tests. |
| M9 part 2: role checks, signed sums | 12:47 | 13:01 | 14 | AI vs rules role disagreement flags (rules win where keywords say so, omitted figures added back); uncovered money figures flagged; template summary always, AI summary below; relabel-injection tests; signed sum groups with label checks; income_statement_break sample. 270 tests. Fixtures not recorded yet: waiting for sample 4 and the key. |
| M9 part 3: OpenAI-compatible provider | 13:02 | 13:12 | 10 | openai SDK provider (base URL, key, model from env or secrets), selected by REVIEWBOARD_PROVIDER, default openai_compat; shared daily cap, timeout and system prompt; fake server speaks both formats; both providers run the failure tests; tests never read real secrets. 298 tests. Fixtures still waiting for sample 4 and the service settings. |
| M9 part 4: sample 4 and fixtures | 13:25 | 13:53 | 28 | Apple 10-K balance sheet page; columns split by a lone $ realigned; Groq gpt-oss-120b with low reasoning effort (8,000 tokens/min free tier) and paced recording; JSON-check 400s retried; labels taken from the document; prompt asks for every cell and rates in labels; 7 fixtures recorded, live and mock match. 306 tests. |
| M9 part 5: option 2, identity check, busy note | 13:55 | 14:05 | 10 | Figures the AI left out take their check verdict only with an exact source match; "AI extraction was incomplete" note under the summary; balance identity per year column; balance_sheet_break sample recorded; injection re-recorded (valid first try); 429 upload shows the busy note; rules-only statement misses worded as a guess. 317 tests. |
