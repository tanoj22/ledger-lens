# TIMELOG

| Milestone | Start | End | Minutes | Note |
|---|---|---|---|---|
| Setup: repo, venv, pinned requirements, legacy copies | 01:35 | 01:40 | 5 | Copied verify.py, models.py, llm.py, rules.py, rules.yaml into legacy/ unchanged. |
| M1 Scaffold, schemas, numbers.py | 01:40 | 01:41 | 1 | Parser handles signs, currency, scale words, unit headers; ambiguous separators flagged. 57 tests. |
| M2 Sample generator | 01:41 | 01:42 | 1 | Samples 1, 2, 3, 5, 6 built, byte-reproducible; partial expected JSON. Sample 4 left for user. |
| M3 Intake and token index | 01:42 | 01:44 | 2 | Rejects empty, non-PDF, oversize, password, zero pages, damaged; no_text_layer for scans; 3-page cap. 88 tests. |
