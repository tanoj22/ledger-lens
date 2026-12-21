"""Record live extraction output as mock fixtures, then compare live and mock counts.

Usage (needs the live provider's settings in the environment or .streamlit/secrets.toml:
REVIEWBOARD_PROVIDER, and REVIEWBOARD_BASE_URL / REVIEWBOARD_API_KEY / REVIEWBOARD_MODEL
for openai_compat, or ANTHROPIC_API_KEY for anthropic):
    python scripts/record_fixtures.py            # every sample with a text layer
    python scripts/record_fixtures.py invoice_wrong_line.pdf
    python scripts/record_fixtures.py --model claude-haiku-5-5 --compare
        # run live with another model, save nothing, and compare its counts
        # with the recorded fixtures (mock mode)

Each sample costs one or two live calls (extraction, plus a retry on failure).
Only the extraction call is recorded: mock mode never rewrites the summary.
The key is never printed.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.pipeline import run  # noqa: E402
from llm.base import LLMError, make_live_provider, provider_kind  # noqa: E402
from llm.mock_provider import record  # noqa: E402

SAMPLES = ROOT / "samples"
SKIP = {"scanned_invoice.pdf", "not_a_pdf.pdf"}  # intake stops these; no call is made
REQUIRED = "annual_report_page.pdf"


class Recorder:
    """Wraps the live provider and saves each validated extraction result."""

    name = "live"

    def __init__(self, inner, doc_hash: str, sample: str):
        self.inner, self.doc_hash, self.sample = inner, doc_hash, sample
        self.retries = inner.retries
        self.saved: list[Path] = []

    def complete_json(self, kind, prompt, schema):
        if kind != "extract":  # only extraction is replayed; save the tokens
            raise LLMError("Not called while recording.")
        out = self.inner.complete_json(kind, prompt, schema)
        if kind == "extract":
            out = schema.model_validate(out)
            self.saved.append(record(self.doc_hash, kind, out,
                                     note=f"Live {provider_kind()} {self.inner.model} output for {self.sample}."))
        return out


def counts(report) -> dict:
    v = {k: sum(d.verdict == k for d in report.verdicts)
         for k in ("verified", "flagged", "rejected")}
    c = {k: sum(x.status == k for x in report.checks) for k in ("pass", "fail", "skipped")}
    return {"mode": report.mode, "verdicts": v, "checks": c, "ignored": len(report.ignored)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--model", help="model for this run (default: REVIEWBOARD_MODEL or "
                                     "the provider default)")
    ap.add_argument("--pause", type=float, default=20,
                    help="seconds between samples, for per-minute rate limits (default 20)")
    ap.add_argument("--attempts", type=int, default=3,
                    help="tries per sample when the service is rate limited (default 3)")
    ap.add_argument("--compare", action="store_true",
                    help="save no fixtures; compare live counts with the recorded fixtures")
    args = ap.parse_args(argv)
    if args.model:
        os.environ["REVIEWBOARD_MODEL"] = args.model
    names = args.names
    if not names and not (SAMPLES / REQUIRED).exists():
        print(f"samples/{REQUIRED} is missing. Add it before recording fixtures.")
        return 2
    try:
        live = make_live_provider()
    except LLMError as e:
        print(f"Cannot record: {e}")
        return 2
    files = [SAMPLES / n for n in names] if names else sorted(
        p for p in SAMPLES.glob("*.pdf") if p.name not in SKIP)
    results = {"_provider": provider_kind(), "_model": live.model,
               "_compare_only": args.compare}
    for path in files:
        data = path.read_bytes()
        doc_hash = hashlib.sha256(data).hexdigest()
        for attempt in range(1, args.attempts + 1):
            rec = live if args.compare else Recorder(live, doc_hash, path.name)
            live_report = run(data, mode="live", provider=rec)
            limited = any("(429" in w for w in live_report.warnings)
            if live_report.mode == "live" or not limited or attempt == args.attempts:
                break
            print(f"{path.name}: rate limited, waiting 60 s (attempt {attempt})")
            time.sleep(60)
        mock_report = run(data, mode="mock")
        lc, mc = counts(live_report), counts(mock_report)
        same = {k: lc[k] == mc[k] for k in ("verdicts", "checks", "ignored")}
        verdicts_same = ([(d.value_id, d.verdict) for d in live_report.verdicts]
                         == [(d.value_id, d.verdict) for d in mock_report.verdicts])
        results[path.name] = {"fixtures": [] if args.compare else [p.name for p in rec.saved],
                              "live": lc, "mock": mc, "counts_match": same,
                              "per_value_verdicts_match": verdicts_same,
                              "live_warnings": live_report.warnings}
        print(path.name, json.dumps(lc), "| mock", json.dumps(mc),
              "| match" if all(same.values()) and verdicts_same else "| DIFFERENT")
        if path != files[-1]:
            time.sleep(args.pause)
    suffix = "_" + re.sub(r"[^A-Za-z0-9._-]", "_", live.model) if args.compare else ""
    out = ROOT / "llm" / "fixtures" / f"recording_report{suffix}.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
