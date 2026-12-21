"""Record live extraction output as mock fixtures, then compare live and mock counts.

Usage (needs ANTHROPIC_API_KEY in the environment or .streamlit/secrets.toml):
    python scripts/record_fixtures.py            # every sample with a text layer
    python scripts/record_fixtures.py invoice_wrong_line.pdf

Each sample costs one or two live calls (extraction, plus a retry on failure).
Only the extraction call is recorded: mock mode never rewrites the summary.
The key is never printed.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.pipeline import run  # noqa: E402
from llm.anthropic_provider import AnthropicProvider, model_name  # noqa: E402
from llm.base import LLMError  # noqa: E402
from llm.mock_provider import record  # noqa: E402

SAMPLES = ROOT / "samples"
SKIP = {"scanned_invoice.pdf", "not_a_pdf.pdf"}  # intake stops these; no call is made
REQUIRED = "annual_report_page.pdf"


class Recorder:
    """Wraps the live provider and saves each validated extraction result."""

    name = "live"

    def __init__(self, inner: AnthropicProvider, doc_hash: str, sample: str):
        self.inner, self.doc_hash, self.sample = inner, doc_hash, sample
        self.retries = inner.retries
        self.saved: list[Path] = []

    def complete_json(self, kind, prompt, schema):
        out = self.inner.complete_json(kind, prompt, schema)
        if kind == "extract":
            out = schema.model_validate(out)
            self.saved.append(record(self.doc_hash, kind, out,
                                     note=f"Live {model_name()} output for {self.sample}."))
        return out


def counts(report) -> dict:
    v = {k: sum(d.verdict == k for d in report.verdicts)
         for k in ("verified", "flagged", "rejected")}
    c = {k: sum(x.status == k for x in report.checks) for k in ("pass", "fail", "skipped")}
    return {"mode": report.mode, "verdicts": v, "checks": c, "ignored": len(report.ignored)}


def main(names: list[str]) -> int:
    if not names and not (SAMPLES / REQUIRED).exists():
        print(f"samples/{REQUIRED} is missing. Add it before recording fixtures.")
        return 2
    try:
        live = AnthropicProvider()
    except LLMError as e:
        print(f"Cannot record: {e}")
        return 2
    files = [SAMPLES / n for n in names] if names else sorted(
        p for p in SAMPLES.glob("*.pdf") if p.name not in SKIP)
    results = {}
    for path in files:
        data = path.read_bytes()
        doc_hash = hashlib.sha256(data).hexdigest()
        rec = Recorder(live, doc_hash, path.name)
        live_report = run(data, mode="live", provider=rec)
        mock_report = run(data, mode="mock")
        results[path.name] = {"fixtures": [p.name for p in rec.saved],
                              "live": counts(live_report), "mock": counts(mock_report),
                              "live_warnings": live_report.warnings}
        print(path.name, json.dumps(results[path.name]["live"]),
              "| mock", json.dumps(results[path.name]["mock"]))
    out = ROOT / "llm" / "fixtures" / "recording_report.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
