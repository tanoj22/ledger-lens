"""Mock provider: replays recorded responses. Ported from renter-evidence-ledger/llm.py.

Key = sha256(pdf_bytes) + call kind (spec), stored as
fixtures/<first 16 hex of sha256>_<kind>.json. Keys in a fixture that start
with "_" are recording notes, not model output, and are dropped (as in the
legacy module). A missing fixture raises LLMError, which the caller turns into
the heuristic fallback; nothing reaches the user as an exception.
"""
import json
from pathlib import Path

from pydantic import BaseModel

from llm.base import LLMError

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


def fixture_path(doc_hash: str, kind: str, directory: Path = FIXTURE_DIR) -> Path:
    return Path(directory) / f"{doc_hash[:16]}_{kind}.json"


class MockProvider:
    name = "mock"
    retries = 0  # a recording does not change on retry

    def __init__(self, doc_hash: str, directory: Path = FIXTURE_DIR):
        self.doc_hash = doc_hash
        self.directory = Path(directory)

    def complete_json(self, kind: str, prompt: str, schema: type[BaseModel]) -> BaseModel:
        path = fixture_path(self.doc_hash, kind, self.directory)
        if not path.exists():
            raise LLMError("No recorded AI response for this file.")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise LLMError("The recorded AI response could not be read.") from e
        if isinstance(data, dict):
            data = {k: v for k, v in data.items() if not k.startswith("_")}
        return schema.model_validate(data)


def record(doc_hash: str, kind: str, result: BaseModel, note: str = "",
           directory: Path = FIXTURE_DIR) -> Path:
    """Save a provider result as a fixture (used when recording live runs)."""
    path = fixture_path(doc_hash, kind, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"_note": note} if note else {}
    data.update(json.loads(result.model_dump_json()))
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path
