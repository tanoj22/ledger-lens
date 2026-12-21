"""One LLM interface, three providers. Selected by env var LLM_PROVIDER.

  LLM_PROVIDER=mock       (default) replay recorded JSON from mock_responses/, no key needed
  LLM_PROVIDER=anthropic  Claude via the anthropic SDK; model from LLM_MODEL (default claude-opus-5-5)
  LLM_PROVIDER=gemini     Gemini via google-genai; model from LLM_MODEL (default gemini-2.5-flash)
  LLM_PROVIDER=ollama     open-weights model served locally by Ollama (no key, no cost);
                          model from LLM_MODEL (default qwen2.5:7b), host from OLLAMA_HOST

Every provider has the same call: complete_json(task, system, user, schema) -> dict.
The LLM only extracts text; callers validate the dict with Pydantic, and code
(never the LLM) computes dates, arithmetic and status.

Mock key = sha256(task + "\n" + user)[:16]. `user` holds only the input data
(the rendered messages), and instructions live in `system`, so changing the
prompt wording does not invalidate recordings; changing the thread does.
"""
import hashlib
import json
import os
from pathlib import Path
from typing import Protocol

MOCK_DIR = Path(__file__).resolve().parent / "mock_responses"


class LLMError(RuntimeError):
    """Provider unavailable, missing recording, refusal, or non-JSON output."""


class LLM(Protocol):
    name: str

    def complete_json(self, task: str, system: str, user: str, schema: dict) -> dict: ...


def mock_key(task: str, user: str) -> str:
    return hashlib.sha256(f"{task}\n{user}".encode("utf-8")).hexdigest()[:16]


class MockLLM:
    name = "mock"

    def __init__(self, directory: Path = MOCK_DIR):
        self.directory = Path(directory)

    def path_for(self, task: str, user: str) -> Path:
        return self.directory / f"{task}_{mock_key(task, user)}.json"

    def complete_json(self, task: str, system: str, user: str, schema: dict) -> dict:
        path = self.path_for(task, user)
        if not path.exists():
            raise LLMError(
                f"Mock provider has no recorded response for this input ({path.name}). "
                "The mock only covers sample_data/thread.txt; set LLM_PROVIDER=ollama "
                "(local open-source model) to run on other threads."
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        # Keys starting with "_" are recording notes, not model output.
        return {k: v for k, v in data.items() if not k.startswith("_")}


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, model: str | None = None):
        try:
            import anthropic
        except ImportError as e:
            raise LLMError("LLM_PROVIDER=anthropic needs `pip install anthropic`.") from e
        self.model = model or os.getenv("LLM_MODEL", "claude-opus-5-5")
        self.client = anthropic.Anthropic()  # API key or `ant auth login` profile

    def complete_json(self, task: str, system: str, user: str, schema: dict) -> dict:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
            # If the model declines, the API retries on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise LLMError(f"Model refused the {task} request.")
        if response.stop_reason == "max_tokens":
            raise LLMError(f"{task} output was cut off at max_tokens.")
        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError(f"{task}: model returned non-JSON output.") from e


class GeminiLLM:
    name = "gemini"

    def __init__(self, model: str | None = None):
        try:
            from google import genai
        except ImportError as e:
            raise LLMError("LLM_PROVIDER=gemini needs `pip install google-genai`.") from e
        self.model = model or os.getenv("LLM_MODEL", "gemini-2.5-flash")
        self.client = genai.Client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY

    def complete_json(self, task: str, system: str, user: str, schema: dict) -> dict:
        from google.genai import types

        response = self.client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system + "\n\nReturn JSON matching this schema:\n" + json.dumps(schema),
                response_mime_type="application/json",
            ),
        )
        try:
            return json.loads(response.text or "")
        except json.JSONDecodeError as e:
            raise LLMError(f"{task}: model returned non-JSON output.") from e


class OllamaLLM:
    """Local open-weights model through Ollama's /api/chat. Standard library only.

    `format` takes the JSON schema, so Ollama constrains decoding to it; temperature 0
    keeps runs repeatable. The output is still validated by Pydantic and every quote by
    verify.py, exactly like the other providers.
    """
    name = "ollama"

    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = 600):
        self.model = model or os.getenv("LLM_MODEL") or "qwen2.5:7b"
        host = host or os.getenv("OLLAMA_HOST") or "http://localhost:11434"
        self.host = host if host.startswith("http") else f"http://{host}"
        self.timeout = timeout

    def complete_json(self, task: str, system: str, user: str, schema: dict) -> dict:
        import urllib.error
        import urllib.request

        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": schema,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 16384},
        }
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:300]
            raise LLMError(f"Ollama returned HTTP {e.code} for model {self.model!r}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise LLMError(f"Cannot reach Ollama at {self.host}. Start it with `ollama serve` "
                           f"and pull the model with `ollama pull {self.model}`.") from e
        text = data.get("message", {}).get("content", "")
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError(f"Ollama model {self.model!r} returned non-JSON output.") from e


PROVIDERS = {"mock": MockLLM, "ollama": OllamaLLM, "anthropic": AnthropicLLM, "gemini": GeminiLLM}


def get_llm(provider: str | None = None) -> LLM:
    name = (provider or os.getenv("LLM_PROVIDER") or "mock").lower()
    if name not in PROVIDERS:
        raise LLMError(f"Unknown LLM_PROVIDER={name!r}; use one of {sorted(PROVIDERS)}.")
    return PROVIDERS[name]()
