"""Live provider for any OpenAI-compatible chat API (Groq, Gemini, OpenRouter, ...).

Settings (environment first, then Streamlit secrets):
  REVIEWBOARD_BASE_URL   e.g. https://api.groq.com/openai/v1
  REVIEWBOARD_API_KEY    never logged, shown or put in an error
  REVIEWBOARD_MODEL      required: there is no sensible default across services
  REVIEWBOARD_JSON_MODE  json_object (default) | json_schema | off, for services
                         that support only some of these
  REVIEWBOARD_MAX_TOKENS optional output limit; unset uses the service default
  REVIEWBOARD_REASONING_EFFORT optional low | medium | high, for reasoning models
                         such as gpt-oss; "low" spends fewer tokens per call

Rules:
  - 45 s timeout per call; the SDK does not retry (max_retries=0), and
    call_validated retries once, then the caller falls back to the rules.
  - A refused key, or a request the service rejects as malformed (wrong model
    name, unsupported option), is not retried: a retry cannot fix it.
  - Every reply is parsed as JSON and validated against the Pydantic schema;
    a failure is a fallback trigger.
  - Every call counts against the process-wide daily cap.
Errors are reported by status code or exception type name only.
"""
import json
import logging
import re
import time

from pydantic import BaseModel

from llm import live_common as common
from llm.base import LLMError, LLMFatalError
from llm.live_common import CAP_MESSAGE, SYSTEM, DailyCap

log = logging.getLogger(__name__)

JSON_MODES = ("json_object", "json_schema", "off")
# Status codes a retry cannot fix: malformed request, wrong model or URL.
FATAL_STATUS = {400, 404, 405, 422}
# Error codes that come with a 400 but are worth one retry: the model's output
# failed the service's own JSON check (Groq), which a second sample may pass.
RETRYABLE_CODES = {"json_validate_failed"}
MAX_RETRY_AFTER_S = 10.0


def _error_code(e) -> str:
    """The service's short error code, e.g. "json_validate_failed". Only a
    plain identifier is returned, never free text from the response."""
    try:
        body = e.body if isinstance(e.body, dict) else {}
        err = body.get("error", body)
        code = err.get("code") or err.get("type") if isinstance(err, dict) else None
    except Exception:
        return ""
    return code if isinstance(code, str) and re.fullmatch(r"[a-z0-9_]{1,40}", code) else ""


def _wait_retry_after(e) -> None:
    """On a rate limit, wait the service's retry-after (if short) so the one
    retry has a chance."""
    try:
        wait = float(e.response.headers.get("retry-after", ""))
    except (AttributeError, TypeError, ValueError):
        return
    if 0 < wait <= MAX_RETRY_AFTER_S:
        time.sleep(wait)


def _key() -> str | None:
    return common.setting("REVIEWBOARD_API_KEY")


def model_name() -> str | None:
    return common.setting("REVIEWBOARD_MODEL")


def _json_mode() -> str:
    mode = (common.setting("REVIEWBOARD_JSON_MODE") or "json_object").lower()
    return mode if mode in JSON_MODES else "json_object"


def _max_tokens() -> int | None:
    raw = common.setting("REVIEWBOARD_MAX_TOKENS")
    return int(raw) if raw and raw.isdigit() and int(raw) > 0 else None


def _reasoning_effort() -> str | None:
    effort = (common.setting("REVIEWBOARD_REASONING_EFFORT") or "").lower()
    return effort if effort in ("low", "medium", "high") else None


def system_prompt(schema: type[BaseModel]) -> str:
    """The shared system prompt plus the JSON schema the reply must match
    (OpenAI-compatible services do not all enforce a schema themselves)."""
    return (SYSTEM + "\n\nReply with one JSON object that matches this JSON schema, and "
            "nothing else:\n" + json.dumps(schema.model_json_schema(), separators=(",", ":")))


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def parse_reply(text: str) -> object:
    """JSON from a chat reply: tolerates a ```json fence, a <think> block
    (some open models emit one) and a list holding just the one object (Gemini
    does this at times). Raises LLMError if no JSON object is found."""
    t = _THINK.sub("", text or "").strip()
    m = _FENCE.match(t)
    if m:
        t = m.group(1)
    try:
        data = json.loads(t)
        if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
            return data[0]
        return data
    except ValueError:
        pass
    start, end = t.find("{"), t.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(t[start:end + 1])
        except ValueError:
            pass
    raise LLMError("The AI reply was not valid JSON.")


class OpenAICompatProvider:
    name = "live"
    retries = 1

    def __init__(self, cap: DailyCap | None = None):
        key, base_url, model = _key(), common.setting("REVIEWBOARD_BASE_URL"), model_name()
        if not key:
            raise LLMError("No API key is set for live mode.")
        if not base_url:
            raise LLMError("No base URL is set for live mode (REVIEWBOARD_BASE_URL).")
        if not model:
            raise LLMError("No model is set for live mode (REVIEWBOARD_MODEL).")
        import openai
        self._client = openai.OpenAI(api_key=key, base_url=base_url,
                                     timeout=common.TIMEOUT_S, max_retries=0)
        self.model = model
        self.cap = cap
        self.json_mode = _json_mode()
        self.max_tokens = _max_tokens()
        self.reasoning_effort = _reasoning_effort()

    def __repr__(self) -> str:  # never show the client or key
        return f"OpenAICompatProvider(model={self.model!r})"

    def _request(self, kind: str, prompt: str, schema: type[BaseModel]) -> dict:
        req: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt(schema)},
                         {"role": "user", "content": prompt}],
            "temperature": 0,
        }
        if self.json_mode == "json_object":
            req["response_format"] = {"type": "json_object"}
        elif self.json_mode == "json_schema":
            req["response_format"] = {"type": "json_schema", "json_schema": {
                "name": kind, "schema": schema.model_json_schema()}}
        if self.max_tokens:
            req["max_tokens"] = self.max_tokens
        if self.reasoning_effort:
            req["reasoning_effort"] = self.reasoning_effort
        return req

    def complete_json(self, kind: str, prompt: str, schema: type[BaseModel]) -> BaseModel:
        import openai
        if not (self.cap.take() if self.cap else common.take_call()):
            raise LLMFatalError(CAP_MESSAGE)
        try:
            resp = self._client.chat.completions.create(**self._request(kind, prompt, schema))
        except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
            raise LLMFatalError(f"The AI service refused the key ({type(e).__name__}).") from None
        except openai.APITimeoutError:  # before APIConnectionError: it is a subclass
            raise LLMError("The AI call timed out.") from None
        except openai.APIConnectionError as e:
            raise LLMError(f"The AI service could not be reached ({type(e).__name__}).") from None
        except openai.APIStatusError as e:
            code = _error_code(e)
            label = f"{e.status_code}{', ' + code if code else ''}"
            if code in RETRYABLE_CODES:  # the model's own output failed the service's JSON check
                raise LLMError(f"The AI reply was not valid JSON ({label}).") from None
            if e.status_code in FATAL_STATUS:
                raise LLMFatalError(f"The AI service rejected the request ({label}). "
                                    f"Check the model name and base URL.") from None
            if e.status_code == 429:
                _wait_retry_after(e)
            raise LLMError(f"The AI service returned an error ({label}).") from None
        except Exception as e:  # malformed response body and the like
            raise LLMError(f"The AI call failed ({type(e).__name__}).") from None
        choice = resp.choices[0] if getattr(resp, "choices", None) else None
        if choice is None:
            raise LLMError("The AI response was empty.")
        if choice.finish_reason == "length":
            raise LLMError("The AI response was cut off.")
        if choice.finish_reason == "content_filter":
            raise LLMError("The AI declined this request.")
        text = choice.message.content if choice.message else None
        if not text:
            raise LLMError("The AI response was empty.")
        # A schema failure raises ValidationError: call_validated retries, then falls back.
        return schema.model_validate(parse_reply(text))
