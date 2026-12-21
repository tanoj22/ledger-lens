"""Live provider: Anthropic Messages API with structured output.

- Model from env REVIEWBOARD_MODEL (default claude-sonnet-5-5).
- Key ANTHROPIC_API_KEY from the environment or Streamlit secrets.
- 45 s timeout per call. The SDK does not retry (max_retries=0); call_validated
  retries once, as the spec asks, then the caller falls back to the heuristic.
- The process-wide daily cap (llm/live_common.py) counts every call, shared
  with the other live provider.

The key is never put in a message, log line, exception or report. Failures are
reported by exception type name only.
"""
import logging
import os

from pydantic import BaseModel

from llm import live_common as common
from llm.base import LLMError, LLMFatalError
from llm.live_common import CAP_MESSAGE, SYSTEM, DailyCap  # noqa: F401 (re-exported)

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 16000


def _key() -> str | None:
    return common.setting("ANTHROPIC_API_KEY")


def model_name() -> str:
    return (os.getenv("REVIEWBOARD_MODEL") or DEFAULT_MODEL).strip()


class AnthropicProvider:
    name = "live"
    retries = 1

    def __init__(self, cap: DailyCap | None = None, api_key: str | None = None):
        key = api_key or _key()
        if not key:
            raise LLMError("No API key is set for live mode.")
        import anthropic
        self._client = anthropic.Anthropic(api_key=key, timeout=common.TIMEOUT_S, max_retries=0)
        self.model = model_name()
        self.cap = cap

    def __repr__(self) -> str:  # never show the client or key
        return f"AnthropicProvider(model={self.model!r})"

    def complete_json(self, kind: str, prompt: str, schema: type[BaseModel]) -> BaseModel:
        import anthropic
        if not (self.cap.take() if self.cap else common.take_call()):
            raise LLMFatalError(CAP_MESSAGE)
        try:
            resp = self._client.messages.parse(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM,
                messages=[{"role": "user", "content": prompt}],
                output_format=schema,
            )
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise LLMFatalError(f"The AI service refused the key ({type(e).__name__}).") from None
        except anthropic.APITimeoutError:
            raise LLMError("The AI call timed out.") from None
        except anthropic.APIConnectionError as e:
            raise LLMError(f"The AI service could not be reached ({type(e).__name__}).") from None
        except anthropic.APIStatusError as e:
            raise LLMError(f"The AI service returned an error ({e.status_code}).") from None
        except Exception as e:  # schema or parsing problems inside the SDK
            raise LLMError(f"The AI call failed ({type(e).__name__}).") from None
        if resp.stop_reason == "refusal":
            raise LLMError("The AI declined this request.")
        if resp.stop_reason == "max_tokens":
            raise LLMError("The AI response was cut off.")
        out = resp.parsed_output
        if out is None:
            raise LLMError("The AI response was empty.")
        return out
