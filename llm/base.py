"""Provider interface, mode selection, and the one safe way to call a provider.

Modes (env REVIEWBOARD_LLM_MODE): "live" | "mock". Default "mock".
Live provider (env REVIEWBOARD_PROVIDER): "openai_compat" (default) | "anthropic".
"degraded" is not a setting: it is what a run becomes when the provider fails
and the heuristic takes over. The UI shows it as "Degraded (no AI, rules only)".
"""
import logging
from typing import Protocol

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

MODES = ("live", "mock")
PROVIDERS = ("openai_compat", "anthropic")


class LLMError(RuntimeError):
    """Provider unavailable, missing recording, timeout, refusal, or bad output."""


class LLMFatalError(LLMError):
    """A failure a retry cannot fix (bad key, daily cap reached). No retry."""


class LLMProvider(Protocol):
    name: str      # "live" or "mock", used as the run's mode when the call succeeds
    retries: int   # extra attempts after a failure (live: 1, mock: 0)

    def complete_json(self, kind: str, prompt: str, schema: type[BaseModel]) -> BaseModel: ...


def get_mode() -> str:
    from llm.live_common import setting
    mode = (setting("REVIEWBOARD_LLM_MODE") or "mock").lower()
    return mode if mode in MODES else "mock"


def provider_kind() -> str:
    from llm.live_common import setting
    kind = (setting("REVIEWBOARD_PROVIDER") or "openai_compat").lower()
    return kind if kind in PROVIDERS else "openai_compat"


def make_live_provider() -> LLMProvider:
    """The selected live provider. Raises LLMError when it is not configured."""
    if provider_kind() == "anthropic":
        from llm.anthropic_provider import AnthropicProvider
        return AnthropicProvider()
    from llm.openai_compat_provider import OpenAICompatProvider
    return OpenAICompatProvider()


def get_provider(doc_hash: str, mode: str | None = None) -> LLMProvider | None:
    """Provider for one document, or None when none can be built (then the
    caller runs the heuristic). Never raises."""
    mode = mode or get_mode()
    try:
        if mode == "live":
            return make_live_provider()
        from llm.mock_provider import MockProvider
        return MockProvider(doc_hash)
    except LLMError as e:  # our own messages never contain the key
        log.warning("no provider for mode %s: %s", mode, e)
        return None
    except Exception as e:  # missing module, bad config: type name only
        log.warning("no provider for mode %s (%s)", mode, type(e).__name__)
        return None


def call_validated(provider: LLMProvider | None, kind: str, prompt: str,
                   schema: type[BaseModel]) -> tuple[BaseModel | None, str]:
    """Call the provider and validate against schema. Retries per provider.

    Returns (result, "") or (None, reason). A timeout, error, invalid JSON or
    schema failure is a fallback trigger, never an exception to the user.
    """
    if provider is None:
        return None, "No AI provider is available."
    reason = ""
    for _ in range(1 + max(0, getattr(provider, "retries", 0))):
        try:
            out = provider.complete_json(kind, prompt, schema)
            if not isinstance(out, schema):
                out = schema.model_validate(out)
            return out, ""
        except ValidationError as e:
            reason = f"The AI response did not match the expected format ({e.error_count()} errors)."
        except LLMFatalError as e:
            reason = str(e)
            log.warning("%s call failed: %s", kind, reason)
            break
        except LLMError as e:
            reason = str(e)
        except Exception as e:  # SDK errors, timeouts, anything else
            reason = f"The AI call failed ({type(e).__name__})."
        log.warning("%s call failed: %s", kind, reason)
    return None, reason
