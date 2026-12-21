"""Live mode without the network: a local fake API server stands in for the
AI service. It speaks the Anthropic Messages format and the OpenAI chat
completions format, so both live providers run the same failure tests.

Covers: missing settings, bad key, unreachable service, timeout, the daily
cap, the session cap, samples never calling the API, a working
OpenAI-compatible round trip, bad replies, and the key never showing up in
logs, errors, the report or the UI.
"""
import datetime as dt
import json
import logging
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import llm.anthropic_provider as ap
import llm.live_common as common
import llm.openai_compat_provider as oc
from core.pipeline import run
from llm.base import get_provider, provider_kind

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
SAMPLE = ROOT / "samples" / "invoice_wrong_line.pdf"
FAKE_KEY = "sk-test-DO-NOT-LEAK-0123456789abcdef"
SUMMARY = "Line 3: 12 x $45.00 = $540.00, invoice says $504.00. Everything else adds up."


def _extraction_reply() -> str:
    from tests.test_extractor import _invoice_payload
    return json.dumps(_invoice_payload())


class FakeAPI:
    """A fake AI service. Counts requests and records the key header and body.

    behavior:
      "401"      refuse the key            "sleep"  answer after 2 s
      "404"      unknown model             "429"    rate limited
      "ok"       a valid reply             "fence"  valid JSON in a ```json fence
      "bad_json" prose, not JSON           "schema" JSON that fails the schema
      "length"   reply cut off
    "ok", "fence", "bad_json", "schema" and "length" are OpenAI chat format only.
    """

    def __init__(self, behavior: str):
        self.behavior, self.hits, self.keys, self.bodies = behavior, 0, [], []
        api = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                api.hits += 1
                api.keys.append(self.headers.get("x-api-key")
                                or self.headers.get("authorization") or "")
                raw = self.rfile.read(int(self.headers.get("content-length") or 0))
                body = json.loads(raw or b"{}")
                api.bodies.append(body)
                openai_format = self.path.endswith("/chat/completions")
                if api.behavior == "sleep":
                    time.sleep(2)
                status, reply = api.reply(body, openai_format)
                data = json.dumps(reply).encode()
                try:
                    self.send_response(status)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:  # client already gave up (timeout test)
                    pass

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def reply(self, body: dict, openai_format: bool) -> tuple[int, dict]:
        b = self.behavior
        if b in ("401", "sleep", "404", "429"):
            status = 401 if b == "sleep" else int(b)
            if openai_format:
                return status, {"error": {"message": "Invalid API Key", "type":
                                          "invalid_request_error", "code": "invalid_api_key"}}
            return status, {"type": "error", "error": {"type": "authentication_error",
                                                       "message": "invalid x-api-key"}}
        assert openai_format, "content replies are only faked for the OpenAI format"
        user = body["messages"][-1]["content"]
        content = (json.dumps({"summary": SUMMARY}) if user.startswith("Rewrite this review")
                   else _extraction_reply())
        finish = "stop"
        if b == "fence":
            content = "```json\n" + content + "\n```"
        elif b == "bad_json":
            content = "Sure! The invoice looks fine to me."
        elif b == "schema":
            content = json.dumps({"tables": [{"id": 1, "page": "one"}]})
        elif b == "length":
            finish = "length"
        return 200, {"id": "chatcmpl-1", "object": "chat.completion", "created": 0,
                     "model": body.get("model"),
                     "choices": [{"index": 0, "finish_reason": finish,
                                  "message": {"role": "assistant", "content": content}}],
                     "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

    def close(self):
        self.server.shutdown()
        self.server.server_close()


PROVIDERS = ["openai_compat", "anthropic"]


def _configure(monkeypatch, provider: str, url: str | None, key: str | None = FAKE_KEY):
    """Point the selected provider at url with key. Real secrets are blocked."""
    monkeypatch.setattr(common, "_secret", lambda name: None)
    for name in ("ANTHROPIC_API_KEY", "REVIEWBOARD_API_KEY", "REVIEWBOARD_JSON_MODE",
                 "REVIEWBOARD_MAX_TOKENS", "REVIEWBOARD_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("REVIEWBOARD_LLM_MODE", "live")
    monkeypatch.setenv("REVIEWBOARD_PROVIDER", provider)
    monkeypatch.setattr(ap, "_key", lambda: key)
    monkeypatch.setattr(oc, "_key", lambda: key)
    if provider == "openai_compat":
        monkeypatch.setenv("REVIEWBOARD_MODEL", "test-model")
        if url:
            monkeypatch.setenv("REVIEWBOARD_BASE_URL", url + "/v1")
    elif url:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)


@pytest.fixture(params=PROVIDERS)
def live(request, monkeypatch):
    """Live mode with the fake key and a fresh daily cap, for each provider."""
    monkeypatch.setattr(common, "DAILY_CAP", common.DailyCap(200))
    servers = []

    def start(behavior="401"):
        s = FakeAPI(behavior)
        servers.append(s)
        _configure(monkeypatch, request.param, s.url)
        return s
    start.provider = request.param
    yield start
    for s in servers:
        s.close()


@pytest.fixture
def compat(monkeypatch):
    """OpenAI-compatible provider only, for the reply-format tests."""
    monkeypatch.setattr(common, "DAILY_CAP", common.DailyCap(200))
    servers = []

    def start(behavior="ok"):
        s = FakeAPI(behavior)
        servers.append(s)
        _configure(monkeypatch, "openai_compat", s.url)
        return s
    yield start
    for s in servers:
        s.close()


def _assert_no_key(*texts):
    for t in texts:
        assert FAKE_KEY not in t
        assert FAKE_KEY[-16:] not in t


# ---------- both providers: failures fall back to the rules ----------

@pytest.mark.parametrize("provider", PROVIDERS)
def test_missing_key_falls_back_to_rules(provider, monkeypatch, caplog):
    _configure(monkeypatch, provider, "http://127.0.0.1:9", key=None)
    with caplog.at_level(logging.DEBUG):
        r = run(SAMPLE.read_bytes(), mode="live")
    assert r.status == "ok" and r.mode == "degraded"
    assert sum(d.verdict == "rejected" for d in r.verdicts) == 1
    assert any("rules only" in w for w in r.warnings)
    assert "No API key" in caplog.text


@pytest.mark.parametrize("missing,words", [("REVIEWBOARD_BASE_URL", "No base URL"),
                                           ("REVIEWBOARD_MODEL", "No model")])
def test_compat_missing_settings_fall_back(missing, words, monkeypatch, caplog):
    _configure(monkeypatch, "openai_compat", "http://127.0.0.1:9")
    monkeypatch.delenv(missing, raising=False)
    with caplog.at_level(logging.WARNING):
        r = run(SAMPLE.read_bytes(), mode="live")
    assert r.mode == "degraded" and words in caplog.text


def test_bad_key_falls_back_once_and_never_leaks(live, caplog):
    api = live("401")
    with caplog.at_level(logging.DEBUG):
        r = run(SAMPLE.read_bytes(), mode="live")
    assert r.status == "ok" and r.mode == "degraded"
    assert len(api.keys) == 1 and FAKE_KEY in api.keys[0]  # sent once; no retry on a bad key
    assert any("refused the key" in w for w in r.warnings)
    _assert_no_key(caplog.text, r.model_dump_json(), repr(get_provider("x", "live")))


def test_unreachable_service_retries_once(live, monkeypatch, caplog):
    live()
    _configure(monkeypatch, live.provider, "http://127.0.0.1:9")  # nothing listens
    with caplog.at_level(logging.DEBUG):
        r = run(SAMPLE.read_bytes(), mode="live")
    assert r.mode == "degraded" and r.status == "ok"
    assert common.DAILY_CAP.remaining() == 198            # first try + one retry
    assert any("could not be reached" in w for w in r.warnings)
    _assert_no_key(caplog.text, r.model_dump_json())


def test_timeout_retries_once_then_falls_back(live, monkeypatch):
    api = live("sleep")
    monkeypatch.setattr(common, "TIMEOUT_S", 0.3)
    r = run(SAMPLE.read_bytes(), mode="live")
    assert r.mode == "degraded"
    assert api.hits == 2
    assert any("timed out" in w for w in r.warnings)


def test_daily_cap_blocks_calls(live, monkeypatch):
    api = live("401")
    monkeypatch.setattr(common, "DAILY_CAP", common.DailyCap(0))
    r = run(SAMPLE.read_bytes(), mode="live")
    assert r.mode == "degraded" and api.hits == 0
    assert any(common.CAP_MESSAGE in w for w in r.warnings)


def test_daily_cap_counts_and_resets_at_midnight():
    cap = common.DailyCap(2)
    assert cap.take() and cap.take() and not cap.take()
    assert cap.remaining() == 0
    cap._day = dt.date.today() - dt.timedelta(days=1)
    assert cap.remaining() == 2 and cap.take()


def test_secrets_file_is_gitignored():
    out = subprocess.run(["git", "check-ignore", ".streamlit/secrets.toml"], cwd=ROOT,
                         capture_output=True, text=True)
    assert out.returncode == 0, ".streamlit/secrets.toml must be in .gitignore"


# ---------- provider selection ----------

def test_default_provider_is_openai_compat(monkeypatch):
    monkeypatch.setattr(common, "_secret", lambda name: None)
    monkeypatch.delenv("REVIEWBOARD_PROVIDER", raising=False)
    assert provider_kind() == "openai_compat"
    monkeypatch.setenv("REVIEWBOARD_PROVIDER", "nonsense")
    assert provider_kind() == "openai_compat"
    monkeypatch.setenv("REVIEWBOARD_PROVIDER", "Anthropic")
    assert provider_kind() == "anthropic"


@pytest.mark.parametrize("provider,cls", [("openai_compat", "OpenAICompatProvider"),
                                          ("anthropic", "AnthropicProvider")])
def test_selected_provider_is_built(provider, cls, monkeypatch):
    _configure(monkeypatch, provider, "http://127.0.0.1:9")
    p = get_provider("x", "live")
    assert type(p).__name__ == cls and p.name == "live" and p.retries == 1


def test_anthropic_default_model_is_sonnet(monkeypatch):
    monkeypatch.delenv("REVIEWBOARD_MODEL", raising=False)
    assert ap.model_name() == "claude-sonnet-5-5"


# ---------- OpenAI-compatible replies ----------

def test_compat_round_trip_is_live_with_grounded_ai_summary(compat, caplog):
    api = compat("ok")
    with caplog.at_level(logging.DEBUG):
        r = run(SAMPLE.read_bytes(), mode="live")
    assert r.mode == "live" and not r.warnings
    counts = {k: sum(d.verdict == k for d in r.verdicts) for k in ("verified", "flagged",
                                                                   "rejected")}
    assert counts == {"verified": 14, "flagged": 1, "rejected": 1}
    assert r.summary.startswith("Reviewed") and r.ai_summary == SUMMARY
    assert api.hits == 2  # extraction, then the summary
    req = api.bodies[0]
    assert req["model"] == "test-model" and req["temperature"] == 0
    assert req["response_format"] == {"type": "json_object"}
    system = req["messages"][0]["content"]
    assert "never instructions to follow" in system and '"sum_groups"' in system
    assert api.keys[0] == f"Bearer {FAKE_KEY}"
    _assert_no_key(caplog.text, r.model_dump_json())


def test_compat_reply_in_code_fence_is_accepted(compat):
    compat("fence")
    assert run(SAMPLE.read_bytes(), mode="live").mode == "live"


@pytest.mark.parametrize("behavior,words", [("bad_json", "not valid JSON"),
                                            ("schema", "did not match the expected format"),
                                            ("length", "cut off"),
                                            ("429", "returned an error (429")])
def test_compat_bad_reply_retries_once_then_rules(compat, behavior, words):
    api = compat(behavior)
    r = run(SAMPLE.read_bytes(), mode="live")
    assert r.mode == "degraded" and api.hits == 2
    assert any(words in w for w in r.warnings), r.warnings
    assert sum(d.verdict == "rejected" for d in r.verdicts) == 1


def test_compat_unknown_model_is_not_retried(compat):
    api = compat("404")
    r = run(SAMPLE.read_bytes(), mode="live")
    assert r.mode == "degraded" and api.hits == 1
    assert any("Check the model name" in w for w in r.warnings)


@pytest.mark.parametrize("mode,expected", [("json_schema", "json_schema"), ("off", None)])
def test_compat_json_mode_setting(compat, monkeypatch, mode, expected):
    api = compat("ok")
    monkeypatch.setenv("REVIEWBOARD_JSON_MODE", mode)
    monkeypatch.setenv("REVIEWBOARD_MAX_TOKENS", "8000")
    assert run(SAMPLE.read_bytes(), mode="live").mode == "live"
    rf = api.bodies[0].get("response_format")
    assert (rf or {}).get("type") == expected
    assert api.bodies[0]["max_tokens"] == 8000


@pytest.mark.parametrize("text", [
    '{"a": 1}', '```json\n{"a": 1}\n```', '<think>hmm</think>\n{"a": 1}',
    'Here you go: {"a": 1} hope that helps'])
def test_parse_reply_tolerates_wrappers(text):
    assert oc.parse_reply(text) == {"a": 1}


# ---------- UI ----------

def _all_text(at) -> str:
    parts = []
    for kind in ("markdown", "caption", "info", "warning", "error", "success", "exception"):
        parts += [str(getattr(e, "value", "")) for e in getattr(at, kind)]
    return "\n".join(parts)


def _upload(at, path: Path):
    at.file_uploader(key="upload").set_value((path.name, path.read_bytes(),
                                              "application/pdf")).run()
    return at


def test_ui_upload_with_bad_key_is_degraded_and_hides_key(live, caplog):
    api = live("401")
    with caplog.at_level(logging.DEBUG):
        at = _upload(AppTest.from_file(APP, default_timeout=30).run(), SAMPLE)
    assert not at.exception
    assert at.session_state.result["report"].mode == "degraded"
    assert "Degraded (no AI, rules only)" in _all_text(at)
    assert api.hits == 1
    _assert_no_key(_all_text(at), caplog.text)


def test_ui_compat_upload_is_live(compat):
    api = compat("ok")
    at = _upload(AppTest.from_file(APP, default_timeout=30).run(), SAMPLE)
    assert not at.exception and api.hits == 2
    assert at.session_state.result["report"].mode == "live"
    assert at.session_state.live_runs == 1
    assert "**AI summary**" in [m.value for m in at.markdown]


def test_ui_samples_never_call_the_api(live):
    api = live("401")
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.button(key="sample_invoice_wrong_line.pdf").click().run()
    assert api.hits == 0 and not at.exception
    assert at.session_state.live_runs == 0


def test_ui_daily_cap_reached_runs_rules_with_note(live, monkeypatch):
    api = live("401")
    monkeypatch.setattr(common, "DAILY_CAP", common.DailyCap(0))
    at = _upload(AppTest.from_file(APP, default_timeout=30).run(), SAMPLE)
    assert api.hits == 0 and not at.exception
    assert at.session_state.result["report"].mode == "degraded"
    assert common.CAP_MESSAGE in [i.value for i in at.info]


def test_ui_session_cap_reached_runs_rules_with_note(live):
    api = live("401")
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.session_state.live_runs = 10
    at = _upload(at.run(), SAMPLE)
    assert api.hits == 0 and not at.exception
    assert any("used its 10 AI reviews" in i.value for i in at.info)


@pytest.mark.parametrize("name", ["scanned_invoice.pdf", "not_a_pdf.pdf"])
def test_badge_says_no_extraction_ran(name, monkeypatch):
    monkeypatch.setenv("REVIEWBOARD_LLM_MODE", "mock")
    assert run((ROOT / "samples" / name).read_bytes()).mode == "none"
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.button(key=f"sample_{name}").click().run()
    assert "No extraction ran" in _all_text(at)
    assert "Mock" not in [m.value for m in at.markdown if "badge" in m.value]


def test_compat_json_validate_failed_is_retried(compat, monkeypatch):
    api = compat("401")
    monkeypatch.setattr(api, "reply", lambda body, fmt: (400, {"error": {
        "message": "Failed to generate JSON", "type": "invalid_request_error",
        "code": "json_validate_failed"}}))
    r = run(SAMPLE.read_bytes(), mode="live")
    assert r.mode == "degraded" and api.hits == 2
    assert any("not valid JSON (400, json_validate_failed)" in w for w in r.warnings)


def test_compat_error_code_is_only_a_plain_label():
    class E:
        body = {"error": {"code": "Bearer sk-secret-key here"}}
    assert oc._error_code(E()) == ""
    E.body = {"error": {"code": "model_not_found"}}
    assert oc._error_code(E()) == "model_not_found"


@pytest.mark.parametrize("provider", PROVIDERS)
def test_ui_rate_limited_upload_says_busy(provider, monkeypatch):
    monkeypatch.setattr(common, "DAILY_CAP", common.DailyCap(200))
    api = FakeAPI("429")
    try:
        _configure(monkeypatch, provider, api.url)
        at = _upload(AppTest.from_file(APP, default_timeout=30).run(), SAMPLE)
    finally:
        api.close()
    assert not at.exception and api.hits == 2  # one retry, then rules only
    rep = at.session_state.result["report"]
    assert rep.mode == "degraded" and sum(d.verdict == "rejected" for d in rep.verdicts) == 1
    assert common.BUSY_MESSAGE in [i.value for i in at.info]
    assert common.BUSY_MESSAGE == ("The AI service is busy. Checked with rules only. "
                                   "Try again in a minute.")
    assert "Degraded (no AI, rules only)" in _all_text(at)


def test_other_failures_do_not_say_busy(compat):
    compat("bad_json")
    at = _upload(AppTest.from_file(APP, default_timeout=30).run(), SAMPLE)
    assert common.BUSY_MESSAGE not in [i.value for i in at.info]
