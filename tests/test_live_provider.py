"""Live mode without the network: a local fake API server stands in for Anthropic.

Covers: missing key, bad key, unreachable service, timeout, the daily cap,
the session cap, samples never calling the API, and the key never showing up
in logs, errors, the report or the UI.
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
from core.pipeline import run

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
SAMPLE = ROOT / "samples" / "invoice_wrong_line.pdf"
FAKE_KEY = "sk-ant-test-DO-NOT-LEAK-0123456789abcdef"


class FakeAPI:
    """Counts requests. behavior: "401" or "sleep"."""

    def __init__(self, behavior: str):
        self.behavior, self.hits, self.keys = behavior, 0, []
        api = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                api.hits += 1
                api.keys.append(self.headers.get("x-api-key") or self.headers.get("authorization") or "")
                self.rfile.read(int(self.headers.get("content-length") or 0))
                if api.behavior == "sleep":
                    time.sleep(2)
                body = json.dumps({"type": "error", "error": {
                    "type": "authentication_error", "message": "invalid x-api-key"}}).encode()
                try:
                    self.send_response(401)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:  # client already gave up (timeout test)
                    pass

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def live(monkeypatch):
    """Live mode with the fake key, a fresh daily cap, and no real secrets."""
    monkeypatch.setenv("REVIEWBOARD_LLM_MODE", "live")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(ap, "_key", lambda: FAKE_KEY)
    monkeypatch.setattr(ap, "DAILY_CAP", ap.DailyCap(200))
    servers = []

    def start(behavior="401"):
        s = FakeAPI(behavior)
        servers.append(s)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", s.url)
        return s
    yield start
    for s in servers:
        s.close()


def _assert_no_key(*texts):
    for t in texts:
        assert FAKE_KEY not in t
        assert FAKE_KEY[-16:] not in t


def test_missing_key_falls_back_to_rules(monkeypatch, caplog):
    monkeypatch.setenv("REVIEWBOARD_LLM_MODE", "live")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(ap, "_key", lambda: None)
    with caplog.at_level(logging.DEBUG):
        r = run(SAMPLE.read_bytes(), mode="live")
    assert r.status == "ok" and r.mode == "degraded"
    assert sum(d.verdict == "rejected" for d in r.verdicts) == 1
    assert any("rules only" in w for w in r.warnings)


def test_bad_key_falls_back_once_and_never_leaks(live, caplog):
    api = live("401")
    with caplog.at_level(logging.DEBUG):
        r = run(SAMPLE.read_bytes(), mode="live")
    assert r.status == "ok" and r.mode == "degraded"
    assert len(api.keys) == 1 and FAKE_KEY in api.keys[0]  # sent once; no retry on a bad key
    assert any("refused the key" in w for w in r.warnings)
    _assert_no_key(caplog.text, r.model_dump_json(), repr(ap.AnthropicProvider()))


def test_unreachable_service_retries_once(live, monkeypatch, caplog):
    live()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")  # nothing listens
    cap = ap.DAILY_CAP
    with caplog.at_level(logging.DEBUG):
        r = run(SAMPLE.read_bytes(), mode="live")
    assert r.mode == "degraded" and r.status == "ok"
    assert cap.remaining() == 198            # first try + one retry
    assert any("could not be reached" in w for w in r.warnings)
    _assert_no_key(caplog.text, r.model_dump_json())


def test_timeout_retries_once_then_falls_back(live, monkeypatch):
    api = live("sleep")
    monkeypatch.setattr(ap, "TIMEOUT_S", 0.3)
    r = run(SAMPLE.read_bytes(), mode="live")
    assert r.mode == "degraded"
    assert api.hits == 2
    assert any("timed out" in w for w in r.warnings)


def test_daily_cap_blocks_calls(live, monkeypatch):
    api = live("401")
    monkeypatch.setattr(ap, "DAILY_CAP", ap.DailyCap(0))
    r = run(SAMPLE.read_bytes(), mode="live")
    assert r.mode == "degraded" and api.hits == 0
    assert any(ap.CAP_MESSAGE in w for w in r.warnings)


def test_daily_cap_counts_and_resets_at_midnight():
    cap = ap.DailyCap(2)
    assert cap.take() and cap.take() and not cap.take()
    assert cap.remaining() == 0
    cap._day = dt.date.today() - dt.timedelta(days=1)
    assert cap.remaining() == 2 and cap.take()


def test_secrets_file_is_gitignored():
    out = subprocess.run(["git", "check-ignore", ".streamlit/secrets.toml"], cwd=ROOT,
                         capture_output=True, text=True)
    assert out.returncode == 0, ".streamlit/secrets.toml must be in .gitignore"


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


def test_ui_samples_never_call_the_api(live):
    api = live("401")
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.button(key="sample_invoice_wrong_line.pdf").click().run()
    assert api.hits == 0 and not at.exception
    assert at.session_state.live_runs == 0


def test_ui_daily_cap_reached_runs_rules_with_note(live, monkeypatch):
    api = live("401")
    monkeypatch.setattr(ap, "DAILY_CAP", ap.DailyCap(0))
    at = _upload(AppTest.from_file(APP, default_timeout=30).run(), SAMPLE)
    assert api.hits == 0 and not at.exception
    assert at.session_state.result["report"].mode == "degraded"
    assert ap.CAP_MESSAGE in [i.value for i in at.info]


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


def test_default_model_is_sonnet(monkeypatch):
    monkeypatch.delenv("REVIEWBOARD_MODEL", raising=False)
    assert ap.model_name() == "claude-sonnet-5-5"
    monkeypatch.setenv("REVIEWBOARD_MODEL", "claude-haiku-5-5")
    assert ap.model_name() == "claude-haiku-5-5"
