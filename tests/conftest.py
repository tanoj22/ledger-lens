import pytest

import llm.live_common as common


@pytest.fixture(autouse=True)
def _no_real_secrets(monkeypatch):
    """Tests never read .streamlit/secrets.toml, so a real key on this machine
    cannot reach a test, a log or a fake server."""
    monkeypatch.setattr(common, "_secret", lambda name: None)
