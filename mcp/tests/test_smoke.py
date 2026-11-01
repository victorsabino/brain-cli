"""Security check: http transport must refuse weak/missing tokens and reject wrong ones."""
import asyncio

import pytest

from brain_mcp import server


def test_verifier_and_startup_guards(monkeypatch):
    good = "k" * 40
    v = server._ConstantTimeVerifier(good)
    assert asyncio.run(v.verify_token(good)) is not None
    assert asyncio.run(v.verify_token("k" * 39 + "x")) is None

    monkeypatch.setattr(server.adapter, "_load_brain", lambda *_: None)
    monkeypatch.setattr(server.adapter, "ensure_db", lambda: None)
    monkeypatch.setenv("BRAIN_MCP_TRANSPORT", "http")
    monkeypatch.delenv("BRAIN_MCP_ALLOW_REMOTE", raising=False)
    monkeypatch.delenv("BRAIN_MCP_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        server.main()  # no token
    monkeypatch.setenv("BRAIN_MCP_TOKEN", "short")
    with pytest.raises(SystemExit):
        server.main()  # too short
    monkeypatch.setenv("BRAIN_MCP_TOKEN", good)
    monkeypatch.setenv("BRAIN_MCP_HOST", "0.0.0.0")
    with pytest.raises(SystemExit):
        server.main()  # non-loopback without opt-in
