"""Tests for multi-provider API key & OAuth subscription authentication."""

from __future__ import annotations

import os
import stat

from freethinker.harness.auth import (
    PROVIDER_PRESETS,
    CredentialStore,
    build_authorization_url,
    generate_pkce_pair,
    resolve_credentials,
)
from freethinker.harness.providers import AnthropicProvider, OpenAICompatibleProvider, create_provider


def test_credential_store_permissions_and_crud(tmp_path):
    cred_path = tmp_path / "creds" / "credentials.json"
    store = CredentialStore(path=cred_path)

    store.set_api_key("grok", "xai-test-key-123")
    assert cred_path.exists()
    mode = stat.S_IMODE(os.stat(cred_path).st_mode)
    assert mode == 0o600

    entry = store.get("grok")
    assert entry is not None
    assert entry["access_token"] == "xai-test-key-123"
    assert entry["auth_type"] == "api_key"

    store.set_oauth_tokens(
        provider="claude",
        access_token="oauth-access-abc",
        refresh_token="oauth-refresh-xyz",
        expires_in=3600,
    )
    assert store.get("claude")["auth_type"] == "oauth"

    assert store.delete("grok") is True
    assert store.get("grok") is None


def test_pkce_generation_and_auth_url():
    verifier, challenge = generate_pkce_pair()
    assert len(verifier) >= 43
    assert "=" not in challenge
    url = build_authorization_url(
        auth_url="https://auth.example.com/authorize",
        client_id="client_123",
        redirect_uri="http://127.0.0.1:8765/callback",
        scope="openid profile",
        state="state_abc",
        code_challenge=challenge,
    )
    assert "code_challenge_method=S256" in url
    assert "client_id=client_123" in url
    assert "state=state_abc" in url


def test_resolve_credentials_priority(tmp_path, monkeypatch):
    store = CredentialStore(path=tmp_path / "credentials.json")
    monkeypatch.setenv("XAI_API_KEY", "env-grok-key")

    # Env var fallback
    key, url = resolve_credentials("grok", store=store)
    assert key == "env-grok-key"
    assert url == "https://api.x.ai/v1"

    # Stored key overrides env var
    store.set_api_key("grok", "stored-grok-key")
    key, _ = resolve_credentials("grok", store=store)
    assert key == "stored-grok-key"

    # Explicit arg overrides stored key
    key, _ = resolve_credentials("grok", explicit_api_key="explicit-key", store=store)
    assert key == "explicit-key"


def test_create_provider_supports_all_presets():
    for name in PROVIDER_PRESETS:
        drv = create_provider(name, api_key="test-key")
        if name == "mock":
            continue
        preset = PROVIDER_PRESETS[name]
        if preset.kind == "anthropic":
            assert isinstance(drv, AnthropicProvider)
        else:
            assert isinstance(drv, OpenAICompatibleProvider)
