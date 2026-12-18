"""Credential store, provider presets, and OAuth 2.0 PKCE / Device-Code flows."""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import secrets
import threading
import time
import urllib.parse
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

DEFAULT_CREDENTIALS_PATH = Path.home() / ".config" / "freethinker" / "credentials.json"
HF_PROVIDER_KEY = "huggingface"


@dataclass(frozen=True)
class ProviderPreset:
    """Configuration preset for an LLM API-key or OAuth-subscription provider."""

    name: str
    kind: str  # "openai_compat" | "anthropic" | "mock"
    base_url: str
    env_vars: tuple[str, ...]
    default_model: str
    supports_oauth: bool = False
    default_auth_url: str = ""
    default_token_url: str = ""
    default_device_auth_url: str = ""
    default_scope: str = "openid profile email offline_access"


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "openai": ProviderPreset(
        name="openai",
        kind="openai_compat",
        base_url="https://api.openai.com/v1",
        env_vars=("OPENAI_API_KEY",),
        default_model="gpt-4o-mini",
        supports_oauth=True,
    ),
    "codex": ProviderPreset(
        name="codex",
        kind="openai_compat",
        base_url="https://api.openai.com/v1",
        env_vars=("CODEX_API_KEY", "OPENAI_API_KEY"),
        default_model="gpt-5-codex",
        supports_oauth=True,
        default_auth_url="https://auth.openai.com/oauth/authorize",
        default_token_url="https://auth.openai.com/oauth/token",
        default_device_auth_url="https://auth.openai.com/oauth/device/code",
    ),
    "anthropic": ProviderPreset(
        name="anthropic",
        kind="anthropic",
        base_url="https://api.anthropic.com",
        env_vars=("ANTHROPIC_API_KEY",),
        default_model="claude-opus-5-5",
        supports_oauth=True,
    ),
    "claude": ProviderPreset(
        name="claude",
        kind="anthropic",
        base_url="https://api.anthropic.com",
        env_vars=("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"),
        default_model="claude-opus-5-5",
        supports_oauth=True,
        default_auth_url="https://claude.ai/oauth/authorize",
        default_token_url="https://console.anthropic.com/v1/oauth/token",
    ),
    "commandcode": ProviderPreset(
        name="commandcode",
        kind="openai_compat",
        base_url="https://api.commandcode.ai/v1",
        env_vars=("COMMANDCODE_API_KEY", "COMMANDCODE_TOKEN"),
        default_model="default",
        supports_oauth=True,
    ),
    "grok": ProviderPreset(
        name="grok",
        kind="openai_compat",
        base_url="https://api.x.ai/v1",
        env_vars=("XAI_API_KEY", "GROK_API_KEY"),
        default_model="grok-3-mini",
        supports_oauth=True,
        default_auth_url="https://accounts.x.ai/oauth/authorize",
        default_token_url="https://accounts.x.ai/oauth/token",
    ),
    "xai": ProviderPreset(
        name="xai",
        kind="openai_compat",
        base_url="https://api.x.ai/v1",
        env_vars=("XAI_API_KEY", "GROK_API_KEY"),
        default_model="grok-3-mini",
        supports_oauth=True,
    ),
    "gemini": ProviderPreset(
        name="gemini",
        kind="openai_compat",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        default_model="gemini-2.5-flash",
    ),
    "openrouter": ProviderPreset(
        name="openrouter",
        kind="openai_compat",
        base_url="https://openrouter.ai/api/v1",
        env_vars=("OPENROUTER_API_KEY",),
        default_model="openai/gpt-4o-mini",
    ),
    "groq": ProviderPreset(
        name="groq",
        kind="openai_compat",
        base_url="https://api.groq.com/openai/v1",
        env_vars=("GROQ_API_KEY",),
        default_model="llama-3.3-70b-versatile",
    ),
    "deepseek": ProviderPreset(
        name="deepseek",
        kind="openai_compat",
        base_url="https://api.deepseek.com/v1",
        env_vars=("DEEPSEEK_API_KEY",),
        default_model="deepseek-chat",
    ),
    "mistral": ProviderPreset(
        name="mistral",
        kind="openai_compat",
        base_url="https://api.mistral.ai/v1",
        env_vars=("MISTRAL_API_KEY",),
        default_model="mistral-small-latest",
    ),
    "together": ProviderPreset(
        name="together",
        kind="openai_compat",
        base_url="https://api.together.xyz/v1",
        env_vars=("TOGETHER_API_KEY",),
        default_model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
    ),
    "ollama": ProviderPreset(
        name="ollama",
        kind="openai_compat",
        base_url="http://localhost:11434/v1",
        env_vars=("OLLAMA_API_KEY",),
        default_model="qwen2.5:7b",
    ),
    "vllm": ProviderPreset(
        name="vllm",
        kind="openai_compat",
        base_url="http://localhost:8000/v1",
        env_vars=("VLLM_API_KEY",),
        default_model="default",
    ),
    "mock": ProviderPreset(
        name="mock",
        kind="mock",
        base_url="",
        env_vars=(),
        default_model="mock",
    ),
}


class CredentialStore:
    """Stores API keys and OAuth tokens in ~/.config/freethinker/credentials.json (0600)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or DEFAULT_CREDENTIALS_PATH

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self.path.parent, 0o700)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.chmod(self.path, 0o600)

    def set_api_key(self, provider: str, api_key: str, base_url: str | None = None) -> None:
        data = self._load()
        entry: dict[str, Any] = {"auth_type": "api_key", "access_token": api_key, "updated_at": int(time.time())}
        if base_url:
            entry["base_url"] = base_url
        data[provider.lower()] = entry
        self._save(data)

    def set_oauth_tokens(
        self,
        provider: str,
        access_token: str,
        refresh_token: str | None = None,
        expires_in: int | None = None,
        token_url: str | None = None,
        client_id: str | None = None,
        base_url: str | None = None,
    ) -> None:
        data = self._load()
        now = int(time.time())
        entry: dict[str, Any] = {
            "auth_type": "oauth",
            "access_token": access_token,
            "refresh_token": refresh_token,
            "expires_at": (now + int(expires_in)) if expires_in else None,
            "token_url": token_url,
            "client_id": client_id,
            "updated_at": now,
        }
        if base_url:
            entry["base_url"] = base_url
        data[provider.lower()] = entry
        self._save(data)

    def get(self, provider: str) -> dict[str, Any] | None:
        return self._load().get(provider.lower())

    def delete(self, provider: str) -> bool:
        data = self._load()
        key = provider.lower()
        if key not in data:
            return False
        del data[key]
        self._save(data)
        return True

    @property
    def settings_path(self) -> Path:
        return self.path.parent / "settings.json"

    def get_settings(self) -> dict[str, Any]:
        """Non-secret preferences (active driver provider/model) kept next to the credentials."""
        if not self.settings_path.exists():
            return {}
        try:
            return json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def update_settings(self, **values: Any) -> dict[str, Any]:
        data = self.get_settings()
        data.update(values)
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data

    def hf_token(self) -> str | None:
        """HuggingFace token from the store, then HF_TOKEN / HUGGING_FACE_HUB_TOKEN."""
        stored = self.get(HF_PROVIDER_KEY)
        if stored and stored.get("access_token"):
            return stored["access_token"]
        return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

    def status_summary(self) -> dict[str, Any]:
        data = self._load()
        summary: dict[str, Any] = {}
        for name, preset in PROVIDER_PRESETS.items():
            if name == "mock":
                continue
            stored = data.get(name)
            env_hit = next((ev for ev in preset.env_vars if os.environ.get(ev)), None)
            if stored:
                summary[name] = {
                    "configured": True,
                    "source": stored.get("auth_type", "stored"),
                    "expires_at": stored.get("expires_at"),
                }
            elif env_hit:
                summary[name] = {"configured": True, "source": f"env:{env_hit}", "expires_at": None}
            else:
                summary[name] = {"configured": False, "source": None, "expires_at": None}
        return summary


def generate_pkce_pair() -> tuple[str, str]:
    """Generate RFC 7636 (code_verifier, S256 code_challenge) pair."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_authorization_url(
    auth_url: str,
    client_id: str,
    redirect_uri: str,
    scope: str,
    state: str,
    code_challenge: str,
) -> str:
    """Build an OAuth 2.0 + PKCE authorization URL."""
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "scope": scope,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    sep = "&" if "?" in auth_url else "?"
    return f"{auth_url}{sep}{urllib.parse.urlencode(params)}"


def run_pkce_flow(
    provider: str,
    client_id: str,
    auth_url: str,
    token_url: str,
    scope: str = "openid profile email offline_access",
    port: int = 8765,
    timeout: float = 180.0,
    open_browser: bool = True,
    store: CredentialStore | None = None,
) -> dict[str, Any]:
    """Run an interactive OAuth 2.0 PKCE flow with a local 127.0.0.1 callback server."""
    verifier, challenge = generate_pkce_pair()
    state = secrets.token_urlsafe(24)
    redirect_uri = f"http://127.0.0.1:{port}/callback"
    url = build_authorization_url(auth_url, client_id, redirect_uri, scope, state, challenge)

    result_box: dict[str, str] = {}
    done_event = threading.Event()

    class _CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if "error" in qs:
                result_box["error"] = qs["error"][0]
            elif "code" in qs:
                result_box["code"] = qs["code"][0]
                result_box["state"] = qs.get("state", [""])[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(
                b"<html><body><h3>Freethinker authentication complete. You may close this tab.</h3></body></html>"
            )
            done_event.set()

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", port), _CallbackHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        if open_browser:
            webbrowser.open(url)
        if not done_event.wait(timeout=timeout):
            raise TimeoutError("Timed out waiting for OAuth callback.")
    finally:
        server.shutdown()
        server.server_close()

    if "error" in result_box:
        raise RuntimeError(f"OAuth error: {result_box['error']}")
    if result_box.get("state") != state:
        raise RuntimeError("OAuth state mismatch.")

    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            token_url,
            data={
                "grant_type": "authorization_code",
                "code": result_box["code"],
                "redirect_uri": redirect_uri,
                "client_id": client_id,
                "code_verifier": verifier,
            },
        )
        resp.raise_for_status()
        tokens = resp.json()

    cred_store = store or CredentialStore()
    cred_store.set_oauth_tokens(
        provider=provider,
        access_token=tokens["access_token"],
        refresh_token=tokens.get("refresh_token"),
        expires_in=tokens.get("expires_in"),
        token_url=token_url,
        client_id=client_id,
    )
    return tokens


def run_device_code_flow(
    provider: str,
    client_id: str,
    device_auth_url: str,
    token_url: str,
    scope: str = "openid profile email offline_access",
    store: CredentialStore | None = None,
    on_prompt: Any | None = None,
) -> dict[str, Any]:
    """Run an RFC 8628 OAuth 2.0 Device Authorization Grant flow."""
    with httpx.Client(timeout=30.0) as client:
        init_resp = client.post(device_auth_url, data={"client_id": client_id, "scope": scope})
        init_resp.raise_for_status()
        device_data = init_resp.json()

        if on_prompt is not None:
            on_prompt(device_data)

        interval = int(device_data.get("interval", 5))
        deadline = time.time() + int(device_data.get("expires_in", 300))
        while time.time() < deadline:
            time.sleep(interval)
            tok_resp = client.post(
                token_url,
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "device_code": device_data["device_code"],
                    "client_id": client_id,
                },
            )
            body = tok_resp.json()
            if tok_resp.status_code == 200 and "access_token" in body:
                cred_store = store or CredentialStore()
                cred_store.set_oauth_tokens(
                    provider=provider,
                    access_token=body["access_token"],
                    refresh_token=body.get("refresh_token"),
                    expires_in=body.get("expires_in"),
                    token_url=token_url,
                    client_id=client_id,
                )
                return body
            err = body.get("error")
            if err == "slow_down":
                interval += 5
            elif err != "authorization_pending":
                raise RuntimeError(f"Device auth failed: {body}")
    raise TimeoutError("Device authorization timed out.")


def resolve_credentials(
    provider: str,
    explicit_api_key: str | None = None,
    explicit_base_url: str | None = None,
    store: CredentialStore | None = None,
) -> tuple[str | None, str]:
    """Resolve (api_key_or_token, base_url) from explicit args, CredentialStore, or env vars."""
    p = provider.lower().strip()
    preset = PROVIDER_PRESETS.get(p)
    default_url = preset.base_url if preset else "https://api.openai.com/v1"

    cred_store = store or CredentialStore()
    stored = cred_store.get(p)

    base_url = explicit_base_url or (stored.get("base_url") if stored else None) or default_url

    if explicit_api_key:
        return explicit_api_key, base_url

    if stored and stored.get("access_token"):
        expires_at = stored.get("expires_at")
        if (
            expires_at
            and time.time() >= float(expires_at) - 30
            and stored.get("refresh_token")
            and stored.get("token_url")
            and stored.get("client_id")
        ):
            try:
                with httpx.Client(timeout=20.0) as client:
                    r = client.post(
                        stored["token_url"],
                        data={
                            "grant_type": "refresh_token",
                            "refresh_token": stored["refresh_token"],
                            "client_id": stored["client_id"],
                        },
                    )
                    if r.status_code == 200:
                        refreshed = r.json()
                        cred_store.set_oauth_tokens(
                            provider=p,
                            access_token=refreshed["access_token"],
                            refresh_token=refreshed.get("refresh_token", stored["refresh_token"]),
                            expires_in=refreshed.get("expires_in"),
                            token_url=stored["token_url"],
                            client_id=stored["client_id"],
                            base_url=stored.get("base_url"),
                        )
                        return refreshed["access_token"], base_url
            except Exception:
                pass
        return stored["access_token"], base_url

    if preset:
        for env_name in preset.env_vars:
            val = os.environ.get(env_name)
            if val:
                return val, base_url

    return None, base_url
