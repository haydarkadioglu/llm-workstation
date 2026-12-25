import json

import pytest
from fastapi.testclient import TestClient

from workstation import access as access_module
from workstation import secrets
from workstation.access import Access, KeyStore, is_local
from workstation.config import Settings
from workstation.mcp.registry import McpRegistry
from workstation.server import create_app
from workstation.tunnel import tunnel_command

pytestmark = pytest.mark.real_access
PASSWORD = "correct-horse-battery"
CHAT = {"messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def app(make_manager, tmp_path, monkeypatch):
    monkeypatch.setattr(access_module, "KEYS_FILE", tmp_path / "api_keys.json")
    monkeypatch.setattr("workstation.api.access.FAILED_LOGIN_DELAY", 0)
    app = create_app(Settings(model=None, tunnel=False, password=PASSWORD), McpRegistry(tmp_path / "mcp.json"))
    fake = make_manager(["Hello"] * 5)
    app.state.manager.backend, app.state.manager.model_id = fake.backend, fake.model_id
    return app


@pytest.fixture
def remote(app):
    return TestClient(app)


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.parametrize("path", ["/api/chats", "/api/keys", "/api/telemetry", "/api/mcp/servers", "/v1/models", "/mcp", "/openapi.json"])
def test_strangers_get_nothing(remote, path):
    assert remote.get(path).status_code == 401


def test_the_page_itself_loads_so_people_can_sign_in(remote):
    assert remote.get("/").status_code == 200
    assert remote.get("/api/auth/status").json() == {"signed_in": False}


def test_api_key_opens_v1_and_nothing_else(app, remote):
    key = app.state.access.keys.create("laptop")["key"]
    assert remote.post("/v1/chat/completions", json=CHAT, headers=bearer(key)).status_code == 200
    assert remote.get("/v1/models", headers={"x-api-key": key}).status_code == 200
    for path in ("/api/keys", "/api/chats", "/mcp"):
        assert remote.get(path, headers=bearer(key)).status_code == 401


def test_wrong_key_gets_an_openai_style_error(remote):
    response = remote.get("/v1/models", headers=bearer("sk-lw-nope"))
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"


def test_revoked_key_stops_working(app, remote):
    created = app.state.access.keys.create("laptop")
    app.state.access.keys.revoke(created["id"])
    assert remote.get("/v1/models", headers=bearer(created["key"])).status_code == 401


def test_sign_in_opens_the_app_and_sign_out_closes_it(remote):
    assert remote.post("/api/auth/login", json={"token": "wrong"}).status_code == 401
    response = remote.post("/api/auth/login", json={"token": PASSWORD})
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie and PASSWORD not in cookie
    assert remote.get("/api/keys").status_code == 200
    remote.post("/api/auth/logout")
    assert remote.get("/api/keys").status_code == 401


def test_cookie_is_secure_behind_https(remote):
    response = remote.post("/api/auth/login", json={"token": PASSWORD}, headers={"X-Forwarded-Proto": "https"})
    assert "secure" in response.headers["set-cookie"].lower()


def test_password_works_as_a_bearer_token(remote):
    assert remote.get("/api/keys", headers=bearer(PASSWORD)).status_code == 200


def test_browser_apps_may_ask_v1_before_sending_a_key(remote):
    headers = {"Origin": "https://app.example", "Access-Control-Request-Method": "POST"}
    assert remote.options("/v1/chat/completions", headers=headers).status_code == 200


def test_usage_is_counted_per_key(app, remote):
    created = app.state.access.keys.create("laptop")
    remote.post("/v1/chat/completions", json=CHAT, headers=bearer(created["key"]))
    with remote.stream("POST", "/v1/chat/completions", json={**CHAT, "stream": True}, headers=bearer(created["key"])) as response:
        response.read()
    entry = app.state.access.keys.describe()[0]
    assert entry["requests"] == 2 and entry["tokens"] == 30 and entry["last_used"]


def test_keys_are_stored_as_hashes_and_survive_a_restart(tmp_path):
    path = tmp_path / "keys.json"
    created = KeyStore(path=path).create("laptop")
    assert created["key"] not in path.read_text()
    again = KeyStore(path=path)
    assert again.verify(created["key"]) == created["id"]
    assert "hash" not in json.dumps(again.describe()) and created["key"] not in json.dumps(again.describe())


def test_fixed_key_works_and_is_not_written_down(tmp_path):
    store = KeyStore("my-own-fixed-key", tmp_path / "keys.json")
    assert store.verify("my-own-fixed-key") == "fixed"
    assert not store.revoke("fixed")
    store.create("other")
    assert "From startup options" not in (tmp_path / "keys.json").read_text()


def test_short_secrets_are_refused():
    with pytest.raises(ValueError):
        Access(password="1234")
    with pytest.raises(ValueError):
        KeyStore("short")


def test_generated_token_is_kept_between_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(secrets, "SECRETS_FILE", tmp_path / "secrets.json")
    first = Access().token
    secrets.save_token("hf_x", "me")
    secrets.clear_token()
    assert Access().token == first and len(first) > 20


@pytest.mark.parametrize(
    "client,headers,local",
    [
        ("127.0.0.1", {"host": "localhost:8000"}, True),
        ("::1", {"host": "[::1]:8000"}, True),
        ("127.0.0.1", {"host": "localhost:8000", "origin": "http://localhost:8000"}, True),
        ("192.168.1.5", {"host": "localhost:8000"}, False),
        ("127.0.0.1", {"host": "x.trycloudflare.com"}, False),
        ("127.0.0.1", {"host": "localhost:8000", "cf-connecting-ip": "1.2.3.4"}, False),
        ("127.0.0.1", {"host": "localhost:8000", "x-forwarded-for": "1.2.3.4"}, False),
        ("127.0.0.1", {"host": "rebound.example:8000"}, False),
        ("127.0.0.1", {"host": "localhost:8000", "origin": "https://evil.example"}, False),
        ("127.0.0.1", {"host": "localhost:8000", "origin": "null"}, False),
        ("127.0.0.1", {"host": "localhost:8000", "sec-fetch-site": "cross-site"}, False),
        ("", {}, False),
    ],
)
def test_only_this_machine_skips_the_password(client, headers, local):
    assert is_local(client, headers) is local


def test_tunnel_token_is_never_on_the_command_line():
    assert "--url" in tunnel_command("cloudflared", 8000, False)
    assert tunnel_command("cloudflared", 8000, True) == ["cloudflared", "tunnel", "--no-autoupdate", "run"]
