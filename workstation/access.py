"""Who may use the server: API keys for /v1, an access token for everything else."""
import hashlib
import hmac
import ipaddress
import os
import secrets as random
import threading
import time
import uuid
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlsplit

from starlette.responses import JSONResponse

from . import secrets
from .config import DATA_DIR, read_json, write_json

KEYS_FILE = DATA_DIR / "api_keys.json"
KEY_PREFIX = "sk-lw-"
COOKIE = "lw_session"
MIN_LENGTH = 12
SAVE_INTERVAL = 10
# Any of these means a proxy or tunnel passed the request on, so it is not local.
FORWARD_HEADERS = ("cf-connecting-ip", "cf-ray", "x-forwarded-for", "x-forwarded-host", "x-real-ip", "forwarded", "via")


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _check_length(value: str, name: str) -> str:
    if len(value) < MIN_LENGTH:
        raise ValueError(f"{name} must be at least {MIN_LENGTH} characters.")
    return value


class KeyStore:
    """API keys. Only hashes are kept, so a key can be shown once and never again."""

    def __init__(self, fixed_key: Optional[str] = None, path: Path = None):
        self.path = Path(path) if path else KEYS_FILE
        self.lock = threading.Lock()
        self.fixed = None
        if fixed_key:
            _check_length(fixed_key, "The API key")
            self.fixed = self._entry("From startup options", fixed_key, "fixed")
        self.saved_at = 0.0
        self.reload()

    @staticmethod
    def _entry(name: str, key: str, key_id: str) -> dict:
        return {
            "id": key_id,
            "name": name,
            "hash": _hash(key),
            "hint": f"...{key[-4:]}",
            "created": time.time(),
            "last_used": None,
            "requests": 0,
            "tokens": 0,
        }

    def reload(self) -> None:
        with self.lock:
            self.keys: List[dict] = read_json(self.path, [])

    def _save(self) -> None:
        write_json(self.path, self.keys)
        self.saved_at = time.time()

    def _all(self) -> List[dict]:
        return ([self.fixed] if self.fixed else []) + self.keys

    def create(self, name: str) -> dict:
        key = KEY_PREFIX + random.token_urlsafe(32)
        with self.lock:
            entry = self._entry(name.strip()[:60] or "API key", key, uuid.uuid4().hex[:12])
            self.keys.append(entry)
            self._save()
        return {**self._public(entry), "key": key}

    def revoke(self, key_id: str) -> bool:
        with self.lock:
            kept = [k for k in self.keys if k["id"] != key_id]
            if len(kept) == len(self.keys):
                return False
            self.keys = kept
            self._save()
            return True

    def _public(self, entry: dict) -> dict:
        return {**{k: v for k, v in entry.items() if k != "hash"}, "fixed": entry is self.fixed}

    def describe(self) -> List[dict]:
        with self.lock:
            return [self._public(k) for k in self._all()]

    def verify(self, key: str) -> Optional[str]:
        """The key's id, or None when it is not valid."""
        digest = _hash(key)
        with self.lock:
            return next((k["id"] for k in self._all() if hmac.compare_digest(k["hash"], digest)), None)

    def record(self, key_id: Optional[str], tokens: int) -> None:
        with self.lock:
            entry = next((k for k in self._all() if k["id"] == key_id), None)
            if not entry:
                return
            entry["last_used"] = time.time()
            entry["requests"] += 1
            entry["tokens"] += tokens
            if time.time() - self.saved_at > SAVE_INTERVAL:
                self._save()

    def flush(self) -> None:
        with self.lock:
            if self.keys:
                self._save()


class Access:
    def __init__(self, password: Optional[str] = None, api_key: Optional[str] = None):
        self.keys = KeyStore(api_key or os.environ.get("LLM_WORKSTATION_API_KEY"))
        password = password or os.environ.get("LLM_WORKSTATION_PASSWORD")
        self.token = _check_length(password, "The password") if password else secrets.access_token()

    @property
    def session(self) -> str:
        """The cookie value. Derived, so changing the password signs everyone out."""
        return hmac.new(self.token.encode("utf-8"), b"llm-workstation-session", hashlib.sha256).hexdigest()

    def is_owner_token(self, value: str) -> bool:
        return hmac.compare_digest(value.encode("utf-8"), self.token.encode("utf-8"))

    def has_session(self, headers: dict) -> bool:
        try:
            morsel = SimpleCookie(headers.get("cookie", "")).get(COOKIE)
        except CookieError:
            return False
        return bool(morsel) and hmac.compare_digest(morsel.value.encode("utf-8"), self.session.encode("utf-8"))


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _hostname(netloc: str) -> str:
    try:
        return urlsplit(f"//{netloc}").hostname or ""
    except ValueError:
        return ""


def is_local(client_host: str, headers: dict) -> bool:
    """A request made on this very machine, by something other than a foreign web page.

    The Host check stops DNS rebinding, the Origin check stops other sites open in the
    same browser, and forwarding headers give away a tunnel that ends on this machine.
    """
    if not _is_loopback(client_host) or any(h in headers for h in FORWARD_HEADERS):
        return False
    if not _is_loopback(_hostname(headers.get("host", ""))):
        return False
    origin = headers.get("origin")
    if origin is not None:
        return urlsplit(origin).netloc == headers.get("host")
    return headers.get("sec-fetch-site", "none") in ("none", "same-origin")


def _bearer(headers: dict) -> Optional[str]:
    scheme, _, value = headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer" and value.strip():
        return value.strip()
    return headers.get("x-api-key") or None


def _refuse(path: str, message: str) -> JSONResponse:
    if path.startswith("/v1"):
        body = {"error": {"message": message, "type": "invalid_request_error", "param": None, "code": "invalid_api_key"}}
    else:
        body = {"detail": message}
    return JSONResponse(body, status_code=401, headers={"WWW-Authenticate": "Bearer"})


class AccessMiddleware:
    """Plain ASGI, so streamed responses and client disconnects pass through untouched."""

    def __init__(self, app, access: Access):
        self.app = app
        self.access = access

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        refusal = self._check(scope)
        if refusal:
            await refusal(scope, receive, send)
        else:
            await self.app(scope, receive, send)

    def _check(self, scope) -> Optional[JSONResponse]:
        path = scope["path"]
        api = path == "/v1" or path.startswith("/v1/")
        # Everything outside these prefixes is the static UI, which holds no data.
        private = path.startswith(("/api/", "/mcp", "/docs", "/redoc", "/openapi.json"))
        if not api and not private or path.startswith("/api/auth/"):
            return None

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        token = _bearer(headers)
        if token:
            if self.access.is_owner_token(token):
                return None
            key_id = self.access.keys.verify(token)
            if api and key_id:
                scope.setdefault("state", {})["api_key_id"] = key_id
                return None
            # Local tools often send a placeholder key, but a mistyped real one should say so.
            if api and token.startswith(KEY_PREFIX):
                return _refuse(path, "This API key is not valid. Create one in the workstation's API tab.")
        if self.access.has_session(headers) or is_local((scope.get("client") or ("",))[0], headers):
            return None
        if api:
            return _refuse(path, "A valid API key is needed. Create one in the workstation's API tab.")
        return _refuse(path, "Sign in to use this workstation.")
