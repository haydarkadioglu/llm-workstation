import os
import secrets as random
from pathlib import Path
from typing import Optional

from .config import DATA_DIR, read_json, write_json

SECRETS_FILE = DATA_DIR / "secrets.json"


def _read() -> dict:
    return read_json(SECRETS_FILE, {})


def saved_token() -> Optional[str]:
    return _read().get("hf_token")


def _write(data: dict) -> None:
    write_json(SECRETS_FILE, data)
    try:
        Path(SECRETS_FILE).chmod(0o600)
    except OSError:
        pass


def save_token(token: str, account: str) -> None:
    _write({**_read(), "hf_token": token, "hf_account": account})


def access_token() -> str:
    """The token that opens the app from elsewhere. Made once, then kept."""
    data = _read()
    if not data.get("access_token"):
        data["access_token"] = random.token_urlsafe(24)
        _write(data)
    return data["access_token"]


def clear_token() -> None:
    data = _read()
    data.pop("hf_token", None)
    data.pop("hf_account", None)
    _write(data)


def resolve_token(explicit: Optional[str] = None) -> Optional[str]:
    """A token typed for this load wins, then the saved one, then the environment."""
    return (explicit or "").strip() or saved_token() or os.environ.get("HF_TOKEN") or None


def token_status() -> dict:
    """What the UI may know. The token itself never leaves the server."""
    data = _read()
    token = data.get("hf_token")
    source = "saved" if token else "environment" if os.environ.get("HF_TOKEN") else None
    token = token or os.environ.get("HF_TOKEN")
    return {
        "source": source,
        "hint": f"...{token[-4:]}" if token else None,
        "account": data.get("hf_account"),
    }


def search_key() -> Optional[str]:
    return _read().get("search_key") or os.environ.get("TAVILY_API_KEY") or None


def save_search_key(key: Optional[str]) -> None:
    data = _read()
    data.pop("search_key", None)
    _write({**data, "search_key": key} if key else data)


def search_status() -> dict:
    key = search_key()
    return {"source": ("saved" if _read().get("search_key") else "environment") if key else None, "hint": f"...{key[-4:]}" if key else None}


def friendly_error(message: str, token: Optional[str]) -> str:
    """Turn a gated repo failure into the step that fixes it."""
    lower = message.lower()
    if "failed to load model from file" in lower:
        return (
            "llama.cpp could not read this model. It may be newer than the installed version: "
            "run pip install -U llama-cpp-python and start again, or pick another model."
        )
    if not any(mark in lower for mark in ("401", "403", "gated", "restricted", "unauthorized")):
        return message
    if token:
        return "Your Hugging Face token has no access to this model. Open the model's Hugging Face page and accept its terms with the same account."
    return "This model needs a Hugging Face token. Add one in Settings, then load it again."
