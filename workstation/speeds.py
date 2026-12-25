"""Remembers how fast each model answered on this machine, so models can be compared."""
import threading
import time
from typing import List

from .config import DATA_DIR, read_json, write_json
from .engine.base import Usage

SPEEDS_FILE = DATA_DIR / "model_speeds.json"
MIN_TOKENS = 16  # shorter answers say little about speed
RECENT_WEIGHT = 0.3
_lock = threading.Lock()


def record(model_id: str, usage: Usage, context_length: int, device: str) -> None:
    if usage.completion_tokens < MIN_TOKENS or not usage.tokens_per_sec:
        return
    with _lock:
        speeds = read_json(SPEEDS_FILE, {})
        old = speeds.get(model_id)
        # Another device or context is another measurement, not more of the same.
        if not old or old["device"] != device or old["context_length"] != context_length:
            old = {"tokens_per_sec": usage.tokens_per_sec, "first_token_sec": usage.first_token_sec, "runs": 0}

        def blend(key: str, value: float) -> float:
            return round(old[key] * (1 - RECENT_WEIGHT) + value * RECENT_WEIGHT, 2)

        speeds[model_id] = {
            "tokens_per_sec": blend("tokens_per_sec", usage.tokens_per_sec),
            "first_token_sec": blend("first_token_sec", usage.first_token_sec),
            "runs": old["runs"] + 1,
            "context_length": context_length,
            "device": device,
            "updated": time.time(),
        }
        write_json(SPEEDS_FILE, speeds)


def describe() -> List[dict]:
    speeds = [{"model": model, **entry} for model, entry in read_json(SPEEDS_FILE, {}).items()]
    return sorted(speeds, key=lambda s: s["tokens_per_sec"], reverse=True)
