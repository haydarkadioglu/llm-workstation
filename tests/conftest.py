import os
import tempfile
import threading
from typing import List

import pytest

# Before any import below reads it, so tests never touch the real data folder.
os.environ["LLM_WORKSTATION_HOME"] = tempfile.mkdtemp(prefix="lw-tests-")
for name in ("LLM_WORKSTATION_PASSWORD", "LLM_WORKSTATION_API_KEY"):
    os.environ.pop(name, None)

from workstation import access
from workstation.api import access as access_api
from workstation.engine.base import Capabilities, ChatBackend, Usage
from workstation.engine.manager import ModelManager


class FakeBackend(ChatBackend):
    """Replays scripted responses and records every prompt it was given."""

    def __init__(self, script: List[str], tools: bool = True, context_length: int = 8192):
        self.script = list(script)
        self.capabilities = Capabilities(tools=tools, context_length=context_length)
        self.prompts = []
        self.tools_seen = []

    def count_tokens(self, messages, tools=None):
        return sum(len(str(m.get("content"))) // 4 + 4 for m in messages)

    def stream(self, messages, tools, params, cancel: threading.Event):
        self.prompts.append(messages)
        self.tools_seen.append(tools)
        text = self.script.pop(0)
        for start in range(0, len(text), 5):
            if cancel.is_set():
                yield Usage(1, 1, "cancelled")
                return
            yield text[start : start + 5]
        yield Usage(10, 5, "stop", 50.0)


@pytest.fixture
def make_manager():
    def build(script, **kwargs):
        manager = ModelManager()
        manager.backend = FakeBackend(script, **kwargs)
        manager.model_id = "fake/model"
        return manager

    return build


@pytest.fixture(autouse=True)
def signed_in(request, monkeypatch):
    """TestClient looks like a remote machine. Only the access tests care about that."""
    if "real_access" not in request.keywords:
        for module in (access, access_api):
            monkeypatch.setattr(module, "is_local", lambda host, headers: True)
