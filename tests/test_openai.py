"""What coding agents such as opencode rely on, beyond the basics in test_api."""
import asyncio
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from workstation.api.streaming import HEARTBEAT, iterate_in_thread
from workstation.config import Settings
from workstation.engine.base import GenerationParams, Usage
from workstation.mcp.registry import McpRegistry
from workstation.server import create_app

TOOLS = [
    {"type": "function", "function": {"name": name, "description": "", "parameters": {"type": "object"}}}
    for name in ("read", "write")
]
CALL = '<tool_call>{"name": "read", "arguments": {"path": "a"}}</tool_call>'
USER = [{"role": "user", "content": "hi"}]


@pytest.fixture
def serve(make_manager, tmp_path):
    def build(script, **kwargs):
        app = create_app(Settings(model=None, tunnel=False), McpRegistry(tmp_path / "mcp.json"))
        fake = make_manager(script, **kwargs)
        app.state.manager.backend, app.state.manager.model_id = fake.backend, "org/repo/file.gguf"
        return TestClient(app), fake.backend

    return build


def ask(client, **body):
    return client.post("/v1/chat/completions", json={"messages": USER, **body})


def test_nulls_mean_default(serve):
    client, _ = serve(["ok"])
    assert ask(client, temperature=None, top_p=None, stream=None, max_tokens=None, tools=None).status_code == 200


def test_system_messages_become_one_and_developer_is_system(serve):
    client, backend = serve(["ok"])
    ask(client, messages=[{"role": "system", "content": "A"}, {"role": "developer", "content": [{"type": "text", "text": "B"}]}] + USER)
    assert [m["role"] for m in backend.prompts[0]] == ["system", "user"]
    assert backend.prompts[0][0]["content"] == "A\n\nB"


def test_models_without_tool_support_still_hear_about_tools(serve):
    client, backend = serve(['```json\n{"name": "read", "arguments": {"path": "a"}}\n```'], tools=False)
    choice = ask(client, tools=TOOLS).json()["choices"][0]
    assert backend.tools_seen[0] is None
    assert '"read"' in backend.prompts[0][0]["content"]
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "read"


def test_naming_a_tool_offers_only_that_one(serve):
    client, backend = serve([CALL])
    ask(client, tools=TOOLS, tool_choice={"type": "function", "function": {"name": "read"}})
    assert [t["function"]["name"] for t in backend.tools_seen[0]] == ["read"]


def test_naming_an_unknown_tool_is_refused(serve):
    client, _ = serve([])
    response = ask(client, tools=TOOLS, tool_choice={"type": "function", "function": {"name": "nope"}})
    assert response.status_code == 400 and "nope" in response.json()["error"]["message"]


def test_broken_tool_call_is_visible(serve):
    client, _ = serve(["<tool_call>{oops</tool_call>"])
    assert "oops" in ask(client, tools=TOOLS).json()["choices"][0]["message"]["content"]


def test_reasoning_is_passed_on(serve):
    client, _ = serve(["<think>hmm</think>Hi", "<think>hmm</think>Hi"])
    message = ask(client).json()["choices"][0]["message"]
    assert message["content"] == "Hi" and message["reasoning_content"] == "hmm"
    lines = [l[6:] for l in ask(client, stream=True).text.splitlines() if l.startswith("data: {")]
    deltas = [json.loads(l)["choices"][0]["delta"] for l in lines]
    assert "".join(d.get("reasoning_content", "") for d in deltas) == "hmm"


@pytest.mark.parametrize("stream", [False, True])
def test_too_long_a_prompt_is_a_clear_400(serve, stream):
    client, backend = serve(["never"], context_length=1000)
    response = ask(client, messages=[{"role": "user", "content": "x" * 8000}], stream=stream)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "context_length_exceeded"
    assert backend.prompts == []


def test_invalid_body_is_an_openai_style_error(serve):
    client, _ = serve([])
    response = client.post("/v1/chat/completions", json={"messages": "hi"})
    assert response.status_code == 400 and "messages" in response.json()["error"]["message"]


def test_model_details_accept_ids_with_slashes(serve):
    client, _ = serve([])
    assert client.get("/v1/models/org/repo/file.gguf").json()["context_length"] == 8192
    assert client.get("/v1/models/other").json()["error"]["code"] == "model_not_found"


def test_silence_is_filled_with_heartbeats():
    def slow():
        time.sleep(0.3)
        yield "late"

    async def collect():
        return [item async for item in iterate_in_thread(slow, threading.Event(), 0.05)]

    items = asyncio.run(collect())
    assert items[0] is HEARTBEAT and items[-1] == "late" and items.count("late") == 1


def test_giving_up_while_queued_never_starts_the_model(make_manager):
    manager = make_manager(["never"])
    cancel = threading.Event()
    out = []
    manager.lock.acquire()
    worker = threading.Thread(target=lambda: out.extend(manager.stream(USER, None, GenerationParams(), cancel)))
    worker.start()
    cancel.set()
    worker.join(3)
    manager.lock.release()
    assert not worker.is_alive() and manager.backend.prompts == []
    assert isinstance(out[0], Usage) and out[0].finish_reason == "cancelled"
    assert manager.lock.acquire(blocking=False)
