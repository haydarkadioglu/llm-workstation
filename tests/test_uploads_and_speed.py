import io
import threading
import time
import zipfile
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from workstation import speeds
from workstation.agent.loop import run_agent
from workstation.api import chat as chat_api
from workstation.config import Settings
from workstation.documents import extract
from workstation.engine.base import GenerationParams, SpeedMeter, Usage
from workstation.mcp.registry import McpRegistry
from workstation.server import create_app

USER = [{"role": "user", "content": "hi"}]
IMAGE = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]


@pytest.fixture
def client(make_manager, tmp_path, monkeypatch):
    monkeypatch.setattr(chat_api, "CHATS_DIR", tmp_path / "chats")
    monkeypatch.setattr(speeds, "SPEEDS_FILE", tmp_path / "speeds.json")
    app = create_app(Settings(model=None, tunnel=False), McpRegistry(tmp_path / "mcp.json"))
    fake = make_manager(["Hello"] * 3)
    app.state.manager.backend, app.state.manager.model_id = fake.backend, "fake/model"
    return TestClient(app)


def docx(text):
    buffer = io.BytesIO()
    space = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", f'<d xmlns:w="{space}"><w:p><w:r><w:t>{text}</w:t></w:r></w:p></d>')
    return buffer.getvalue()


@pytest.mark.parametrize(
    "name,data",
    [
        ("a.txt", "çay ışık".encode("utf-8")),
        ("a.csv", "\ufeffçay ışık".encode("utf-8")),
        ("a.txt", "çay ışık".encode("cp1254")),
        ("a.txt", "çay ışık".encode("utf-16")),
        ("a.docx", docx("çay ışık")),
    ],
)
def test_files_become_text(name, data):
    assert extract(name, data)["text"] == "çay ışık"


@pytest.mark.parametrize("name,data", [("a.exe", b"MZ\x00\x01"), ("a.pdf", b"not a pdf"), ("a.docx", b"nope"), ("a.txt", b"  ")])
def test_unreadable_files_are_refused_kindly(name, data):
    with pytest.raises(ValueError):
        extract(name, data)


def test_blank_pdf_is_called_a_scan():
    from pypdf import PdfWriter

    writer, buffer = PdfWriter(), io.BytesIO()
    writer.add_blank_page(100, 100)
    writer.write(buffer)
    with pytest.raises(ValueError, match="scan"):
        extract("a.pdf", buffer.getvalue())


def test_upload_endpoint(client, monkeypatch):
    response = client.post("/api/files/extract?name=notes.md", content=b"# Hi")
    assert response.json()["text"] == "# Hi" and response.json()["tokens"] > 0
    monkeypatch.setattr("workstation.api.files.MAX_BYTES", 3)
    assert client.post("/api/files/extract?name=notes.md", content=b"# Hi").status_code == 413


def test_text_model_says_it_cannot_see_images(client):
    assert client.post("/api/chat", json={"messages": IMAGE}).status_code == 400
    assert client.post("/v1/chat/completions", json={"messages": IMAGE}).status_code == 400


def test_old_images_do_not_block_a_text_model(client):
    answer = {"role": "assistant", "content": "ok"}
    assert client.post("/v1/chat/completions", json={"messages": IMAGE + [answer] + USER}).status_code == 200


def test_rename_and_fresh_titles(client):
    client.put("/api/chats/a-1", json={"title": "Old", "updated": 1, "messages": []})
    assert client.get("/api/chats").json()[0]["title"] == "Old"
    time.sleep(0.02)
    client.post("/api/chats/a-1/title", json={"title": " New "})
    assert client.get("/api/chats").json()[0]["title"] == "New"
    client.delete("/api/chats/a-1")
    assert client.get("/api/chats").json() == []


def test_waiting_for_the_first_token_does_not_count_as_writing(monkeypatch):
    clock = iter([0.0, 10.0, 11.0, 12.0])
    monkeypatch.setattr("workstation.engine.base.time.perf_counter", lambda: next(clock))
    meter = SpeedMeter()
    for _ in range(3):
        meter.tick()
    usage = meter.usage(100, 21, "stop")
    assert usage.first_token_sec == 10.0 and usage.tokens_per_sec == 10.0


def backend(device, precision="4-bit"):
    return SimpleNamespace(device=device, precision=precision, capabilities=SimpleNamespace(context_length=4096))


def test_precisions_are_measured_apart(tmp_path, monkeypatch):
    monkeypatch.setattr(speeds, "SPEEDS_FILE", tmp_path / "speeds.json")
    for precision, speed in (("4-bit", 20.0), ("16-bit", 40.0)):
        speeds.record("m", Usage(5, 50, "stop", speed, 1.0), backend("GPU", precision))
    assert [(s["model"], s["precision"]) for s in speeds.describe()] == [("m", "16-bit"), ("m", "4-bit")]


def test_speeds_are_kept_per_model_and_device(tmp_path, monkeypatch):
    monkeypatch.setattr(speeds, "SPEEDS_FILE", tmp_path / "speeds.json")
    speeds.record("slow", Usage(5, 50, "stop", 10.0, 1.0), backend("GPU"))
    speeds.record("fast", Usage(5, 50, "stop", 90.0, 0.1), backend("GPU"))
    speeds.record("fast", Usage(5, 3, "stop", 1.0, 0.1), backend("GPU"))
    assert [s["model"] for s in speeds.describe()] == ["fast", "slow"]
    assert speeds.describe()[0]["tokens_per_sec"] == 90.0
    speeds.record("fast", Usage(5, 50, "stop", 4.0, 2.0), backend("CPU"))
    assert speeds.describe()[1]["tokens_per_sec"] == 4.0


def test_oversized_question_explains_itself(make_manager):
    manager = make_manager(["never"], context_length=500)
    question = [{"role": "user", "content": "x" * 5000}]
    with pytest.raises(ValueError, match="context"):
        list(run_agent(manager, question, [], None, GenerationParams(), threading.Event()))
    assert manager.backend.prompts == []


def test_done_event_names_the_model(make_manager):
    done = list(run_agent(make_manager(["Hi"]), USER, [], None, GenerationParams(), threading.Event()))[-1]
    assert done["model"] == "fake/model" and done["completion_tokens"] == 5


class TextConfig(SimpleNamespace):
    def get_text_config(self):
        return self


CONFIG = TextConfig(max_position_embeddings=131072, num_attention_heads=32, num_hidden_layers=32, hidden_size=4096, num_key_value_heads=8)


def test_context_follows_memory_and_the_users_choice():
    from workstation.engine.hf import context_limit

    gb = 1024 ** 3
    assert context_limit(CONFIG, None, 8 * gb) == 38912
    assert context_limit(CONFIG, None, 0) == 2048
    assert context_limit(CONFIG, None, None) == 8192
    assert context_limit(CONFIG, 16384, gb) == 16384
    assert context_limit(CONFIG, 999999, gb) == 131072


class Tokenizer:
    """One character per token."""

    def decode(self, ids, **_):
        return "".join(chr(i) for i in ids)


def hf_backend(generate):
    from workstation.engine.base import Capabilities
    from workstation.engine.hf import HfBackend

    import torch

    backend = HfBackend.__new__(HfBackend)
    backend.capabilities = Capabilities(context_length=100)
    backend.tokenizer = Tokenizer()
    backend.model = SimpleNamespace(generate=generate)
    backend._build_inputs = lambda messages, tools: ("p", {"input_ids": torch.zeros((1, 90), dtype=torch.long)})
    return backend


def emit(text, seen):
    import torch

    def generate(input_ids, streamer, max_new_tokens, stopping_criteria, **_):
        seen["limit"] = max_new_tokens
        streamer.put(input_ids)
        for letter in text[:max_new_tokens]:
            streamer.put(torch.tensor([ord(letter)]))
            time.sleep(0.01)
            if any(rule(None, None) for rule in stopping_criteria):
                break
        streamer.end()

    return generate


def test_transformers_counts_tokens_and_stays_inside_the_context():
    seen = {}
    items = list(hf_backend(emit("a-b-c-d-e-f-g-h", seen)).stream(USER, None, GenerationParams(max_tokens=500), threading.Event()))
    assert seen["limit"] == 10
    assert items[-1].completion_tokens == 10 and items[-1].finish_reason == "length"
    assert items[-1].tokens_per_sec > 0


def test_a_stop_string_is_not_a_cancel():
    cancel = threading.Event()
    items = list(hf_backend(emit("ab STOP cd", {})).stream(USER, None, GenerationParams(stop=["STOP"]), cancel))
    assert "".join(items[:-1]) == "ab " and items[-1].finish_reason == "stop"
    assert not cancel.is_set()
