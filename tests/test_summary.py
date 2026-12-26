import json
import threading

import pytest

from workstation.agent import summary as summary_module
from workstation.agent.loop import run_agent
from workstation.agent.summary import ChatSummary
from workstation.engine.base import GenerationParams

CTX = 2000


@pytest.fixture
def one_round(monkeypatch):
    monkeypatch.setattr(summary_module, "CHUNK_SHARE", 0.9)


def chat(turns, size=400):
    messages = []
    for n in range(turns):
        messages += [{"role": "user", "content": f"question {n} " + "q" * size}, {"role": "assistant", "content": f"answer {n} " + "a" * size}]
    return messages + [{"role": "user", "content": "the newest question"}]


def run(manager, messages, summary=None, tools=(), runner=None, cancel=None):
    summary = summary or ChatSummary(manager)
    events = list(run_agent(manager, messages, list(tools), runner, GenerationParams(max_tokens=300), cancel or threading.Event(), summary=summary))
    return events, summary


def kinds(events):
    return [e["type"] for e in events]


def test_a_short_chat_is_left_alone(make_manager):
    manager = make_manager(["ok"], context_length=CTX)
    events, _ = run(manager, chat(2))
    assert "summary" not in kinds(events) and len(manager.backend.prompts) == 1


def test_old_messages_become_a_summary(make_manager, one_round):
    manager = make_manager(["<think>hm</think>- The user likes tea.", "ok"], context_length=CTX)
    messages = chat(8)
    before = json.dumps(messages)
    events, summary = run(manager, messages)
    made = next(e for e in events if e["type"] == "summary")
    assert made["text"] == "- The user likes tea." and 0 < made["covered"] < len(messages)
    asked, answered = manager.backend.prompts
    assert "question 0" in asked[1]["content"] and "the newest question" not in asked[1]["content"]
    assert "likes tea" in answered[0]["content"] and "question 0" not in json.dumps(answered)
    assert answered[1:] == ([] if messages[made["covered"]]["role"] == "user" else [messages[made["covered"] - 1]]) + messages[made["covered"] :]
    assert next(e for e in events if e["type"] == "context")["dropped"] == 0
    assert json.dumps(messages) == before


def test_a_saved_summary_is_used_and_later_extended(make_manager, one_round):
    manager = make_manager(["ok"], context_length=CTX)
    messages = chat(8)
    run(manager, messages, ChatSummary(manager, "- tea", 12))
    assert len(manager.backend.prompts) == 1 and "- tea" in manager.backend.prompts[0][0]["content"]

    manager = make_manager(["- tea and cake", "ok"], context_length=CTX)
    events, summary = run(manager, chat(14), ChatSummary(manager, "- tea", 12))
    asked = manager.backend.prompts[0][1]["content"]
    assert "- tea" in asked and "question 5" not in asked and "question 6" in asked
    assert summary.text == "- tea and cake" and summary.covered > 12


def test_a_long_tool_run_keeps_its_question(make_manager, one_round):
    tool = {"type": "function", "function": {"name": "find", "description": "", "parameters": {}}}
    steps = [f'<tool_call>{json.dumps({"name": "find", "arguments": {"n": n}})}</tool_call>' for n in range(4)]
    manager = make_manager(steps + ["- looked three times"] + ["done"], context_length=CTX)
    events, summary = run(manager, [{"role": "user", "content": "find it"}], tools=[tool], runner=lambda n, a: {"is_error": False, "text": "r" * 1500})
    assert "summary" in kinds(events)
    last = manager.backend.prompts[-1]
    assert last[1]["content"] == "find it" and last[2]["role"] == "assistant" and last[2]["tool_calls"]
    assert "looked three times" in last[0]["content"]


@pytest.mark.parametrize("reply", ["", "<think>only thoughts"])
def test_without_a_usable_summary_old_turns_are_left_out(make_manager, reply):
    manager = make_manager([reply, "ok"], context_length=CTX)
    events, summary = run(manager, chat(8))
    assert "summary" not in kinds(events) and summary.covered == 0
    assert next(e for e in events if e["type"] == "context")["dropped"] > 0
    assert "".join(e["text"] for e in events if e["type"] == "token") == "ok"


def test_stop_during_the_summary(make_manager):
    manager = make_manager(["- half of", "never"], context_length=CTX)
    cancel = threading.Event()
    stream = manager.backend.stream

    def stopping(*args):
        for item in stream(*args):
            cancel.set()
            yield item

    manager.backend.stream = stopping
    events, summary = run(manager, chat(8), cancel=cancel)
    assert summary.covered == 0 and events[-1]["finish_reason"] == "cancelled"


def test_a_chat_far_larger_than_the_context_is_read_in_pieces(make_manager):
    manager = make_manager([f"- notes {n}" for n in range(1, 7)] + ["ok"], context_length=CTX)
    run(manager, chat(60, size=1500))
    *rounds, answer = manager.backend.prompts
    assert 1 < len(rounds) <= 6
    assert "- notes 1" in rounds[1][1]["content"]
    for prompt in rounds:
        assert manager.count_tokens(prompt) < CTX


def test_images_do_not_go_into_the_summary_text(make_manager, one_round):
    messages = chat(8)
    messages[0]["content"] = [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:" + "z" * 9000}}]
    manager = make_manager(["- a picture", "ok"], context_length=CTX)
    run(manager, messages)
    assert "look [image]" in manager.backend.prompts[0][1]["content"] and "zzz" not in manager.backend.prompts[0][1]["content"]


def test_dense_languages_still_fit(make_manager, monkeypatch, one_round):
    manager = make_manager(["- notes", "- notes", "ok"], context_length=5000)
    monkeypatch.setattr(manager.backend, "count_tokens", lambda messages, tools=None: sum(len(str(m["content"])) for m in messages))
    ChatSummary(manager).extend(chat(20), 5000, 300, threading.Event())
    assert all(manager.count_tokens(p) < 5000 for p in manager.backend.prompts)
