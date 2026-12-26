import http.server
import json
import os
import sys
import threading
import time
import zipfile
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from workstation import secrets
from workstation.agent import web
from workstation.agent.approvals import Approvals
from workstation.agent.chat_tools import APPROVAL_TOOLS, ChatTools
from workstation.agent.loop import run_agent
from workstation.agent.machine import Machine, _clean
from workstation.api import machine as machine_api
from workstation.engine.base import GenerationParams, Usage
from workstation.skills.store import SkillStore
from workstation.tasks.runner import TaskManager

PYTHON = f'"{sys.executable}"'


def names(tools):
    return {t["function"]["name"] for t in tools}


def call(tool, /, **args):
    return f"<tool_call>{json.dumps({'name': tool, 'arguments': args})}</tool_call>"


@pytest.fixture
def machine(tmp_path, monkeypatch):
    machine = Machine(tmp_path / "projects", tmp_path / "machine.json")
    monkeypatch.setattr(machine, "_python_env", lambda: tmp_path / "none" / "bin")
    return machine


# Files


def test_files_can_be_written_read_and_changed(machine):
    assert not machine.run("write_file", {"path": "app/main.py", "content": "a = 1\nb = 2\n"})["is_error"]
    assert not machine.run("edit_file", {"path": "app/main.py", "old_text": "b = 2", "new_text": "b = 3"})["is_error"]
    assert "a = 1\nb = 3" in machine.run("read_file", {"path": "app/main.py"})["text"]
    assert "app/main.py" in machine.run("list_files", {})["text"]
    assert machine.run("read_file", {"path": "app/main.py", "start_line": 2})["text"].endswith("\n\nb = 3")


@pytest.mark.parametrize("path", ["../outside.txt", "app/../../outside.txt", "/etc/passwd", "C:\\Windows\\x.txt", ".venv/bin/pip", ".", ""])
def test_files_outside_projects_are_refused(machine, path):
    if os.name != "nt" and path.startswith("C:"):
        pytest.skip("an ordinary name here")
    assert machine.run("write_file", {"path": path, "content": "x"})["is_error"]
    assert not (machine.root.parent / "outside.txt").exists()


def test_links_do_not_lead_outside(machine):
    secret = machine.root.parent / "secret"
    secret.mkdir()
    (secret / "key.txt").write_text("TOP")
    (machine.root / "app").mkdir(parents=True)
    try:
        (machine.root / "app" / "link").symlink_to(secret, target_is_directory=True)
        (machine.root / "app" / "file").symlink_to(secret / "key.txt")
    except OSError:
        pytest.skip("links need extra rights on Windows")
    assert machine.run("read_file", {"path": "app/link/key.txt"})["is_error"]
    assert list(machine.project_files("app")) == []


def test_an_unclear_edit_changes_nothing(machine):
    machine.run("write_file", {"path": "a/x.txt", "content": "one one"})
    assert "2 times" in machine.run("edit_file", {"path": "a/x.txt", "old_text": "one", "new_text": "two"})["text"]
    assert (machine.root / "a" / "x.txt").read_text() == "one one"


# Commands


def test_commands_run_in_their_folder_without_secrets(machine, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_hidden")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-hidden")
    code = "import os; print(os.path.basename(os.getcwd())); print([k for k, v in os.environ.items() if 'hidden' in v])"
    machine.run("write_file", {"path": "app/a.py", "content": code})
    result = machine.run("run_command", {"command": f"{PYTHON} a.py", "folder": "app"})
    assert not result["is_error"] and "app\n[]" in result["text"]


def test_a_failing_command_says_so(machine):
    result = machine.run("run_command", {"command": f'{PYTHON} -c "import sys; print(7*6); sys.exit(3)"'})
    assert result["is_error"] and "Exit code 3" in result["text"] and "42" in result["text"]


def test_stopping_ends_the_command_and_its_children(machine):
    marker = machine.root / "app" / "alive.txt"
    child = "import time, pathlib\nwhile True:\n    pathlib.Path('alive.txt').write_text(str(time.time()))\n    time.sleep(0.05)"
    machine.run("write_file", {"path": "app/child.py", "content": child})
    machine.run("write_file", {"path": "app/parent.py", "content": "import subprocess, sys\nsubprocess.run([sys.executable, 'child.py'])"})
    cancel, results = threading.Event(), []
    thread = threading.Thread(target=lambda: results.append(machine.run("run_command", {"command": f"{PYTHON} parent.py", "folder": "app"}, cancel)))
    thread.start()
    for _ in range(200):
        if marker.exists():
            break
        time.sleep(0.05)
    cancel.set()
    thread.join(10)
    assert "Stopped by the user" in results[0]["text"]
    time.sleep(0.3)
    before = marker.read_text()
    time.sleep(0.4)
    assert marker.read_text() == before


def test_a_command_cannot_run_forever(machine):
    result = machine.run("run_command", {"command": f'{PYTHON} -c "import time; time.sleep(30)"', "timeout": 1})
    assert result["is_error"] and "after 1 seconds" in result["text"]


def test_long_output_keeps_its_end():
    text = _clean("start\n" + "x" * 50000 + "\nError: here")
    assert text.startswith("start") and text.endswith("Error: here") and len(text) < 8000
    assert _clean("10%\r50%\r100%\ndone") == "100%\ndone"


# Permission


def test_who_may_run_commands(machine):
    assert machine.mode == "ask" and machine.needs_approval("run_command") and not machine.needs_approval("write_file")
    assert "run_command" in names(machine.definitions(attended=True))
    assert "run_command" not in names(machine.definitions(attended=False))
    assert machine.run("run_command", {"command": "echo hi"}, attended=False)["is_error"]
    machine.set_mode("full")
    assert "run_command" in names(machine.definitions(attended=False)) and not machine.needs_approval("run_command")
    machine.set_mode("off")
    assert machine.definitions(True) == [] and machine.run("write_file", {"path": "a/b", "content": ""})["is_error"]


@pytest.fixture
def chat(make_manager, machine, tmp_path):
    def run(script, allowed=None, finish=None):
        manager = make_manager(script)
        if finish:
            stream = manager.backend.stream

            def cut(*args):
                for item in stream(*args):
                    yield Usage(10, 5, finish) if isinstance(item, Usage) and len(manager.backend.prompts) == 1 else item

            manager.backend.stream = cut
        registry = SimpleNamespace(describe_all=lambda: [], openai_tools=lambda: [], configs={})
        skills = SkillStore(tmp_path / "skills")
        tasks = TaskManager(manager, registry, skills, tmp_path / "tasks", machine)
        tools = ChatTools(manager, registry, skills, tasks, machine)
        approvals = Approvals(APPROVAL_TOOLS, machine.needs_approval)
        events = []
        for event in run_agent(manager, [{"role": "user", "content": "go"}], tools.definitions, tools.run, GenerationParams(),
                               threading.Event(), prepare=tools.inject, approvals=approvals):
            events.append(event)
            if event["type"] == "approval":
                threading.Timer(0.05, approvals.answer, (event["id"], allowed)).start()
        return events, manager

    return run


def results(events):
    return [e["text"] for e in events if e["type"] == "tool_result"]


@pytest.mark.parametrize("allowed", [True, False])
def test_the_user_decides_about_a_command(chat, allowed):
    events, _ = chat([call("run_command", command=f"{PYTHON} -c print(6*7)"), "Done."], allowed)
    asked = [e for e in events if e["type"] == "approval"]
    assert len(asked) == 1 and "print(6*7)" in asked[0]["arguments"]["command"]
    assert ("42" in results(events)[0]) is allowed


def test_full_access_does_not_ask(chat, machine):
    machine.set_mode("full")
    events, _ = chat([call("run_command", command=f"{PYTHON} -c print(6*7)"), "Done."])
    assert not [e for e in events if e["type"] == "approval"] and "42" in results(events)[0]


def test_a_cut_off_call_does_nothing(chat, machine):
    events, _ = chat([call("run_command", command="rm -rf build"), "Sorry."], True, finish="length")
    assert "cut off" in results(events)[0] and not [e for e in events if e["type"] == "approval"]


def test_the_same_command_runs_again_after_an_edit(chat, machine):
    machine.set_mode("full")
    run = call("run_command", command=f"{PYTHON} a.py", folder="app")
    write = lambda n: call("write_file", path="app/a.py", content=f"print('result', {n})")  # noqa: E731
    events, _ = chat([write(1), run, write(2), run, "Done."])
    assert "result 1" in results(events)[1] and "result 2" in results(events)[3]


def test_the_model_knows_the_rules(chat, machine):
    _, manager = chat(["ok"])
    assert "approves each command" in manager.backend.prompts[0][0]["content"]
    machine.set_mode("off")
    _, manager = chat(["ok"])
    assert "cannot run commands" in manager.backend.prompts[0][0]["content"]


# API


@pytest.fixture
def client(machine, tmp_path, monkeypatch):
    monkeypatch.setattr(secrets, "SECRETS_FILE", tmp_path / "secrets.json")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    app = FastAPI()
    app.include_router(machine_api.router)
    app.state.machine = machine
    return TestClient(app)


def test_mode_and_download(client, machine):
    machine.run("write_file", {"path": "app/main.py", "content": "print(1)"})
    (machine.root / "app" / "node_modules").mkdir()
    (machine.root / "app" / "node_modules" / "big.js").write_text("x")
    assert client.put("/api/machine", json={"mode": "full"}).json()["mode"] == "full"
    assert client.put("/api/machine", json={"mode": "root"}).status_code == 422
    assert [p["name"] for p in client.get("/api/machine").json()["projects"]] == ["app"]
    archive = zipfile.ZipFile(BytesIO(client.get("/api/machine/projects/app").content))
    assert archive.namelist() == ["app/main.py"]
    assert client.get("/api/machine/projects/..%2Fsecret").status_code == 404
    assert client.get("/api/machine/projects/nope").status_code == 404


def test_search_key_is_checked_and_never_shown(client, monkeypatch):
    monkeypatch.setattr(web, "tavily", lambda query, key: [])
    body = client.post("/api/machine/search-key", json={"key": " tvly-secret-1234 "})
    assert body.json()["search"] == {"source": "saved", "hint": "...1234"} and "secret" not in body.text
    assert secrets.search_key() == "tvly-secret-1234"
    assert client.delete("/api/machine/search-key").json()["search"]["source"] is None

    def refused(query, key):
        raise web.urllib.error.HTTPError("u", 401, "no", {}, None)

    monkeypatch.setattr(web, "tavily", refused)
    assert client.post("/api/machine/search-key", json={"key": "bad"}).status_code == 400
    assert secrets.search_key() is None


# Web


@pytest.fixture
def no_key(monkeypatch):
    monkeypatch.setattr(web.secrets, "search_key", lambda: None)


def test_a_blocked_search_says_so(no_key, monkeypatch):
    challenge = b'<div class="anomaly-modal__modal"></div>'
    found = json.dumps({"query": {"search": [{"title": "Ada Lovelace", "snippet": "<b>Ada</b> wrote"}]}}).encode()
    monkeypatch.setattr(web, "_open", lambda url, *a: challenge if "duckduckgo" in url else found)
    text = web.web_search("ada")["text"]
    assert "Wikipedia only" in text and "https://en.wikipedia.org/wiki/Ada_Lovelace" in text and "<b>" not in text


def test_search_results_link_to_the_page_itself(no_key, monkeypatch):
    page = b'<div class="result__body"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa">T</a></div>'
    monkeypatch.setattr(web, "_open", lambda url, *a: page)
    assert json.loads(web.web_search("x")["text"])[0]["link"] == "https://example.com/a"


@pytest.fixture
def site():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/away":
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{self.server.server_port}/")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"<title>Shop</title><script>bad()</script><main><p>Apples 3 TL</p><a href='/more'>More</a></main>")

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.mark.parametrize("url", ["http://localhost:8000/api/machine", "http://10.0.0.1/", "http://169.254.169.254/", "http://[::1]/", "http://[::ffff:127.0.0.1]/", "file:///etc/passwd"])
def test_private_addresses_cannot_be_read(url):
    assert web.read_web_page(url)["is_error"]


def test_pages_become_text_and_redirects_are_checked(site, monkeypatch):
    assert "not on the public internet" in web.read_web_page(site)["text"]
    checked = web._connect_public

    def connect(address, *args, **kwargs):
        if address[0] == "127.0.0.1":
            return web.socket.create_connection(address, 5)
        return checked(address, *args, **kwargs)

    monkeypatch.setattr(web, "_connect_public", connect)
    text = web.read_web_page(site)["text"]
    assert "Shop" in text and "Apples 3 TL" in text and f"More: {site}/more" in text and "bad()" not in text
    assert "not on the public internet" in web.read_web_page(f"{site}/away")["text"]
