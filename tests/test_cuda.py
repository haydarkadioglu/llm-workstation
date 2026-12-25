import sys
import threading
import time

import pytest

from workstation.engine import cuda
from workstation.engine.manager import ModelManager
from workstation.hub import cache


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A Linux machine with a GPU, the CUDA toolkit and a CPU build. Nothing real is installed."""
    script = {"code": "print('[1/4] a'); print('[4/4] b')", "supported": [False, True], "started": 0}

    def command():
        script["started"] += 1
        return [sys.executable, "-c", script["code"]]

    monkeypatch.setattr(cuda.sys, "platform", "linux")
    monkeypatch.setattr(cuda, "free_vram_each_mb", lambda: [40000.0])
    monkeypatch.setattr(cuda, "LOG_FILE", tmp_path / "build.log")
    monkeypatch.setattr(cuda, "_supported", lambda: script["supported"].pop(0))
    monkeypatch.setattr(cuda, "_command", command)
    monkeypatch.setattr(cuda.shutil, "which", lambda *a, **k: "/usr/local/cuda/bin/nvcc")
    return script


def run():
    setup = cuda.CudaSetup()
    setup.start()
    assert setup.wait(20)
    return setup


def test_a_cpu_build_is_replaced(machine):
    setup = run()
    assert setup.state == "done" and setup.progress == 100
    assert "[4/4] b" in cuda.LOG_FILE.read_text()


def test_a_gpu_build_is_left_alone(machine):
    machine["supported"] = [True]
    setup = run()
    assert (setup.state, setup.message, machine["started"]) == ("idle", "", 0)


def test_machines_without_a_gpu_or_linux_are_left_alone(machine, monkeypatch):
    monkeypatch.setattr(cuda, "free_vram_each_mb", lambda: [])
    assert run().state == "idle"
    monkeypatch.setattr(cuda, "free_vram_each_mb", lambda: [40000.0])
    monkeypatch.setattr(cuda.sys, "platform", "win32")
    assert run().state == "idle"
    assert machine["started"] == 0


@pytest.mark.parametrize("code,supported,reason", [("import sys; sys.exit(1)", [False], "error"), ("", [False, False], "still has no GPU")])
def test_a_failed_build_is_explained(machine, code, supported, reason):
    machine.update(code=code, supported=supported)
    setup = run()
    assert setup.state == "failed" and reason in setup.message and "CPU" in setup.message


def test_a_missing_toolkit_is_explained(machine, monkeypatch):
    monkeypatch.setattr(cuda.shutil, "which", lambda *a, **k: None)
    setup = run()
    assert setup.state == "failed" and "nvcc" in setup.message and machine["started"] == 0


def test_closing_the_app_stops_the_build(machine):
    machine["code"] = "import time; time.sleep(60)"
    setup = cuda.CudaSetup()
    setup.start()
    while not setup._process:
        time.sleep(0.01)
    setup.stop()
    assert setup.wait(10) and setup.state == "idle"


def test_the_real_command_builds_only_this_package(monkeypatch):
    command = cuda._command()
    assert command[:4] == [sys.executable, "-m", "pip", "install"]
    assert {"--force-reinstall", "--no-deps", "--no-cache-dir", "--no-binary"} <= set(command)
    assert command[-1].startswith("llama-cpp-python")
    monkeypatch.setenv("CMAKE_ARGS", "-DX=1")
    assert cuda._environment()["CMAKE_ARGS"] == "-DX=1 -DGGML_CUDA=on"


@pytest.fixture
def waiting(request, monkeypatch, tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(b"x")
    loads = []

    class Backend:
        def __init__(self, *args):
            loads.append(args)

        def close(self):
            pass

    monkeypatch.setattr("workstation.engine.gguf.GgufBackend", Backend)
    monkeypatch.setattr("workstation.engine.manager._save_model_settings", lambda *a: None)
    monkeypatch.setattr("workstation.engine.manager.saved_model_settings", lambda m: {})
    manager = ModelManager()
    manager.cuda._finished.clear()
    monkeypatch.setattr(manager, "_download", lambda *a: {"path": str(path), "size_mb": 1})
    thread = threading.Thread(target=manager.load, args=(str(path) if getattr(request, "param", "") == "local" else "a/b/m.gguf",))
    thread.start()
    for _ in range(500):
        if manager.load_state == "waiting":
            break
        time.sleep(0.01)
    assert manager.load_state == "waiting" and not loads
    yield manager, loads, thread
    manager.cuda._finished.set()
    thread.join(5)


def test_a_gguf_model_waits_for_the_build(waiting):
    manager, loads, thread = waiting
    manager.cuda._finished.set()
    thread.join(5)
    assert len(loads) == 1 and manager.status == "Ready" and manager.load_state == "idle"


@pytest.mark.parametrize("waiting", ["repo", "local"], indirect=True)
def test_the_wait_can_be_cancelled(waiting, monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "_cache_dirs", lambda: [tmp_path / "hub"])
    manager, loads, thread = waiting
    assert manager.cancel_load()
    thread.join(5)
    assert not loads and manager.load_state == "idle" and manager.model_id is None
    assert (tmp_path / "m.gguf").exists()
