"""Gives llama.cpp GPU support. pip installs a build for the CPU, so on a machine with an NVIDIA
GPU the app rebuilds it at startup. The rest of the app stays usable meanwhile."""
import importlib
import importlib.metadata
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import List, Optional

from ..config import DATA_DIR
from ..telemetry import free_vram_each_mb

PACKAGE = "llama-cpp-python"
LOG_FILE = DATA_DIR / "cuda_build.log"
TOOLKIT = "/usr/local/cuda/bin"
STEP = re.compile(r"\[(\d+)/(\d+)\]")
CHECK = "import sys, llama_cpp; sys.exit(0 if llama_cpp.llama_supports_gpu_offload() else 3)"


def _supported() -> bool:
    """Asked in another process: once this one has imported the old build, it is stuck with it."""
    return subprocess.run([sys.executable, "-c", CHECK], capture_output=True).returncode == 0


def _search_path() -> str:
    return os.pathsep.join([os.environ.get("PATH", ""), TOOLKIT])


def _command() -> List[str]:
    try:
        wanted = f"{PACKAGE}=={importlib.metadata.version(PACKAGE)}"
    except importlib.metadata.PackageNotFoundError:
        wanted = PACKAGE
    # pip replaces the working build only after the new one has compiled. -v shows the compiler's steps.
    return [
        sys.executable, "-m", "pip", "install", "-v", "--force-reinstall", "--no-deps", "--no-cache-dir",
        "--no-binary", PACKAGE, wanted,
    ]


def _environment() -> dict:
    options = f"{os.environ.get('CMAKE_ARGS', '')} -DGGML_CUDA=on".strip()
    return {**os.environ, "CMAKE_ARGS": options, "PATH": _search_path(), "PYTHONUNBUFFERED": "1"}


class CudaSetup:
    def __init__(self):
        self.state = "idle"  # idle | building | done | failed
        self.message = ""
        self.progress = 0
        self.started = 0.0
        self._process: Optional[subprocess.Popen] = None
        self._stopping = False
        self._finished = threading.Event()
        self._finished.set()

    def start(self) -> None:
        if not sys.platform.startswith("linux") or not free_vram_each_mb():
            return
        self.state = "building"
        self.message = "Checking GPU support for GGUF models..."
        self.started = time.time()
        self._finished.clear()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            if _supported():
                self.state, self.message = "idle", ""
            elif not shutil.which("nvcc", path=_search_path()):
                self._fail("The CUDA toolkit (nvcc) is missing on this machine.")
            else:
                self._build()
        except Exception as err:
            self._fail(str(err))
        finally:
            self._finished.set()

    def _build(self) -> None:
        self.message = "Installing GPU support for GGUF models. This takes several minutes, once per machine or Colab session."
        print(f"[GPU] {self.message} Details: {LOG_FILE}")
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "w", encoding="utf-8") as log:
            self._process = subprocess.Popen(
                _command(), env=_environment(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", start_new_session=True,
            )
            if self._stopping:
                self.stop()
            for line in self._process.stdout:
                log.write(line)
                log.flush()
                step = STEP.search(line)
                if step and int(step[2]):
                    self.progress = min(int(step[1]) * 100 // int(step[2]), 99)
        code = self._process.wait()
        if self._stopping:
            self.state, self.message = "idle", ""
        elif code:
            self._fail(f"The build stopped with an error. See {LOG_FILE} on the server.")
        elif not _supported():
            self._fail(f"The build finished, but it still has no GPU support. See {LOG_FILE} on the server.")
        else:
            importlib.invalidate_caches()
            self.progress = 100
            self.state, self.message = "done", "GPU support for GGUF models is installed."
            print(f"[GPU] {self.message}")

    def _fail(self, reason: str) -> None:
        self.state = "failed"
        self.message = f"GPU support could not be installed, so GGUF models run on the CPU. {reason}"
        print(f"[GPU] {self.message}")

    def wait(self, seconds: float) -> bool:
        """True once there is nothing left to wait for."""
        return self._finished.wait(seconds)

    def stop(self) -> None:
        self._stopping = True
        process = self._process
        if process and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)  # pip and the compilers it started
            except (AttributeError, OSError):
                process.terminate()

    def snapshot(self) -> dict:
        return {
            "state": self.state,
            "message": self.message,
            "progress": self.progress,
            "minutes": int((time.time() - self.started) / 60) if self.state == "building" else 0,
        }
