"""This app as an MCP server. The one for API keys makes images and videos, the owner's can do everything."""
import io
import json
import threading
from typing import List, Optional

import anyio
from mcp.server.mcpserver import Image as McpImage
from mcp.server.mcpserver import MCPServer
from PIL import Image

from ..engine.base import GenerationParams, Usage
from ..engine.manager import ModelManager
from ..media.jobs import REQUESTS, MediaJobs, Part
from ..telemetry import get_system_telemetry
from ..tunnel import get_cloudflare_url

PREVIEW_EDGE = 768
IMAGE_WAIT = 80  # tunnels drop a call that stays silent for about 100 seconds
MAX_WAIT = 80
MEDIA_GUIDE = (
    "Makes images and videos with the model loaded on the user's LLM Workstation. Call media_status first to see "
    "what is loaded. Videos take minutes: start one, then call get_job until it is completed. For a longer video, "
    "give generate_video several scenes, or make clips one by one with start_from and put them together with render_video."
)


def _preview(path) -> McpImage:
    with Image.open(path) as image:
        small = image.convert("RGB")
    small.thumbnail((PREVIEW_EDGE, PREVIEW_EDGE))
    buffer = io.BytesIO()
    small.save(buffer, format="JPEG", quality=85)
    return McpImage(data=buffer.getvalue(), format="jpeg")


def add_media_tools(server: MCPServer, manager: ModelManager, jobs: MediaJobs, local_url: str) -> None:
    def link(item: dict) -> str:
        return f"{get_cloudflare_url() or local_url}/media/{item['file']}"

    def report(job: Optional[dict]) -> str:
        if not job:
            return "There is no such job."
        fields = {k: job[k] for k in ("id", "type", "status", "progress", "detail", "error") if job[k] is not None}
        fields["media"] = [describe(item) for item in job["media"]]
        return json.dumps(fields, ensure_ascii=False)

    def describe(item: dict) -> dict:
        kept = {k: item[k] for k in ("id", "kind", "prompt", "seconds", "width", "height", "fps", "joined") if k in item}
        return {**kept, "url": link(item)}

    def start(kind: str, **fields) -> dict:
        given = {k: v for k, v in fields.items() if v not in (None, "", 0) or k == "seed" and v is not None}
        return jobs.submit(kind, REQUESTS[kind](**given))

    @server.tool()
    def media_status() -> str:
        """Which image or video model is loaded, what it can do, and the jobs that are running."""
        state = manager.snapshot()
        kind = state["model_kind"]
        facts = {"model": state["current_model"], "kind": kind, "status": state["model_status"], "runs_on": state["device"]}
        if kind == "video":
            facts.update(manager.video_facts())
        elif kind != "image":
            facts["note"] = "No image or video model is loaded. The user can load one in the app, on the Images or Videos page."
        facts["jobs"] = [json.loads(report(j)) for j in jobs.all() if j["status"] in ("queued", "running")]
        facts["upload"] = (
            f"To send a picture, clip or music: POST the raw file to {get_cloudflare_url() or local_url}/v1/media?name=FILE "
            "with the same Authorization header as here. The answer has its id."
        )
        return json.dumps(facts, ensure_ascii=False)

    @server.tool()
    async def generate_image(
        prompt: str, negative_prompt: str = "", width: int = 0, height: int = 0, steps: int = 0, guidance_scale: float = 0,
        seed: Optional[int] = None, count: int = 1, fast: bool = False,
    ) -> list:
        """Make images with the loaded image model. Leave size, steps and guidance at 0 for the model's own defaults.
        fast is quicker and slightly less exact. Returns links and a small preview."""
        job = start(
            "image", prompt=prompt, negative_prompt=negative_prompt, width=width, height=height, steps=steps,
            guidance_scale=guidance_scale, seed=seed, count=count, fast=fast,
        )
        job = await anyio.to_thread.run_sync(jobs.wait, job["id"], IMAGE_WAIT)
        return [report(job)] + [_preview(jobs.store.path(item)) for item in job["media"]]

    @server.tool()
    def generate_video(
        prompt: str, scenes: List[str] = [], start_from: str = "", negative_prompt: str = "", frames: int = 0, fps: int = 0,
        width: int = 0, height: int = 0, steps: int = 0, guidance_scale: float = 0, seed: Optional[int] = None,
        crossfade: float = 0, fast: bool = False,
    ) -> str:
        """Start making a video and return the job at once. scenes: prompts for further parts, made one after the other and
        joined at the end. start_from: id of an image to animate, or of a video to continue from its last picture.
        Leave numbers at 0 for the model's own defaults."""
        return report(start(
            "video", prompt=prompt, scenes=scenes, start_from=start_from, negative_prompt=negative_prompt, frames=frames,
            fps=fps, width=width, height=height, steps=steps, guidance_scale=guidance_scale, seed=seed,
            crossfade=crossfade, fast=fast,
        ))

    @server.tool()
    def render_video(
        clips: List[Part], crossfade: float = 0, width: int = 0, height: int = 0, fps: float = 0, music: str = ""
    ) -> str:
        """Start joining clips and pictures into one video, in the given order, and return the job. Each clip has an id and
        optionally start and end in seconds, or seconds for how long a picture stays. music: id of an uploaded audio file.
        The clips' own sound is not kept."""
        return report(start(
            "render", clips=clips, crossfade=crossfade, width=width, height=height, fps=fps, music=music,
        ))

    @server.tool()
    async def get_job(job_id: str, wait_seconds: int = 50) -> str:
        """A job's progress, and its files when it is completed. Waits up to wait_seconds for it to end."""
        return report(await anyio.to_thread.run_sync(jobs.wait, job_id, min(max(wait_seconds, 0), MAX_WAIT)))

    @server.tool()
    def cancel_job(job_id: str) -> str:
        """Stop a job. Scenes that are already done stay."""
        return "Stopping." if jobs.cancel(job_id) else "This job is not running."

    @server.tool()
    def list_media(kind: str = "") -> str:
        """The newest images, videos and audio files with their ids. kind: image, video or audio."""
        return json.dumps([describe(item) for item in jobs.store.all(kind or None)[:50]], ensure_ascii=False)


def add_machine_tools(server: MCPServer, machine) -> None:
    """Nobody can approve a command here, so they need the setting that runs them without asking."""

    async def run(name: str, **arguments) -> str:
        cancel = threading.Event()
        try:
            result = await anyio.to_thread.run_sync(
                lambda: machine.run(name, arguments, cancel, attended=False), abandon_on_cancel=True
            )
        finally:
            cancel.set()  # a client that hangs up ends its command
        return f"Error: {result['text']}" if result["is_error"] else result["text"]

    @server.tool()
    async def run_command(command: str, folder: str = "", timeout: int = 90) -> str:
        """Run a shell command on the workstation's machine, for example ffmpeg or python. folder is inside the projects
        folder; generated images and videos are in the folder media. Needs "Run without asking" in the app's Settings.
        Through a tunnel, start work that takes over 90 seconds in smaller steps."""
        return await run("run_command", command=command, folder=folder, timeout=timeout)

    @server.tool()
    async def list_files(folder: str = "") -> str:
        """List the files in the projects folder, or in one folder of it."""
        return await run("list_files", folder=folder)

    @server.tool()
    async def read_file(path: str, start_line: int = 1) -> str:
        """Read a text file of a project."""
        return await run("read_file", path=path, start_line=start_line)

    @server.tool()
    async def write_file(path: str, content: str) -> str:
        """Create a file in a project or replace all of it."""
        return await run("write_file", path=path, content=content)

    @server.tool()
    async def edit_file(path: str, old_text: str, new_text: str) -> str:
        """Replace one part of a file. old_text must appear exactly once."""
        return await run("edit_file", path=path, old_text=old_text, new_text=new_text)


def build_media_server(manager: ModelManager, jobs: MediaJobs, local_url: str) -> MCPServer:
    server = MCPServer("llm-workstation-media", instructions=MEDIA_GUIDE, log_level="WARNING")
    add_media_tools(server, manager, jobs, local_url)
    return server


def build_server(manager: ModelManager, jobs: MediaJobs, machine, local_url: str) -> MCPServer:
    server = MCPServer("llm-workstation", instructions=MEDIA_GUIDE, log_level="WARNING")
    add_media_tools(server, manager, jobs, local_url)
    add_machine_tools(server, machine)

    @server.tool()
    def get_telemetry() -> str:
        """Current model status, GPU memory and RAM usage."""
        data = {**manager.snapshot(), "cloudflare_url": get_cloudflare_url(), "system": get_system_telemetry()}
        return json.dumps(data, indent=2)

    @server.tool()
    def load_model(model_id: str, kind: str = "text") -> str:
        """Load a Hugging Face model, e.g. Qwen/Qwen2.5-1.5B-Instruct or org/repo/file.gguf. kind: text, image or video.
        It replaces the model that is loaded now."""
        if kind not in ("text", "image", "video"):
            return "kind must be text, image or video."
        threading.Thread(target=manager.load, args=(model_id, None, kind), daemon=True).start()
        return f"Loading '{model_id}'. Poll get_telemetry for progress."

    @server.tool()
    def unload_model() -> str:
        """Unload the current model and free its memory."""
        manager.unload()
        return "Model unloaded."

    def _generate(prompt: str, temperature: float, max_tokens: int, image_base64: str) -> str:
        content = prompt
        if image_base64:
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_base64}},
            ]
        params = GenerationParams(temperature=temperature, max_tokens=max_tokens)
        stream = manager.stream([{"role": "user", "content": content}], None, params, threading.Event())
        return "".join(item for item in stream if not isinstance(item, Usage))

    @server.tool()
    async def generate(prompt: str, temperature: float = 0.7, max_tokens: int = 512, image_base64: str = "") -> str:
        """Generate text with the loaded chat model. Pass image_base64 when a vision model is loaded."""
        return await anyio.to_thread.run_sync(_generate, prompt, temperature, max_tokens, image_base64)

    return server
