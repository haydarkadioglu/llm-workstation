"""Making images and videos. The models are stand-ins, ffmpeg is real."""
import io
import json
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

pytest.importorskip("imageio_ffmpeg")

from workstation.config import Settings
from workstation.engine import diffusion, video
from workstation.engine.render import Clip, last_frame, probe, render
from workstation.mcp.registry import McpRegistry
from workstation.media.jobs import MediaJobs, VideoRequest
from workstation.media.store import MediaStore
from workstation.server import create_app

SIZE = (64, 48)


def picture(color, size=SIZE):
    return Image.new("RGB", size, color)


def color_at(image):
    red, green, blue = image.convert("RGB").resize((1, 1)).getpixel((0, 0))
    return max((red, "red"), (green, "green"), (blue, "blue"))[1]


class ImageModel:
    components, seen = {}, None

    def __init__(self):
        self.seen, self.hold = [], None

    def __call__(self, prompt, num_inference_steps=4, width=64, height=48, generator=None, callback_on_step_end=None):
        self.seen.append(dict(prompt=prompt, steps=num_inference_steps, size=(width, height), seed=generator.initial_seed()))
        for step in range(num_inference_steps):
            if self.hold:
                self.hold.wait(5)
            callback_on_step_end(self, step, 0, {})
        return SimpleNamespace(images=[picture("red", (width, height))])


class VideoModel:
    """Paints the clip in the colour its prompt names."""

    components = {}

    def __init__(self):
        self.starts = []

    def __call__(self, prompt, image=None, num_frames=8, num_inference_steps=2, width=64, height=48, generator=None, callback_on_step_end=None):
        self.starts.append(image and color_at(image))
        for step in range(num_inference_steps):
            callback_on_step_end(self, step, 0, {})
        return SimpleNamespace(frames=[[picture(prompt, (width, height))] * num_frames])


class TextOnlyVideo(VideoModel):
    def __call__(self, prompt, num_frames=8, num_inference_steps=2, generator=None, callback_on_step_end=None):
        return super().__call__(prompt, None, num_frames, num_inference_steps, 64, 48, generator, callback_on_step_end)


@pytest.fixture
def studio(make_manager, tmp_path):
    def build(kind, model):
        manager = make_manager([])
        manager.backend, manager.pipeline, manager.pipeline_kind = None, model, kind
        return MediaJobs(manager, MediaStore(tmp_path / "media", tmp_path / "media.json"))

    return build


def finish(jobs, job):
    return jobs.wait(job["id"], 30)


def frames_of(path):
    import imageio.v2 as imageio

    with imageio.get_reader(str(path), format="FFMPEG") as reader:
        return [Image.fromarray(frame) for frame in reader]


# Joining


@pytest.fixture
def clips(tmp_path):
    paths = []
    for color in ("red", "blue"):
        path = tmp_path / f"{color}.mp4"
        video.encode_mp4([picture(color)] * 16, 8, path)
        paths.append(path)
    return paths


def test_clips_are_joined_in_order(clips, tmp_path):
    target = tmp_path / "out.mp4"
    render([Clip(clips[0]), Clip(clips[1], start=0.5, end=1.5)], target)
    info, frames = probe(target), frames_of(target)
    assert info["seconds"] == pytest.approx(3, abs=0.2) and (info["width"], info["height"]) == SIZE and info["fps"] == 8
    assert color_at(frames[0]) == "red" and color_at(frames[-1]) == "blue"
    assert color_at(last_frame(target)) == "blue"


def test_joining_keeps_brightness(tmp_path):
    clip, target = tmp_path / "gray.mp4", tmp_path / "out.mp4"
    video.encode_mp4([picture((128, 128, 128))] * 8, 8, clip)
    render([Clip(clip), Clip(clip)], target)
    frames = frames_of(target)
    assert len(frames) == 16 and 110 < frames[3].getpixel((5, 5))[0] < 145


def test_crossfade_pictures_and_music(clips, tmp_path):
    import wave

    still, music, target = tmp_path / "still.png", tmp_path / "music.wav", tmp_path / "out.mp4"
    picture("green", (200, 100)).save(still)
    with wave.open(str(music), "wb") as sound:
        sound.setnchannels(1), sound.setsampwidth(2), sound.setframerate(8000), sound.writeframes(b"\1\0" * 8000)
    render([Clip(clips[0]), Clip(still, seconds=2), Clip(clips[1])], target, crossfade=0.5, music=music)
    assert probe(target)["seconds"] == pytest.approx(5, abs=0.3)
    assert color_at(frames_of(target)[20]) == "green"


def test_bad_parts_are_explained(clips, tmp_path):
    with pytest.raises(ValueError, match="lasts 2.0 seconds"):
        render([Clip(clips[0], start=5)], tmp_path / "out.mp4")


def test_a_stopped_render_leaves_nothing(clips, tmp_path):
    target = tmp_path / "out.mp4"
    with pytest.raises(diffusion.Cancelled):
        render([Clip(clips[0])] + [Clip(clips[1])] * 60, target, width=1920, height=1080, fps=60, is_cancelled=lambda: True)
    assert not target.exists()


# Models


def test_options_left_out_follow_the_model(studio):
    model = ImageModel()
    jobs = studio("image", model)
    from workstation.media.jobs import ImageRequest

    job = finish(jobs, jobs.submit("image", ImageRequest(prompt="a", count=2, seed=7, guidance_scale=3)))
    assert job["status"] == "completed" and len(job["media"]) == 2
    assert [s["seed"] for s in model.seen] == [7, 8]
    assert model.seen[0]["steps"] == 4 and model.seen[0]["size"] == (64, 48)


@pytest.mark.parametrize(
    "sizes, free, place", [([6, 4], 40, "gpu"), ([20, 15], 40, "parts"), ([60, 5], 40, "layers"), ([], 40, "gpu")]
)
def test_large_models_share_the_gpu_with_ram(sizes, free, place):
    assert diffusion.choose_placement(sizes, free) == place


def test_scenes_continue_from_each_other_and_are_joined(studio):
    model = VideoModel()
    jobs = studio("video", model)
    job = finish(jobs, jobs.submit("video", VideoRequest(prompt="red", scenes=["green", "blue"])))
    assert job["status"] == "completed", job["error"]
    assert model.starts == [None, "red", "green"]
    assert len(job["media"]) == 4 and job["media"][-1]["joined"]
    frames = frames_of(jobs.store.path(job["media"][-1]))
    assert len(frames) == 8 + 7 + 7  # the repeated picture is left out
    assert [color_at(frames[i]) for i in (0, 11, 21)] == ["red", "green", "blue"]

    more = finish(jobs, jobs.submit("video", VideoRequest(prompt="red", start_from=job["media"][-1]["id"])))
    assert more["status"] == "completed" and model.starts[-1] == "blue"


def test_a_text_only_model_says_so(studio):
    model = TextOnlyVideo()
    jobs = studio("video", model)
    image = jobs.store.add_image(picture("red"))
    with pytest.raises(ValueError, match="text only"):
        jobs.submit("video", VideoRequest(prompt="red", start_from=image["id"]))
    job = finish(jobs, jobs.submit("video", VideoRequest(prompt="red", scenes=["blue"])))
    assert job["status"] == "completed" and len(frames_of(jobs.store.path(job["media"][-1]))) == 16


def test_start_pictures_get_a_size_the_models_accept():
    assert diffusion.fit_image(picture("red", (4000, 3000)), None, None).size == (736, 544)
    assert diffusion.fit_image(picture("red", (4000, 3000)), 832, 480).size == (832, 480)


# API


@pytest.fixture
def serve(tmp_path, monkeypatch):
    from workstation.media import store as store_module

    monkeypatch.setattr(store_module, "INDEX_FILE", tmp_path / "media.json")
    monkeypatch.setenv("LLM_WORKSTATION_PROJECTS", str(tmp_path / "projects"))

    def build(kind=None, model=None):
        app = create_app(Settings(model=None, tunnel=False), McpRegistry(tmp_path / "mcp.json"))
        manager = app.state.manager
        manager.pipeline, manager.pipeline_kind, manager.model_id = model, kind, model and "org/model"
        return app

    return build


def wait_for(client, job, headers=None):
    for _ in range(200):
        job = client.get(f"/v1/media/jobs/{job['id']}", headers=headers).json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.05)
    raise AssertionError(job)


def test_openai_image_request(serve):
    client = TestClient(serve("image", ImageModel()))
    body = client.post("/v1/images/generations", json={"prompt": "x", "size": "128x64", "n": 1, "model": "any"}).json()
    import base64

    assert Image.open(io.BytesIO(base64.b64decode(body["data"][0]["b64_json"]))).size == (128, 64)
    link = client.post("/v1/images/generations", json={"prompt": "x", "response_format": "url"}).json()["data"][0]["url"]
    reply = client.get(link)
    assert reply.headers["content-type"] == "image/png" and reply.headers["x-content-type-options"] == "nosniff"
    assert client.get("/v1/models").json()["data"][0]["kind"] == "image"


def test_requests_that_cannot_work_are_refused(serve):
    client = TestClient(serve())
    reply = client.post("/v1/media/jobs/video", json={"prompt": "x"})
    assert reply.status_code == 400 and "No video model" in reply.json()["error"]["message"]
    assert client.post("/v1/media/jobs/render", json={"clips": [{"id": "nope"}]}).status_code == 400
    assert client.post("/v1/media/jobs/render", json={"clips": []}).status_code == 400
    assert client.post("/v1/media?name=x.exe", content=b"MZ").status_code == 400
    assert client.post("/v1/media?name=x.mp4", content=b"#EXTM3U\n/etc/passwd").status_code == 400
    assert client.get("/v1/media").json() == []


def test_upload_render_and_delete(serve, clips):
    client = TestClient(serve())
    ids = [client.post(f"/v1/media?name={p.name}", content=p.read_bytes()).json()["id"] for p in clips]
    job = client.post("/v1/media/jobs/render", json={"clips": [{"id": i} for i in ids], "crossfade": 0.5}).json()
    job = wait_for(client, job)
    assert job["status"] == "completed", job["error"]
    made = job["media"][0]
    part = client.get(made["path"], headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    assert client.delete(f"/v1/media/{made['id']}").status_code == 200
    assert client.get(made["path"]).status_code == 404


def test_only_listed_files_are_served(serve):
    app = serve()
    client = TestClient(app)
    root = app.state.media.root
    root.mkdir(parents=True)
    (root / f"{'a' * 24}.png").write_bytes(b"x")
    for name in (f"{'a' * 24}.png", "..%2Fsecrets.json", "index.html"):
        assert client.get(f"/media/{name}").status_code == 404


def test_a_job_can_be_stopped(serve):
    model = ImageModel()
    model.hold = threading.Event()
    client = TestClient(serve("image", model))
    job = client.post("/v1/media/jobs/image", json={"prompt": "x"}).json()
    waiting = client.post("/v1/media/jobs/image", json={"prompt": "y"}).json()
    client.post(f"/v1/media/jobs/{job['id']}/cancel")
    client.post(f"/v1/media/jobs/{waiting['id']}/cancel")
    model.hold.set()
    assert wait_for(client, job)["status"] == "cancelled" and wait_for(client, waiting)["status"] == "cancelled"
    assert len(model.seen) == 1


# MCP


class Mcp:
    """Speaks the protocol by hand, as a client on another computer would."""

    def __init__(self, client, path, token):
        self.client, self.path = client, path
        self.headers = {"Authorization": f"Bearer {token}", "Accept": "application/json, text/event-stream"}
        start = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
        reply = self.send("initialize", start)
        self.status = reply.status_code
        if self.status == 200:
            self.headers["mcp-session-id"] = reply.headers["mcp-session-id"]
            client.post(path, json={"jsonrpc": "2.0", "method": "notifications/initialized"}, headers=self.headers)

    def send(self, method, params):
        return self.client.post(self.path, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, headers=self.headers)

    def ask(self, method, **params):
        text = self.send(method, params).text
        data = next(line[5:] for line in text.splitlines() if line.startswith("data:") and '"result"' in line)
        return json.loads(data)["result"]

    def call(self, name, **arguments):
        return self.ask("tools/call", name=name, arguments=arguments)


@pytest.mark.real_access
def test_an_api_key_opens_the_media_tools_and_nothing_more(serve):
    app = serve("image", ImageModel())
    key = app.state.access.keys.create("agent")["key"]
    with TestClient(app) as client:
        assert Mcp(client, "/mcp", key).status == 401
        assert Mcp(client, "/v1/mcp", "sk-lw-wrong").status == 401
        remote = Mcp(client, "/v1/mcp", key)
        tools = {t["name"] for t in remote.ask("tools/list")["tools"]}
        assert {"generate_image", "generate_video", "render_video", "get_job"} <= tools
        assert not tools & {"run_command", "write_file", "load_model"}
        result = remote.call("generate_image", prompt="x")
        assert [c["type"] for c in result["content"]] == ["text", "image"]
        path = json.loads(result["content"][0]["text"])["media"][0]["url"].split("/media/")[1]
        assert client.get(f"/media/{path}").status_code == 200  # the link needs no key
        assert client.get("/v1/media").status_code == 401


@pytest.mark.real_access
def test_the_owner_can_make_scenes_and_run_commands(serve, monkeypatch):
    app = serve("video", VideoModel())
    monkeypatch.setattr(app.state.machine, "settings_file", app.state.machine.root / "machine.json")
    monkeypatch.setattr(app.state.machine, "_python_env", lambda: app.state.machine.root / "bin")
    with TestClient(app) as client:
        owner = Mcp(client, "/mcp", app.state.access.token)
        job = json.loads(owner.call("generate_video", prompt="red", scenes=["blue"])["content"][0]["text"])
        job = json.loads(owner.call("get_job", job_id=job["id"], wait_seconds=30)["content"][0]["text"])
        assert job["status"] == "completed" and len(job["media"]) == 3
        clips = [{"id": m["id"], "end": 0.5} for m in job["media"][:2]]
        job = json.loads(owner.call("render_video", clips=clips)["content"][0]["text"])
        job = json.loads(owner.call("get_job", job_id=job["id"], wait_seconds=30)["content"][0]["text"])
        assert job["media"][0]["seconds"] == pytest.approx(1, abs=0.2)
        assert "not allowed" in owner.call("run_command", command="echo hello")["content"][0]["text"]
        app.state.machine.set_mode("full")
        assert "hello" in owner.call("run_command", command="echo hello")["content"][0]["text"]
