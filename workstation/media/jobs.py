"""Makes images and videos in the background, one after the other."""
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from PIL import Image
from pydantic import BaseModel, Field

from ..engine.diffusion import MAX_SEED, Cancelled
from ..engine.render import Clip, last_frame, render
from ..engine.video import encode_mp4
from .store import MediaStore

ACTIVE = ("queued", "running")
MAX_WAITING = 50
KEPT = 100
MAX_SCENES = 40
MAX_CLIPS = 100


class Making(BaseModel):
    """What is left out follows the loaded model's own defaults."""

    prompt: str = Field(min_length=1, max_length=5000)
    negative_prompt: str = ""
    steps: Optional[int] = Field(None, ge=1, le=200)
    guidance_scale: Optional[float] = Field(None, ge=0, le=50)
    width: Optional[int] = Field(None, ge=64, le=4096)
    height: Optional[int] = Field(None, ge=64, le=4096)
    seed: Optional[int] = Field(None, ge=0, le=MAX_SEED)
    fast: bool = False


class ImageRequest(Making):
    count: int = Field(1, ge=1, le=8)


class VideoRequest(Making):
    scenes: List[str] = Field([], max_length=MAX_SCENES)  # further prompts, each makes the next part
    frames: Optional[int] = Field(None, ge=1, le=1000)
    fps: Optional[int] = Field(None, ge=1, le=60)
    start_from: Optional[str] = None  # an image, or a video to go on from
    crossfade: float = Field(0, ge=0, le=5)


class Part(BaseModel):
    id: str
    start: float = Field(0, ge=0)
    end: Optional[float] = Field(None, gt=0)
    seconds: float = Field(3, gt=0, le=600)


class RenderRequest(BaseModel):
    clips: List[Part] = Field(min_length=1, max_length=MAX_CLIPS)
    crossfade: float = Field(0, ge=0, le=5)
    width: Optional[int] = Field(None, ge=64, le=4096)
    height: Optional[int] = Field(None, ge=64, le=4096)
    fps: Optional[float] = Field(None, ge=1, le=60)
    music: Optional[str] = None


REQUESTS = {"image": ImageRequest, "video": VideoRequest, "render": RenderRequest}


class MediaJobs:
    def __init__(self, manager, store: MediaStore):
        self.manager = manager
        self.store = store
        self.jobs = {}
        self.lock = threading.Lock()
        # Joining clips needs no GPU, so it does not wait for one.
        self.workers = {name: ThreadPoolExecutor(1, thread_name_prefix=f"media-{name}") for name in ("make", "render")}

    def submit(self, kind: str, request: BaseModel) -> dict:
        """Mistakes that can be seen right away are raised here, as ValueError."""
        if kind == "render":
            for part in request.clips:
                self.store.need(part.id, "video", "image")
            if request.music:
                self.store.need(request.music, "audio")
        else:
            self.manager.require_pipeline(kind)
        if kind == "video" and request.start_from:
            self.store.need(request.start_from, "image", "video")
            if not self.manager.video_facts()["starts_from_image"]:
                raise ValueError("The loaded video model starts from text only. Load one that can start from an image.")
        with self.lock:
            if sum(j["status"] in ACTIVE for j in self.jobs.values()) >= MAX_WAITING:
                raise ValueError("Too many jobs are waiting. Try again when some are done.")
            job = {
                "id": uuid.uuid4().hex[:12], "type": kind, "status": "queued", "progress": 0, "detail": "Waiting",
                "prompt": getattr(request, "prompt", "Joined video")[:500], "media": [], "error": None,
                "created": time.time(), "finished": None, "_cancel": threading.Event(), "_done": threading.Event(),
            }
            self.jobs[job["id"]] = job
            ended = [j["id"] for j in self.jobs.values() if j["status"] not in ACTIVE]
            for job_id in ended[: max(len(self.jobs) - KEPT, 0)]:
                del self.jobs[job_id]
        self.workers["render" if kind == "render" else "make"].submit(self._run, job, request)
        return self.view(job["id"])

    def view(self, job_id: str) -> Optional[dict]:
        job = self.jobs.get(job_id)
        if not job:
            return None
        shown = {k: v for k, v in job.items() if not k.startswith("_")}
        return {**shown, "media": [i for i in map(self.store.get, job["media"]) if i]}

    def all(self) -> List[dict]:
        with self.lock:
            return [self.view(job_id) for job_id in reversed(self.jobs)]

    def wait(self, job_id: str, seconds: float) -> Optional[dict]:
        job = self.jobs.get(job_id)
        if job:
            job["_done"].wait(seconds)
        return self.view(job_id)

    def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job or job["status"] not in ACTIVE:
            return False
        job["_cancel"].set()
        return True

    def stop(self) -> None:
        for job in list(self.jobs.values()):
            job["_cancel"].set()
        for worker in self.workers.values():
            worker.shutdown(wait=False, cancel_futures=True)

    def _run(self, job: dict, request: BaseModel) -> None:
        try:
            if job["_cancel"].is_set():
                raise Cancelled()
            job.update(status="running", detail="Starting")
            getattr(self, f"_{job['type']}")(job, request)
            job.update(status="completed", progress=100, detail="Done")
        except Cancelled:
            job.update(status="cancelled", detail="Cancelled")
        except Exception as err:
            print(f"[Media] {job['type']} failed: {err}")
            job.update(status="failed", error=str(err) or type(err).__name__, detail="Failed")
        job["finished"] = time.time()
        job["_done"].set()

    def _following(self, job: dict, part: int = 0, parts: int = 1, name: str = "") -> dict:
        def on_progress(step: int, total: int) -> None:
            job["progress"] = min(int((part + step / max(total, 1)) / parts * 100), 99)
            job["detail"] = f"{name}step {step} of {total}".capitalize()

        return {"on_progress": on_progress, "is_cancelled": job["_cancel"].is_set}

    def _image(self, job: dict, request: ImageRequest) -> None:
        options = request.model_dump(exclude={"count", "seed"})
        for index in range(request.count):
            seed = None if request.seed is None else (request.seed + index) % MAX_SEED
            name = f"image {index + 1} of {request.count}, " if request.count > 1 else ""
            image = self.manager.generate_image(**options, seed=seed, **self._following(job, index, request.count, name))
            job["media"].append(self.store.add_image(image, request.prompt, model=self.manager.model_id)["id"])

    def _start_image(self, media_id: Optional[str]) -> Optional[Image.Image]:
        if not media_id:
            return None
        item = self.store.need(media_id, "image", "video")
        if item["kind"] == "video":
            return last_frame(self.store.path(item))
        with Image.open(self.store.path(item)) as image:
            return image.convert("RGB")

    def _video(self, job: dict, request: VideoRequest) -> None:
        facts = self.manager.video_facts()
        fps = request.fps or facts["fps"]
        options = request.model_dump(exclude={"prompt", "scenes", "fps", "start_from", "crossfade"})
        prompts = [request.prompt] + [s for s in request.scenes if s.strip()]
        picture = self._start_image(request.start_from)
        continues = bool(request.start_from) and self.store.need(request.start_from)["kind"] == "video"
        clips = []
        for index, prompt in enumerate(prompts):
            name = f"scene {index + 1} of {len(prompts)}, " if len(prompts) > 1 else ""
            frames = self.manager.generate_clip(
                **options, prompt=prompt, image=picture, **self._following(job, index, len(prompts), name)
            )
            if facts["starts_from_image"]:
                picture = frames[-1]
            if continues and len(frames) > 1:
                frames = frames[1:]  # it repeats the picture the last clip ended with
            continues = facts["starts_from_image"]
            path = self.store.new_file(".mp4")
            encode_mp4(frames, fps, path)
            item = self.store.register(path, prompt, model=self.manager.model_id)
            job["media"].append(item["id"])
            clips.append(Clip(path))
        if len(clips) > 1:
            job["detail"] = "Joining the scenes"
            target = self.store.new_file(".mp4")
            render(clips, target, crossfade=request.crossfade, is_cancelled=job["_cancel"].is_set)
            job["media"].append(self.store.register(target, f"All scenes: {request.prompt}", joined=True)["id"])

    def _render(self, job: dict, request: RenderRequest) -> None:
        clips = [
            Clip(self.store.path(self.store.need(p.id, "video", "image")), p.start, p.end, p.seconds) for p in request.clips
        ]
        music = self.store.path(self.store.need(request.music, "audio")) if request.music else None
        target = self.store.new_file(".mp4")
        options = request.model_dump(exclude={"clips", "music"})
        render(clips, target, **options, music=music, **self._following(job))
        job["media"].append(self.store.register(target, "Joined video", joined=True)["id"])
