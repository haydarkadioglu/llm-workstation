"""Images and videos over HTTP. All of it is under /v1, so an API key opens it."""
import base64
import re
import time
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError

from ..media.jobs import REQUESTS, ImageRequest
from ..tunnel import get_cloudflare_url

router = APIRouter()
MAX_UPLOAD = 200 * 1024 * 1024
IMAGE_WAIT = 1800
SIZE = re.compile(r"(\d+)x(\d+)")


class OpenAIImages(BaseModel):
    """The OpenAI fields, plus the ones local models know."""

    prompt: str
    n: Optional[int] = 1
    size: Optional[str] = None
    response_format: Literal["url", "b64_json", None] = None
    negative_prompt: Optional[str] = ""
    steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    seed: Optional[int] = None
    fast: bool = False


def _with_url(item: dict, request: Request) -> dict:
    path = f"/media/{item['file']}"
    base = get_cloudflare_url() or str(request.base_url).rstrip("/")
    return {**item, "path": path, "url": f"{base}{path}"}


def _shown(job: dict, request: Request) -> dict:
    return {**job, "media": [_with_url(item, request) for item in job["media"]]}


def _submit(request: Request, kind: str, fields: dict) -> dict:
    try:
        return request.app.state.media_jobs.submit(kind, REQUESTS[kind](**fields))
    except ValidationError as err:
        first = err.errors()[0]
        raise HTTPException(status_code=400, detail=f"{'.'.join(map(str, first['loc']))}: {first['msg']}")
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))


def _count_use(request: Request) -> None:
    request.app.state.access.keys.record(getattr(request.state, "api_key_id", None), 0)


@router.post("/v1/images/generations")
def openai_images(payload: OpenAIImages, request: Request):
    """Answers when the pictures are ready, as the OpenAI API does."""
    size = SIZE.fullmatch(payload.size or "")
    fields = {
        "prompt": payload.prompt, "negative_prompt": payload.negative_prompt or "", "count": payload.n or 1,
        "steps": payload.steps, "guidance_scale": payload.guidance_scale, "seed": payload.seed, "fast": payload.fast,
        "width": int(size[1]) if size else None, "height": int(size[2]) if size else None,
    }
    jobs = request.app.state.media_jobs
    job = jobs.wait(_submit(request, "image", fields)["id"], IMAGE_WAIT)
    _count_use(request)
    if job["status"] != "completed":
        jobs.cancel(job["id"])
        raise HTTPException(status_code=500, detail=job["error"] or "The image was not finished.")
    if payload.response_format == "url":
        data = [{"url": _with_url(item, request)["url"]} for item in job["media"]]
    else:
        store = request.app.state.media
        data = [{"b64_json": base64.b64encode(store.path(item).read_bytes()).decode()} for item in job["media"]]
    return {"created": int(time.time()), "data": data}


@router.post("/v1/media/jobs/{kind}")
def start_job(kind: Literal["image", "video", "render"], payload: dict, request: Request):
    job = _submit(request, kind, payload)
    _count_use(request)
    return _shown(job, request)


@router.get("/v1/media/jobs")
def list_jobs(request: Request):
    return [_shown(job, request) for job in request.app.state.media_jobs.all()]


@router.get("/v1/media/jobs/{job_id}")
def get_job(job_id: str, request: Request):
    job = request.app.state.media_jobs.view(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="There is no such job.")
    return _shown(job, request)


@router.post("/v1/media/jobs/{job_id}/cancel")
def cancel_job(job_id: str, request: Request):
    if not request.app.state.media_jobs.cancel(job_id):
        raise HTTPException(status_code=409, detail="This job is not running.")
    return {"status": "ok"}


@router.get("/v1/media")
def list_media(request: Request, kind: Optional[Literal["image", "video", "audio"]] = None):
    return [_with_url(item, request) for item in request.app.state.media.all(kind)]


@router.post("/v1/media")
async def upload(name: str, request: Request):
    """The raw file is the body: a picture to start from, a clip, or music."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_UPLOAD:
            raise HTTPException(status_code=413, detail=f"Files can be up to {MAX_UPLOAD // 1024 ** 2} MB.")
    try:
        item = await run_in_threadpool(request.app.state.media.upload, name, bytes(data))
    except (ValueError, OSError) as err:
        raise HTTPException(status_code=400, detail=f"Could not read this file: {err}")
    return _with_url(item, request)


@router.delete("/v1/media/{media_id}")
def delete_media(media_id: str, request: Request):
    if not request.app.state.media.delete(media_id):
        raise HTTPException(status_code=404, detail="There is no such file.")
    return {"status": "ok"}


@router.get("/media/{name}")
def open_media(name: str, request: Request):
    path = request.app.state.media.file(name)
    if not path:
        raise HTTPException(status_code=404, detail="There is no such file.")
    return FileResponse(path, headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=86400"})
