import os
import tempfile
import urllib.error
import zipfile
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from .. import secrets
from ..agent import web

router = APIRouter(prefix="/api/machine")


class ModePayload(BaseModel):
    mode: Literal["off", "ask", "full"]


class KeyPayload(BaseModel):
    key: str


def _describe(request: Request) -> dict:
    machine = request.app.state.machine
    return {
        "mode": machine.mode,
        "folder": str(machine.root),
        "projects": machine.projects(),
        "search": secrets.search_status(),
    }


@router.get("")
def describe(request: Request):
    return _describe(request)


@router.put("")
def set_mode(payload: ModePayload, request: Request):
    request.app.state.machine.set_mode(payload.mode)
    return _describe(request)


@router.get("/projects/{name}")
def download(name: str, request: Request):
    machine = request.app.state.machine
    handle, path = tempfile.mkstemp(suffix=".zip")
    try:
        with os.fdopen(handle, "wb") as file, zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False) as archive:
            for source, target in machine.project_files(name):
                archive.write(source, target)
    except FileNotFoundError:
        os.unlink(path)
        raise HTTPException(status_code=404, detail="There is no such project.")
    except BaseException:
        os.unlink(path)
        raise
    return FileResponse(path, filename=f"{name}.zip", background=BackgroundTask(os.unlink, path))


@router.post("/search-key")
def save_search_key(payload: KeyPayload, request: Request):
    key = payload.key.strip()
    try:
        web.tavily("test", key)
    except urllib.error.HTTPError as err:
        if err.code in (400, 401, 403):
            raise HTTPException(status_code=400, detail="Tavily rejected this key.")
        raise HTTPException(status_code=502, detail=f"Could not check the key: {err}")
    except (OSError, ValueError, KeyError) as err:
        raise HTTPException(status_code=502, detail=f"Could not reach Tavily: {err}")
    secrets.save_search_key(key)
    return _describe(request)


@router.delete("/search-key")
def delete_search_key(request: Request):
    secrets.save_search_key(None)
    return _describe(request)
