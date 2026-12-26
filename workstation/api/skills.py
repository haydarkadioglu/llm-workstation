import base64
import re
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

from ..agent.web import fetch
from ..skills.generate import draft_skill
from ..skills.store import Skill

router = APIRouter(prefix="/api/skills")


class SkillPayload(BaseModel):
    name: str
    description: str
    instructions: str


class DraftPayload(BaseModel):
    description: str
    current: Optional[SkillPayload] = None


class ImportPayload(BaseModel):
    filename: str = "skill.md"
    text: Optional[str] = None
    base64: Optional[str] = None
    url: Optional[str] = None


class EnabledPayload(BaseModel):
    enabled: bool


class LearningPayload(BaseModel):
    on: bool


GITHUB_PAGE = re.compile(r"https://github\.com/([^/]+/[^/]+)/blob/(.+)")


def _store(request: Request):
    return request.app.state.skills


def _skill_or_404(request: Request, name: str) -> Skill:
    try:
        skill = _store(request).get(name)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    if not skill:
        raise HTTPException(status_code=404, detail="Skill not found.")
    return skill


@router.get("")
def list_skills(request: Request):
    return _store(request).describe_all()


@router.get("/export")
def export_all(request: Request):
    headers = {"Content-Disposition": 'attachment; filename="skills.zip"'}
    return Response(_store(request).export_zip(), media_type="application/zip", headers=headers)


@router.get("/learning")
def learning(request: Request):
    return {"on": _store(request).learning}


@router.put("/learning")
def set_learning(payload: LearningPayload, request: Request):
    _store(request).learning = payload.on
    return {"on": payload.on}


@router.post("/draft")
def draft(payload: DraftPayload, request: Request):
    manager = request.app.state.manager
    if not manager.backend:
        raise HTTPException(status_code=503, detail="Load a chat model first.")
    current = Skill(**payload.current.model_dump()).to_markdown() if payload.current else None
    try:
        name = payload.current.name if payload.current else None
        skill = draft_skill(manager, payload.description, current, name)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=f"The model did not produce a usable skill: {err}")
    return vars(skill)


@router.post("/import")
def import_skills(payload: ImportPayload, request: Request):
    try:
        if payload.url:
            url = GITHUB_PAGE.sub(r"https://raw.githubusercontent.com/\1/\2", payload.url.strip())
            data, kind, final = fetch(url)
            if data[:2] == b"PK":
                skills = _store(request).import_zip(data)
            elif "html" in kind:
                raise ValueError("this is a web page. Link to the skill's .md or .zip file.")
            else:
                path = PurePosixPath(urlsplit(final).path)
                name = path.parent.name if path.name.lower() == "skill.md" else path.name
                skills = [_store(request).import_text(data.decode("utf-8"), f"{name or 'skill'}.md")]
        elif payload.base64:
            skills = _store(request).import_zip(base64.b64decode(payload.base64))
        else:
            skills = [_store(request).import_text(payload.text or "", payload.filename)]
    except Exception as err:
        raise HTTPException(status_code=400, detail=f"Could not import {payload.url or payload.filename}: {err}")
    return {"imported": [s.name for s in skills]}


@router.post("")
def save_skill(payload: SkillPayload, request: Request):
    try:
        return vars(_store(request).save(Skill(**payload.model_dump())))
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))


@router.get("/{name}")
def get_skill(name: str, request: Request):
    return vars(_skill_or_404(request, name))


@router.get("/{name}/download")
def download_skill(name: str, request: Request):
    skill = _skill_or_404(request, name)
    headers = {"Content-Disposition": f'attachment; filename="{skill.name}.md"'}
    return Response(skill.to_markdown(), media_type="text/markdown", headers=headers)


@router.post("/{name}/enabled")
def set_enabled(name: str, payload: EnabledPayload, request: Request):
    _skill_or_404(request, name)
    _store(request).set_enabled(name, payload.enabled)
    return {"status": "ok"}


@router.post("/{name}/undo")
def undo(name: str, request: Request):
    _skill_or_404(request, name)
    skill = _store(request).go_back(name)
    if not skill:
        raise HTTPException(status_code=409, detail="There is no earlier version.")
    return vars(skill)


@router.delete("/{name}")
def delete_skill(name: str, request: Request):
    _skill_or_404(request, name)
    _store(request).delete(name)
    return {"status": "ok"}
