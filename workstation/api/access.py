import asyncio

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel

from ..access import COOKIE, is_local

router = APIRouter()
SESSION_DAYS = 30
FAILED_LOGIN_DELAY = 1.0


class LoginPayload(BaseModel):
    token: str


class KeyPayload(BaseModel):
    name: str = ""


@router.get("/api/auth/status")
def auth_status(request: Request):
    host = request.client.host if request.client else ""
    headers = dict(request.headers)
    return {"signed_in": request.app.state.access.has_session(headers) or is_local(host, headers)}


@router.post("/api/auth/login")
async def login(payload: LoginPayload, request: Request, response: Response):
    access = request.app.state.access
    if not access.is_owner_token(payload.token.strip()):
        await asyncio.sleep(FAILED_LOGIN_DELAY)
        raise HTTPException(status_code=401, detail="Wrong password.")
    secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    response.set_cookie(
        COOKIE, access.session, max_age=SESSION_DAYS * 86400, httponly=True, samesite="lax", secure=secure
    )
    return {"signed_in": True}


@router.post("/api/auth/logout")
def logout(response: Response):
    response.delete_cookie(COOKIE)
    return {"signed_in": False}


@router.get("/api/keys")
def list_keys(request: Request):
    return request.app.state.access.keys.describe()


@router.post("/api/keys")
def create_key(payload: KeyPayload, request: Request):
    return request.app.state.access.keys.create(payload.name)


@router.delete("/api/keys/{key_id}")
def revoke_key(key_id: str, request: Request):
    if not request.app.state.access.keys.revoke(key_id):
        raise HTTPException(status_code=404, detail="Key not found.")
    return {"status": "ok"}
