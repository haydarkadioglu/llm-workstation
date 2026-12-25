from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from ..documents import MAX_BYTES, extract

router = APIRouter()


@router.post("/api/files/extract")
async def extract_file(name: str, request: Request):
    """The raw file is the body. Nothing is stored, the text goes back to the chat."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BYTES:
            raise HTTPException(status_code=413, detail=f"Files can be up to {MAX_BYTES // 1024 ** 2} MB.")
    try:
        return await run_in_threadpool(extract, name, bytes(data))
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
