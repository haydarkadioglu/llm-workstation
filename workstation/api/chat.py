import threading
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ..agent.loop import DEFAULT_MAX_STEPS, run_agent
from ..agent.summary import ChatSummary
from ..config import DATA_DIR, read_json, write_json
from ..engine.base import GenerationParams
from ..engine.template import asks_about_image
from .streaming import HEARTBEAT, HEARTBEAT_FRAME, HEARTBEAT_SECONDS, iterate_in_thread, sse

router = APIRouter()
CHATS_DIR = DATA_DIR / "chats"


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Any = ""


class SavedSummary(BaseModel):
    text: str
    covered: int = Field(ge=0)


class ChatPayload(BaseModel):
    messages: List[ChatMessage]
    summary: Optional[SavedSummary] = None
    system_prompt: Optional[str] = None
    agent_mode: bool = False
    max_steps: int = DEFAULT_MAX_STEPS
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    min_p: float = 0.05
    repeat_penalty: float = 1.1
    max_tokens: int = 1024
    seed: Optional[int] = None
    stop: List[str] = []


@router.post("/api/chat")
async def chat(payload: ChatPayload, request: Request):
    manager = request.app.state.manager
    chat_tools = request.app.state.chat_tools
    approvals = request.app.state.approvals
    if not manager.backend:
        raise HTTPException(status_code=503, detail="No chat model is loaded.")

    messages: List[Dict[str, Any]] = []
    if payload.system_prompt:
        messages.append({"role": "system", "content": payload.system_prompt})
    messages.extend(m.model_dump() for m in payload.messages)

    if asks_about_image(messages) and not manager.backend.capabilities.vision:
        raise HTTPException(status_code=400, detail="This model cannot see images. Load a vision model, such as Qwen2 VL.")

    tools_on = payload.agent_mode
    tools = chat_tools.definitions if tools_on else []
    params = GenerationParams(
        temperature=payload.temperature,
        top_p=payload.top_p,
        top_k=payload.top_k,
        min_p=payload.min_p,
        repeat_penalty=payload.repeat_penalty,
        max_tokens=payload.max_tokens,
        seed=payload.seed,
        stop=payload.stop,
    )
    cancel = threading.Event()
    summary = ChatSummary(manager, **payload.summary.model_dump()) if payload.summary else ChatSummary(manager)

    async def events():
        try:
            async for event in iterate_in_thread(
                lambda: run_agent(
                    manager,
                    messages,
                    tools,
                    lambda name, arguments: chat_tools.run(name, arguments, cancel),
                    params,
                    cancel,
                    payload.max_steps,
                    lambda history: chat_tools.inject(history, tools_on),
                    approvals,
                    summary,
                ),
                cancel,
                HEARTBEAT_SECONDS,
            ):
                yield HEARTBEAT_FRAME if event is HEARTBEAT else sse(event)
        except Exception as err:
            yield sse({"type": "error", "message": str(err)})

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


class ApprovalPayload(BaseModel):
    allowed: bool


@router.post("/api/chat/approval/{ticket}")
def answer_approval(ticket: str, payload: ApprovalPayload, request: Request):
    if not request.app.state.approvals.answer(ticket, payload.allowed):
        raise HTTPException(status_code=404, detail="This request is no longer waiting.")
    return {"status": "ok"}


def _chat_path(chat_id: str):
    if not chat_id.replace("-", "").isalnum():
        raise HTTPException(status_code=400, detail="Invalid chat id.")
    return CHATS_DIR / f"{chat_id}.json"


_summaries: Dict[str, tuple] = {}


def _summary(path) -> Optional[dict]:
    """Chats can hold whole images, so an unchanged file is not read again for its title."""
    try:
        stamp = path.stat().st_mtime_ns
    except FileNotFoundError:
        return None
    known = _summaries.get(str(path))
    if known and known[0] == stamp:
        return known[1]
    chat_data = read_json(path, None)
    if not chat_data:
        return None
    summary = {k: chat_data.get(k) for k in ("id", "title", "updated")}
    _summaries[str(path)] = (stamp, summary)
    return summary


@router.get("/api/chats")
def list_chats():
    summaries = [s for s in map(_summary, CHATS_DIR.glob("*.json")) if s]
    return sorted(summaries, key=lambda c: c.get("updated") or 0, reverse=True)


@router.get("/api/chats/{chat_id}")
def get_chat(chat_id: str):
    chat_data = read_json(_chat_path(chat_id), None)
    if chat_data is None:
        raise HTTPException(status_code=404, detail="Chat not found.")
    return chat_data


@router.put("/api/chats/{chat_id}")
def save_chat(chat_id: str, chat_data: Dict[str, Any]):
    write_json(_chat_path(chat_id), {**chat_data, "id": chat_id})
    return {"status": "ok"}


class RenamePayload(BaseModel):
    title: str


@router.post("/api/chats/{chat_id}/title")
def rename_chat(chat_id: str, payload: RenamePayload):
    chat_data = get_chat(chat_id)
    title = payload.title.strip()[:80]
    if not title:
        raise HTTPException(status_code=400, detail="A title cannot be empty.")
    write_json(_chat_path(chat_id), {**chat_data, "title": title})
    return {"title": title}


@router.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str):
    _chat_path(chat_id).unlink(missing_ok=True)
    return {"status": "ok"}
