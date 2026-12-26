import asyncio
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple, Union

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..agent.context import MIN_ANSWER_ROOM, ContextOverflow, fit_context
from ..agent.loop import FAKE_RESULT_MARKERS, TOOL_TEMPERATURE
from ..agent.tool_format import StreamParser, ToolCall, legacy_messages
from ..engine.base import GenerationParams, Usage
from ..engine.manager import ModelManager
from ..engine.template import asks_about_image, text_of
from .chat import ChatMessage
from .streaming import HEARTBEAT, HEARTBEAT_FRAME, HEARTBEAT_SECONDS, iterate_in_thread, sse

router = APIRouter()


DEFAULT_MAX_TOKENS = 4096
MUST_CALL = "You must answer with a tool call."


class ApiError(HTTPException):
    def __init__(self, status_code: int, message: str, code: Optional[str] = None):
        super().__init__(status_code, message)
        self.code = code


class CompletionRequest(BaseModel):
    """Everything is optional in the way clients mean it: many send null for "default"."""

    model_config = ConfigDict(extra="ignore")
    model: Optional[str] = None
    messages: List[ChatMessage]
    tools: Optional[List[dict]] = None
    tool_choice: Any = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    repeat_penalty: Optional[float] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    seed: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    stream: Optional[bool] = False
    stream_options: Optional[dict] = None


@dataclass
class Prompt:
    messages: List[dict]
    template_tools: Optional[List[dict]]
    tools: Optional[List[dict]]
    params: GenerationParams


def _or(value, default):
    return default if value is None else value


def _params(req: CompletionRequest, has_tools: bool) -> GenerationParams:
    """What the client sets wins. The defaults with tools are the ones that keep calls reliable."""
    stop = [req.stop] if isinstance(req.stop, str) else list(req.stop or [])
    return GenerationParams(
        temperature=_or(req.temperature, TOOL_TEMPERATURE if has_tools else 0.7),
        top_p=_or(req.top_p, 0.9),
        top_k=_or(req.top_k, 40),
        min_p=_or(req.min_p, 0.05),
        repeat_penalty=_or(req.repeat_penalty, 1.0 if has_tools else 1.1),
        max_tokens=req.max_completion_tokens or req.max_tokens or DEFAULT_MAX_TOKENS,
        seed=req.seed,
        stop=stop + FAKE_RESULT_MARKERS if has_tools else stop,
    )


def _chosen_tools(req: CompletionRequest) -> Tuple[Optional[List[dict]], bool]:
    """The tools to offer, and whether one has to be called."""
    choice = req.tool_choice
    if not req.tools or choice == "none":
        return None, False
    if isinstance(choice, dict):
        name = (choice.get("function") or {}).get("name")
        chosen = [t for t in req.tools if t.get("function", {}).get("name") == name]
        if not chosen:
            raise ApiError(400, f"tool_choice names '{name}', which is not in tools.")
        return chosen, True
    return req.tools, choice == "required"


def _clean_messages(raw: List[ChatMessage]) -> List[dict]:
    """Chat templates expect one system message, first, and know nothing of 'developer'."""
    system: List[str] = []
    rest: List[dict] = []
    names = {}
    for message in (m.model_dump() for m in raw):
        if message["role"] in ("system", "developer"):
            if not rest:
                system.append(text_of(message["content"]))
                continue
            message["role"] = "system"
        for call in message.get("tool_calls") or []:
            names[call.get("id")] = call["function"]["name"]
        if message["role"] == "tool" and not message.get("name"):
            message["name"] = names.get(message.get("tool_call_id"), "tool")
        rest.append(message)
    return ([{"role": "system", "content": "\n\n".join(system)}] if system else []) + rest


def _append_system(messages: List[dict], text: str) -> List[dict]:
    if messages and messages[0]["role"] == "system":
        return [{**messages[0], "content": f"{messages[0]['content']}\n\n{text}"}] + messages[1:]
    return [{"role": "system", "content": text}] + messages


def _prepare(manager: ModelManager, req: CompletionRequest) -> Prompt:
    """Everything that can be refused, done before a streamed response has begun."""
    if not req.messages:
        raise ApiError(400, "messages must not be empty.")
    tools, must_call = _chosen_tools(req)
    messages = _clean_messages(req.messages)
    params = _params(req, bool(tools))
    capabilities = manager.backend.capabilities
    if asks_about_image(messages) and not capabilities.vision:
        raise ApiError(400, "The loaded model cannot see images. Load a vision model.")
    if must_call:
        messages = _append_system(messages, MUST_CALL)
    native = capabilities.tools
    if tools and not native:
        messages = legacy_messages(messages, tools)
    template_tools = tools if native else None
    limit = capabilities.context_length
    fitted, used, _ = fit_context(messages, template_tools, manager.count_tokens, limit, params.max_tokens)
    if used + MIN_ANSWER_ROOM > limit:
        raise ApiError(400, str(ContextOverflow(used, limit)), "context_length_exceeded")
    return Prompt(fitted, template_tools, tools, params)


def _generate(manager: ModelManager, prompt: Prompt, cancel: threading.Event):
    """Yields ('text' | 'thinking', str), ('call', ToolCall), then ('usage', Usage)."""
    parser = StreamParser(prompt.tools)
    usage = Usage()
    for item in manager.stream(prompt.messages, prompt.template_tools, prompt.params, cancel):
        if isinstance(item, Usage):
            usage = item
        else:
            yield from parser.feed(item)
    yield from parser.finish()
    for call in parser.calls:
        yield "call", call
    if not parser.calls:
        for error in parser.errors:  # better a visible failure than an empty answer
            yield "text", error
    yield "usage", usage


def _usage_dict(usage: Usage) -> dict:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
    }


def _finish_reason(usage: Usage, has_calls: bool) -> str:
    if has_calls:
        return "tool_calls"
    return "length" if usage.finish_reason == "length" else "stop"


async def _cancel_on_disconnect(request: Request, cancel: threading.Event) -> None:
    while not await request.is_disconnected():
        await asyncio.sleep(1)
    cancel.set()


async def _complete(manager: ModelManager, prompt: Prompt, base: dict, request: Request, record: Callable) -> dict:
    cancel = threading.Event()
    watcher = asyncio.create_task(_cancel_on_disconnect(request, cancel))
    collected = {"text": "", "thinking": ""}
    calls: List[ToolCall] = []
    usage = Usage()
    try:
        async for kind, value in iterate_in_thread(lambda: _generate(manager, prompt, cancel), cancel):
            if kind == "call":
                calls.append(value)
            elif kind == "usage":
                usage = value
            else:
                collected[kind] += value
    except Exception as err:
        raise ApiError(500, str(err))
    finally:
        watcher.cancel()
    record(usage)
    message: dict = {"role": "assistant", "content": collected["text"] or None}
    if collected["thinking"]:
        message["reasoning_content"] = collected["thinking"]
    if calls:
        message["tool_calls"] = [c.to_message() for c in calls]
    return {
        **base,
        "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": _finish_reason(usage, bool(calls))}],
        "usage": _usage_dict(usage),
    }


async def _stream(manager: ModelManager, prompt: Prompt, base: dict, include_usage: bool, record: Callable):
    def packet(delta: dict, finish: Optional[str] = None) -> str:
        return sse({
            **base,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })

    cancel = threading.Event()
    calls = 0
    usage = Usage()
    yield packet({"role": "assistant", "content": ""})
    try:
        async for item in iterate_in_thread(lambda: _generate(manager, prompt, cancel), cancel, HEARTBEAT_SECONDS):
            if item is HEARTBEAT:
                yield HEARTBEAT_FRAME
                continue
            kind, value = item
            if kind == "text":
                yield packet({"content": value})
            elif kind == "thinking":
                yield packet({"reasoning_content": value})
            elif kind == "call":
                yield packet({"tool_calls": [{"index": calls, **value.to_message()}]})
                calls += 1
            else:
                usage = value
    except Exception as err:
        yield sse({"error": {"message": str(err), "type": "server_error"}})
        yield "data: [DONE]\n\n"
        return
    record(usage)
    yield packet({}, _finish_reason(usage, calls > 0))
    if include_usage:
        yield sse({**base, "object": "chat.completion.chunk", "choices": [], "usage": _usage_dict(usage)})
    yield "data: [DONE]\n\n"


def _model_entry(manager: ModelManager) -> dict:
    entry = {"id": manager.model_id, "object": "model", "created": 0, "owned_by": "llm-workstation"}
    if manager.backend:
        return {**entry, "kind": "text", "context_length": manager.backend.capabilities.context_length}
    return {**entry, "kind": manager.pipeline_kind}


@router.get("/v1/models")
def list_models(request: Request):
    manager = request.app.state.manager
    return {"object": "list", "data": [_model_entry(manager)] if manager.model_id else []}


@router.get("/v1/models/{model_id:path}")
def get_model(model_id: str, request: Request):
    manager = request.app.state.manager
    if not manager.model_id or manager.model_id != model_id:
        raise ApiError(404, f"The model '{model_id}' is not loaded.", "model_not_found")
    return _model_entry(manager)


@router.post("/v1/chat/completions")
async def chat_completions(req: CompletionRequest, request: Request):
    """Answers with whichever model is loaded, so a client's model name may be stale."""
    manager = request.app.state.manager
    if not manager.backend:
        loading = manager.load_state in ("preparing", "downloading", "loading")
        message = "The model is still loading. Try again shortly." if loading else "No model loaded. Load a model first."
        raise ApiError(503, message)
    prompt = await run_in_threadpool(_prepare, manager, req)
    base = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time()), "model": manager.model_id}
    key_id = getattr(request.state, "api_key_id", None)

    def record(usage: Usage) -> None:
        request.app.state.access.keys.record(key_id, usage.prompt_tokens + usage.completion_tokens)

    if req.stream:
        include_usage = bool((req.stream_options or {}).get("include_usage"))
        return StreamingResponse(
            _stream(manager, prompt, base, include_usage, record),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )
    return await _complete(manager, prompt, base, request, record)


def install_error_format(app: FastAPI) -> None:
    """OpenAI clients read errors from error.message, the UI reads them from detail."""

    def body(status: int, message: str, code: Optional[str] = None) -> JSONResponse:
        kind = "server_error" if status >= 500 else "invalid_request_error"
        return JSONResponse({"error": {"message": message, "type": kind, "param": None, "code": code}}, status_code=status)

    async def on_http_error(request: Request, err: StarletteHTTPException):
        if request.url.path.startswith("/v1/"):
            return body(err.status_code, str(err.detail), getattr(err, "code", None))
        return await http_exception_handler(request, err)

    async def on_invalid(request: Request, err: RequestValidationError):
        if request.url.path.startswith("/v1/"):
            first = err.errors()[0]
            return body(400, f"{'.'.join(map(str, first['loc'][1:]))}: {first['msg']}")
        return await request_validation_exception_handler(request, err)

    app.add_exception_handler(StarletteHTTPException, on_http_error)
    app.add_exception_handler(RequestValidationError, on_invalid)
