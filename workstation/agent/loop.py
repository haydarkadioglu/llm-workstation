import json
import threading
from dataclasses import replace
from typing import Callable, Iterator, List, Optional

from ..engine.base import GenerationParams, Usage
from ..engine.manager import ModelManager
from .approvals import Approvals
from .context import MIN_ANSWER_ROOM, ContextOverflow, clip_tool_result, fit_context
from .summary import ChatSummary
from .tool_format import StreamParser, ToolCall, legacy_messages, with_tool_guidance

DEFAULT_MAX_STEPS = 10
TOOL_TEMPERATURE = 0.2
# Some models carry on and invent the tool's answer themselves.
FAKE_RESULT_MARKERS = ["<tool_response>"]

CUT_OFF = (
    "This call was cut off at the answer's token limit, so nothing was done. "
    "Make a shorter one: write large files in parts, with write_file and then edit_file."
)

ToolRunner = Callable[[str, dict], dict]


def _tool_params(params: GenerationParams) -> GenerationParams:
    """Sampling that keeps calls reliable.

    Measured with Qwen 2.5 1.5B: 3/10 runs called the tool at temperature 0.7, 9/10 at 0.2.
    A repeat penalty also works against JSON, which is full of repeated punctuation.
    """
    return replace(
        params,
        temperature=min(params.temperature, TOOL_TEMPERATURE),
        repeat_penalty=1.0,
        stop=params.stop + FAKE_RESULT_MARKERS,
    )


def _assistant_message(text: str, thinking: str, calls: List[ToolCall]) -> dict:
    message = {"role": "assistant", "content": text}
    if thinking:
        message["thinking"] = thinking
    if calls:
        message["tool_calls"] = [c.to_message() for c in calls]
    return message


def _run_call(call: ToolCall, known: set, run_tool: ToolRunner) -> dict:
    if call.error:
        return {"is_error": True, "text": call.error}
    if call.name not in known:
        return {"is_error": True, "text": f"Unknown tool '{call.name}'. Available tools: {', '.join(sorted(known))}"}
    try:
        return run_tool(call.name, call.arguments)
    except Exception as err:
        return {"is_error": True, "text": f"Tool failed: {err}"}


def _generate_step(
    manager: ModelManager,
    messages: List[dict],
    tools: Optional[List[dict]],
    params: GenerationParams,
    cancel: threading.Event,
    parser: StreamParser,
    collected: dict,
) -> Iterator[dict]:
    for item in manager.stream(messages, tools, params, cancel):
        if isinstance(item, Usage):
            collected["usage"] = item
            continue
        for kind, text in parser.feed(item):
            collected[kind] += text
            yield {"type": "token" if kind == "text" else "thinking", "text": text}
    for kind, text in parser.finish():
        collected[kind] += text
        yield {"type": "token" if kind == "text" else "thinking", "text": text}


def run_agent(
    manager: ModelManager,
    messages: List[dict],
    tools: List[dict],
    run_tool: ToolRunner,
    params: GenerationParams,
    cancel: threading.Event,
    max_steps: int = DEFAULT_MAX_STEPS,
    prepare: Callable[[List[dict]], List[dict]] = lambda messages: messages,
    approvals: Optional[Approvals] = None,
    summary: Optional[ChatSummary] = None,
) -> Iterator[dict]:
    """Generate, execute any tool calls and repeat until the model answers.

    `tools` may be a function, read on every step so that tools gained mid-run are usable.
    `prepare` rewrites the messages before each step without touching the history.
    `summary` stands in for the oldest messages once the chat fills the context.
    """
    history = list(messages)
    capabilities = manager.backend.capabilities
    seen: dict = {}
    usage = Usage()
    written = 0
    first_token = None
    tools_spent = False
    if manager.lock.locked():
        yield {"type": "waiting"}

    for step in range(max_steps + 1):
        current = tools() if callable(tools) else tools
        native = capabilities.tools or not current
        known = {t["function"]["name"] for t in current}
        # Last round has no tools, which forces a written answer out of the model.
        active = current if step < max_steps and not tools_spent else None
        template_tools = active if native else None

        def prompt() -> List[dict]:
            shown = prepare(summary.view(history) if summary else history)
            if active and native:
                return with_tool_guidance(shown)
            return legacy_messages(shown, active) if active else shown

        prompt_messages = prompt()
        if summary:
            size = (capabilities.context_length, params.max_tokens)
            if summary.is_due(manager.count_tokens(prompt_messages, template_tools), *size):
                yield {"type": "summarizing"}
                if summary.extend(history, *size, cancel):
                    yield {"type": "summary", "text": summary.text, "covered": summary.covered}
                    prompt_messages = prompt()

        fitted, used, dropped = fit_context(
            prompt_messages, template_tools, manager.count_tokens, capabilities.context_length, params.max_tokens
        )
        if used + MIN_ANSWER_ROOM > capabilities.context_length:
            raise ContextOverflow(used, capabilities.context_length)
        yield {"type": "context", "used": used, "limit": capabilities.context_length, "dropped": dropped}

        parser = StreamParser(active)
        collected = {"text": "", "thinking": ""}
        step_params = _tool_params(params) if active else params
        yield from _generate_step(manager, fitted, template_tools, step_params, cancel, parser, collected)

        usage = collected.get("usage", usage)
        written += usage.completion_tokens
        first_token = usage.first_token_sec if first_token is None else first_token
        calls = parser.calls
        calls.extend(ToolCall(f"call_invalid_{i}", "invalid_tool_call", {}, error=e) for i, e in enumerate(parser.errors))
        if usage.finish_reason == "length":
            # Half a file or half a command can do real harm, even when it can be parsed.
            for call in calls:
                call.error = CUT_OFF
        # Models batch dependent calls and invent the arguments they cannot know yet
        # (a price lookup for a made-up SKU), so only the first runs. The result reminds it of
        # the others, since it tends to announce the next step and stop otherwise.
        postponed = sorted({c.name for c in calls[1:]})
        calls = calls[:1]
        # A rescued call sits inside prose that would read as a second call on the next turn.
        text = "" if parser.rescued else collected["text"]
        assistant = _assistant_message(text, collected["thinking"], calls)
        history.append(assistant)
        yield {"type": "message", "message": assistant}

        if cancel.is_set() or not calls:
            break

        repeated = False
        for call in calls:
            signature = (call.name, json.dumps(call.arguments, sort_keys=True))
            yield {"type": "tool_call", "id": call.id, "name": call.name, "arguments": call.arguments}
            if signature in seen:
                repeated = True
                result = {"is_error": False, "text": f"{seen[signature]}\n(Same call as before, answer with this result.)"}
            else:
                allowed = True
                if approvals and not call.error and approvals.needed(call.name):
                    ticket = approvals.open()
                    yield {"type": "approval", "id": ticket, "tool_call_id": call.id, "name": call.name, "arguments": call.arguments}
                    allowed = approvals.wait(ticket, cancel)
                if allowed:
                    result = _run_call(call, known, run_tool)
                else:
                    result = {"is_error": True, "text": "The user did not allow this. Do not try again."}
                if result.get("changes"):
                    seen.clear()  # running the tests again after an edit is not a repeat
                if not result["is_error"]:  # a failed call may be worth one more try
                    seen[signature] = result["text"]
            text = clip_tool_result(result["text"], capabilities.context_length)
            ui = result.get("ui")
            yield {"type": "tool_result", "id": call.id, "name": call.name, "is_error": result["is_error"], "text": text, "ui": ui}
            content = text
            if postponed:
                content += f"\n\nOnly one call runs at a time. Now call {', '.join(postponed)} using this result."
            tool_message = {
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.name,
                "content": content,
                "is_error": result["is_error"],
                "ui": ui,
            }
            history.append(tool_message)
            yield {"type": "message", "message": tool_message}
            if cancel.is_set():
                break
        if cancel.is_set():
            break
        if repeated:
            tools_spent = True

    yield {
        "type": "done",
        "finish_reason": "cancelled" if cancel.is_set() else usage.finish_reason,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": written,
        "tokens_per_sec": usage.tokens_per_sec,
        "first_token_sec": first_token or 0.0,
        "model": manager.model_id,
    }
