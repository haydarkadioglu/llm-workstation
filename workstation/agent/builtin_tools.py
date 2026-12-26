import os

from ..telemetry import get_system_telemetry
from .web import read_web_page, web_search

WEB_SEARCH = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for current information, news or documentation. Then open the best results with read_web_page.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "The search query"}},
            "required": ["query"],
        },
    },
}

READ_WEB_PAGE = {
    "type": "function",
    "function": {
        "name": "read_web_page",
        "description": "Read a web page or online PDF as text, with the links on it. Use it to check facts instead of trusting search snippets.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The page's full address"},
                "start": {"type": "integer", "description": "Where to go on in a long page"},
            },
            "required": ["url"],
        },
    },
}

MACHINE_INFO = {
    "type": "function",
    "function": {
        "name": "machine_info",
        "description": "Read the machine you run on right now: GPU, memory, processor, disk, system, and how you are loaded.",
        "parameters": {"type": "object", "properties": {}},
    },
}


USE_SKILL = {
    "type": "function",
    "function": {
        "name": "use_skill",
        "description": "Read the full instructions of one of your skills before following it.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "The skill's name"}},
            "required": ["name"],
        },
    },
}


def _read_skill(skills, name: str) -> dict:
    try:
        skill = skills.get(name)
    except ValueError:
        skill = None
    if not skill:
        return {"is_error": True, "text": f"There is no skill '{name}'."}
    return {"is_error": False, "text": skill.instructions}


def machine_info(manager) -> dict:
    system = get_system_telemetry()
    lines = [
        f"GPU: {g['name']}, {g['used_vram'] / 1024:.1f} of {g['total_vram'] / 1024:.1f} GB in use" for g in system["gpus"]
    ] or ["GPU: none"]
    disk = system["disk"]
    lines += [
        f"RAM: {system['ram_used_gb']} of {system['ram_total_gb']} GB in use",
        f"Processor: {os.cpu_count()} logical cores",
        f"Disk: {disk['free_gb']} GB free of {disk['total_gb']} GB",
        f"System: {system['os']}, Python {system['python_version']}",
    ]
    backend = manager.backend
    if backend:
        lines.append(f"Model: {manager.model_id}, runs on {backend.device or 'unknown'}, context {backend.capabilities.context_length} tokens")
        if manager.tokens_per_sec:
            lines.append(f"Speed of the last answer: {manager.tokens_per_sec} tokens per second")
    return {"is_error": False, "text": "\n".join(lines)}


def tool_runner(manager, registry, skills=None):
    def run(name: str, arguments: dict) -> dict:
        if name == WEB_SEARCH["function"]["name"]:
            return web_search(arguments.get("query", ""))
        if name == READ_WEB_PAGE["function"]["name"]:
            return read_web_page(arguments.get("url", ""), arguments.get("start", 0))
        if name == MACHINE_INFO["function"]["name"]:
            return machine_info(manager)
        if skills and name == USE_SKILL["function"]["name"]:
            return _read_skill(skills, str(arguments.get("name", "")))
        return registry.call(name, arguments)

    return run
