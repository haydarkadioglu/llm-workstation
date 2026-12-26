import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from mcp.server.transport_security import TransportSecuritySettings

from .access import Access, AccessMiddleware
from .agent.approvals import Approvals
from .agent.chat_tools import APPROVAL_TOOLS, ChatTools
from .agent.machine import Machine
from .api import chat, drive, files, media, mcp, models, openai, system
from .api import access as access_api
from .api import store as store_api
from .api import machine as machine_api
from .api import skills as skills_api
from .api import tasks as tasks_api
from .config import Settings
from .engine.manager import ModelManager
from .hub.backup import AutoBackup
from .hub.transfer import TransferManager
from .mcp.registry import McpRegistry
from .mcp.server import build_media_server, build_server
from .media.jobs import MediaJobs
from .media.store import MediaStore
from .skills.store import SkillStore
from .tasks.runner import TaskManager
from .telemetry import close_telemetry
from .tunnel import start_cloudflare_tunnel, stop_cloudflare_tunnel

UI_DIR = Path(__file__).resolve().parent.parent / "ui"


def create_app(settings: Settings, registry: McpRegistry = None) -> FastAPI:
    access = Access(settings.password, settings.api_key)
    manager = ModelManager()
    registry = registry or McpRegistry()
    skills = SkillStore()
    machine = Machine()
    media_store = MediaStore(machine.root / "media")  # in the projects folder, so commands can use the files
    media_jobs = MediaJobs(manager, media_store)
    local_url = f"http://127.0.0.1:{settings.port}"
    mcp_server = build_server(manager, media_jobs, machine, local_url)
    media_server = build_media_server(manager, media_jobs, local_url)
    # Requests arrive through tunnels with arbitrary Host headers.
    security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    mcp_apps = [
        mcp_server.streamable_http_app(transport_security=security),
        media_server.streamable_http_app(streamable_http_path="/v1/mcp", transport_security=security),
    ]
    tasks = TaskManager(manager, registry, skills, machine=machine)
    auto_backup = AutoBackup()
    tasks.on_task_end = auto_backup.run_once

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        registry.start()
        tasks.start()
        auto_backup.start()
        if settings.tunnel:
            start_cloudflare_tunnel(settings.port, access.token, settings.tunnel_token, settings.public_url)
        if settings.cuda_setup:
            manager.cuda.start()
        if settings.model:
            def initial_load():
                time.sleep(1)
                manager.load(settings.model)

            threading.Thread(target=initial_load, daemon=True).start()
        async with mcp_server.session_manager.run(), media_server.session_manager.run():
            yield
        if manager.load_state == "waiting":
            manager.cancel_load()
        manager.cuda.stop()
        stop_cloudflare_tunnel()
        access.keys.flush()
        auto_backup.stop()
        tasks.stop()
        media_jobs.stop()
        registry.stop()
        manager.unload()
        close_telemetry()

    app = FastAPI(title="LLM Workstation", lifespan=lifespan)
    app.state.access = access
    app.state.manager = manager
    app.state.registry = registry
    app.state.skills = skills
    app.state.tasks = tasks
    app.state.chat_tools = ChatTools(manager, registry, skills, tasks, machine)
    app.state.approvals = Approvals(APPROVAL_TOOLS, machine.needs_approval)
    app.state.machine = machine
    app.state.media = media_store
    app.state.media_jobs = media_jobs
    app.state.transfers = TransferManager()
    app.state.auto_backup = auto_backup
    app.add_middleware(AccessMiddleware, access=access)
    # Added last, so it is outermost and browsers can read refusals too.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    openai.install_error_format(app)
    for module in (access_api, system, models, store_api, drive, chat, files, openai, media, mcp, skills_api, tasks_api, machine_api):
        app.include_router(module.router)
    for mcp_app in mcp_apps:
        app.router.routes.extend(mcp_app.routes)
    app.mount("/", StaticFiles(directory=UI_DIR, html=True), name="ui")
    return app
