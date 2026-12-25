import argparse
import os

import uvicorn

from workstation.config import DEFAULT_MODEL, Settings
from workstation.hub.download_worker import FAST_DOWNLOAD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM Workstation")
    parser.add_argument("--host", default="0.0.0.0", help="Binding host")
    parser.add_argument("--port", type=int, default=8000, help="Port to run the server on")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model to load on startup (repo id, org/repo/file.gguf or a local path)")
    parser.add_argument("--no-model", action="store_true", help="Start without loading a model")
    parser.add_argument("--no-tunnel", action="store_true", help="Disable the Cloudflare tunnel")
    parser.add_argument("--password", help="Password for opening the app from elsewhere (default: a random one, kept between runs)")
    parser.add_argument("--api-key", help="An API key that always works, so clients keep the same one on every run")
    parser.add_argument("--tunnel-token", default=os.environ.get("CLOUDFLARE_TUNNEL_TOKEN"), help="Token of your own Cloudflare tunnel, for an address that stays the same")
    parser.add_argument("--public-url", help="Address of your own tunnel, such as https://llm.example.com")
    parser.add_argument("--mcp-stdio", action="store_true", help="Serve MCP over stdio instead of HTTP")
    parser.add_argument("--fast-download", action="store_true", help="Use hf_xet for chat models: faster, but a paused download restarts")
    parser.add_argument("--no-gpu-setup", action="store_true", help="Do not rebuild llama-cpp-python when it lacks support for this machine's GPU")
    args = parser.parse_args()
    if args.tunnel_token and not args.public_url:
        parser.error("--tunnel-token also needs --public-url")
    return args


def run_stdio(model: str) -> None:
    from workstation.engine.manager import ModelManager
    from workstation.mcp.server import build_server

    manager = ModelManager()
    if model:
        manager.load(model)
    build_server(manager).run("stdio")


def main() -> None:
    args = parse_args()
    if args.fast_download:
        os.environ[FAST_DOWNLOAD] = "1"
    model = None if args.no_model else args.model
    if args.mcp_stdio:
        run_stdio(model)
        return

    from workstation.server import create_app

    settings = Settings(
        host=args.host,
        port=args.port,
        model=model,
        tunnel=not args.no_tunnel,
        password=args.password,
        api_key=args.api_key,
        tunnel_token=args.tunnel_token,
        public_url=args.public_url,
        cuda_setup=not args.no_gpu_setup,
    )
    try:
        app = create_app(settings)
    except ValueError as err:
        raise SystemExit(f"[Workstation] {err}")
    print(f"[Workstation] On this machine: http://localhost:{args.port}")
    if args.host not in ("127.0.0.1", "localhost"):
        print(f"[Workstation] From elsewhere:  http://<this machine's address>:{args.port}/#access={app.state.access.token}")
    # The access check relies on the real peer address, so uvicorn must not rewrite it.
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", proxy_headers=False)


if __name__ == "__main__":
    main()
