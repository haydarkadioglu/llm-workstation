import os
import re
import platform
import shutil
import threading
import subprocess
import urllib.request
from typing import Optional

from .config import DATA_DIR

CLOUDFLARE_URL = None
_process: Optional[subprocess.Popen] = None

def download_cloudflared() -> Optional[str]:
    system = platform.system().lower()
    machine = platform.machine().lower()
    
    bin_name = "cloudflared"
    if system == "windows":
        bin_name = "cloudflared.exe"
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    elif system == "darwin":
        if "arm" in machine or "m1" in machine or "m2" in machine:
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-arm64"
        else:
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-amd64"
    elif system == "linux":
        if "arm" in machine or "aarch" in machine:
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64"
        else:
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    else:
        print(f"[Cloudflare] Unsupported OS/Platform: {system} {machine}")
        return None

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    bin_name = str(DATA_DIR / bin_name)
    if os.path.exists(bin_name):
        print(f"[Cloudflare] Found existing binary: {bin_name}")
        return bin_name

    print(f"[Cloudflare] Downloading {bin_name} from: {url}")
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req) as response:
            # Renamed when complete, or an interrupted download would be taken for the real thing.
            with open(bin_name + ".part", 'wb') as out_file:
                shutil.copyfileobj(response, out_file)
        os.replace(bin_name + ".part", bin_name)
        
        if system != "windows":
            os.chmod(bin_name, 0o755)
            
        print(f"[Cloudflare] Successfully downloaded: {os.path.abspath(bin_name)}")
        return os.path.abspath(bin_name)
    except Exception as e:
        print(f"[Cloudflare Error] Download failed: {e}")
        return None

def _announce(url: str, token: str) -> None:
    print("\n" + "=" * 80)
    print("[Cloudflare] TUNNEL READY")
    print(f"[Workstation] Open the app:  {url}/#access={token}")
    print(f"[Workstation] API base URL:  {url}/v1  (create a key in the API tab)")
    print("Anyone with the first link controls this workstation. Do not share it.")
    print("=" * 80 + "\n", flush=True)


def tunnel_command(bin_path: str, port: int, named: bool) -> list:
    if named:  # its public hostname points at this port in the Cloudflare dashboard
        return [bin_path, "tunnel", "--no-autoupdate", "run"]
    return [bin_path, "tunnel", "--no-autoupdate", "--url", f"http://localhost:{port}"]


def start_cloudflare_tunnel(port: int, access_token: str, tunnel_token: Optional[str] = None, public_url: Optional[str] = None):
    """A quick tunnel gets a new address every start. A tunnel token keeps your own address."""
    global CLOUDFLARE_URL, _process
    bin_path = download_cloudflared()
    if not bin_path:
        print("[Cloudflare] Cannot start tunnel: Binary not found or failed to download.")
        return

    cmd = tunnel_command(bin_path, port, bool(tunnel_token))
    # Through the environment, since other users can read a command line.
    env = {**os.environ, "TUNNEL_TOKEN": tunnel_token} if tunnel_token else None
    print(f"[Cloudflare] Starting tunnel with: {' '.join(cmd)}")
    
    try:
        creation_flags = subprocess.CREATE_NO_WINDOW if platform.system().lower() == "windows" else 0
        process = _process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=creation_flags,
            env=env,
        )
    except Exception as e:
        print(f"[Cloudflare Error] Process failed to spawn: {e}")
        return

    def parse_logs():
        global CLOUDFLARE_URL
        url_regex = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
        for line in iter(process.stdout.readline, ""):
            match = url_regex.search(line)
            if match and match.group(0) != CLOUDFLARE_URL and not tunnel_token:
                CLOUDFLARE_URL = match.group(0)
                _announce(CLOUDFLARE_URL, access_token)
        process.stdout.close()

    threading.Thread(target=parse_logs, daemon=True).start()
    if tunnel_token and public_url:
        CLOUDFLARE_URL = public_url.rstrip("/")
        _announce(CLOUDFLARE_URL, access_token)


def stop_cloudflare_tunnel() -> None:
    global CLOUDFLARE_URL, _process
    if _process and _process.poll() is None:
        _process.terminate()
    _process = None
    CLOUDFLARE_URL = None


def get_cloudflare_url() -> Optional[str]:
    return CLOUDFLARE_URL
