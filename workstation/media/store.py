"""Keeps the pictures, clips and music that were made or uploaded."""
import io
import re
import secrets as random
import threading
import time
from pathlib import Path
from typing import List, Optional

from PIL import Image

from ..config import DATA_DIR, read_json, write_json
from ..engine.render import probe

INDEX_FILE = DATA_DIR / "media.json"
FILE_NAME = re.compile(r"[0-9a-f]{24}\.(png|mp4|webm|mp3|wav|m4a)")
KINDS = {".png": "image", ".mp4": "video", ".webm": "video", ".mp3": "audio", ".wav": "audio", ".m4a": "audio"}
PICTURES = (".jpg", ".jpeg", ".webp", ".png")


class MediaStore:
    """Files carry a long random name, which is all that is needed to open one. That way a link works
    in a browser or an agent without a key."""

    def __init__(self, root: Path, index: Path = None):
        self.root = Path(root)
        self.index = Path(index) if index else INDEX_FILE
        self.lock = threading.Lock()
        self.items = read_json(self.index, {})

    def new_file(self, extension: str) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root / f"{random.token_hex(12)}{extension}"

    def register(self, path: Path, prompt: str = "", **facts) -> dict:
        item = {
            "id": path.stem, "file": path.name, "kind": KINDS[path.suffix], "prompt": prompt[:500],
            "created": time.time(), **probe(path), **facts,
        }
        with self.lock:
            self.items[item["id"]] = item
            write_json(self.index, self.items)
        return item

    def add_image(self, image: Image.Image, prompt: str = "", **facts) -> dict:
        path = self.new_file(".png")
        image.save(path, format="PNG")
        return self.register(path, prompt, **facts)

    def upload(self, name: str, data: bytes) -> dict:
        extension = Path(name).suffix.lower()
        if extension in PICTURES:
            with Image.open(io.BytesIO(data)) as image:
                return self.add_image(image.convert("RGB"), Path(name).name, uploaded=True)
        if extension not in KINDS:
            raise ValueError(f"Use one of these file types: {', '.join(sorted({*KINDS, *PICTURES}))}.")
        path = self.new_file(extension)
        path.write_bytes(data)
        try:
            return self.register(path, Path(name).name, uploaded=True)
        except Exception:
            path.unlink(missing_ok=True)
            raise

    def get(self, media_id: str) -> Optional[dict]:
        item = self.items.get(str(media_id))
        return item if item and self.file(item["file"]) else None

    def need(self, media_id: str, *kinds: str) -> dict:
        item = self.get(media_id)
        if not item:
            raise ValueError(f"There is no media with the id '{media_id}'.")
        if kinds and item["kind"] not in kinds:
            raise ValueError(f"'{media_id}' is {item['kind']}, but {' or '.join(kinds)} is needed here.")
        return item

    def path(self, item: dict) -> Path:
        return self.root / item["file"]

    def file(self, name: str) -> Optional[Path]:
        """Only files listed here. The folder is open to the model's own file tools, links included."""
        if not FILE_NAME.fullmatch(name) or name.split(".")[0] not in self.items:
            return None
        path = self.root / name
        return path if path.is_file() and not path.is_symlink() else None

    def all(self, kind: Optional[str] = None) -> List[dict]:
        found = [i for i in list(self.items.values()) if (not kind or i["kind"] == kind) and self.file(i["file"])]
        return sorted(found, key=lambda i: i["created"], reverse=True)

    def delete(self, media_id: str) -> bool:
        item = self.get(media_id)
        if not item:
            return False
        with self.lock:
            self.path(item).unlink(missing_ok=True)
            self.items.pop(media_id, None)
            write_json(self.index, self.items)
        return True
