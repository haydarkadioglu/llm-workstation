"""Turns an uploaded file into text the model can read."""
import io
import zipfile
from xml.etree import ElementTree

MAX_BYTES = 20 * 1024 * 1024
MAX_DOCX_XML = 50 * 1024 * 1024
CHARS_PER_TOKEN = 3.5
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("This PDF is password protected.")
    text = "\n\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()
    if not text:
        raise ValueError("This PDF holds no text. It is probably a scan, attach its pages as images instead.")
    return text


def _docx(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if archive.getinfo("word/document.xml").file_size > MAX_DOCX_XML:
            raise ValueError("This document is too large.")
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    return "\n".join("".join(t.text or "" for t in p.iter(f"{WORD}t")) for p in root.iter(f"{WORD}p"))


def _plain(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    if b"\x00" in data[:8192]:
        raise ValueError("This file type cannot be read. Use text, code, CSV, PDF, DOCX or an image.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1254", errors="replace")  # older Turkish and Western files


def extract(name: str, data: bytes) -> dict:
    if len(data) > MAX_BYTES:
        raise ValueError(f"Files can be up to {MAX_BYTES // 1024 ** 2} MB.")
    kind = name.lower().rsplit(".", 1)[-1]
    reader = {"pdf": _pdf, "docx": _docx}.get(kind, _plain)
    try:
        text = reader(data).strip()
    except ValueError:
        raise
    except Exception as err:  # parsers fail in many ways on damaged files
        raise ValueError(f"Could not read this file: {err}")
    if not text:
        raise ValueError("This file is empty.")
    return {"name": name, "text": text, "tokens": int(len(text) / CHARS_PER_TOKEN) + 1}
