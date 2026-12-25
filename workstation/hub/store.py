"""The model store: live searches on Hugging Face, cut down to models this app can run.

Nothing is kept. Every search asks again, and only for one short page.
"""
import re
from typing import Dict, List, Optional

from huggingface_hub import HfApi, get_session, hf_hub_url
from huggingface_hub.errors import GatedRepoError
from huggingface_hub.utils import build_hf_headers, hf_raise_for_status

from ..engine.gguf import quant_name, shard_names
from ..secrets import resolve_token

RESULTS = 30
README_LIMIT = 20000
FIELDS = ["downloads", "likes", "pipeline_tag", "gated", "tags", "safetensors", "gguf", "lastModified", "siblings"]
SORTS = {"trending": "trending_score", "downloads": "downloads", "likes": "likes", "newest": "created_at"}

GGUF = dict(filter="gguf")
CATEGORIES: Dict[str, dict] = {
    "chat": {"kind": "text", "query": GGUF},
    "small": {"kind": "text", "query": dict(filter="gguf", num_parameters="max:4B")},
    "coding": {"kind": "text", "query": GGUF, "search": "coder"},
    "transformers": {"kind": "text", "query": dict(filter=["transformers", "safetensors"])},
    "vision": {"kind": "text", "query": dict(filter="transformers", pipeline_tag="image-text-to-text")},
    "image": {"kind": "image", "query": dict(filter="diffusers", pipeline_tag="text-to-image")},
    "video": {"kind": "video", "query": dict(filter="diffusers", pipeline_tag="text-to-video")},
}
# Companies that train models, and people known for converting them faithfully.
KNOWN = {
    name.lower()
    for name in (
        "Qwen", "google", "meta-llama", "mistralai", "microsoft", "deepseek-ai", "nvidia", "openai", "ibm-granite",
        "HuggingFaceTB", "allenai", "CohereLabs", "tiiuae", "LiquidAI", "zai-org", "moonshotai", "MiniMaxAI", "openbmb",
        "OpenGVLab", "llava-hf", "HuggingFaceM4", "ytu-ce-cosmos", "unsloth", "bartowski", "lmstudio-community", "ggml-org",
        "stabilityai", "stable-diffusion-v1-5", "black-forest-labs", "Tongyi-MAI", "Wan-AI", "Lightricks",
        "genmo", "tencent", "hunyuanvideo-community", "THUDM", "ByteDance", "krea", "PixArt-alpha", "Efficient-Large-Model",
    )
}
ADULT_TAGS = {"not-for-all-audiences", "nsfw"}
# Helpers that speed up another model and cannot chat by themselves.
HELPER = re.compile(r"dflash|dspark|draft|speculator", re.IGNORECASE)
NOT_A_MODEL = re.compile(r"mmproj|imatrix|vocab|(?:^|/)mtp-", re.IGNORECASE)
FRONT_MATTER = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)

def _license(tags: List[str]) -> Optional[str]:
    return next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)


def _files(model) -> List[str]:
    return [s.rfilename for s in model.siblings or []]


def _parameters(model) -> Optional[int]:
    if model.gguf and model.gguf.get("total"):
        return model.gguf["total"]
    return model.safetensors.total if model.safetensors else None


def _describe(model) -> dict:
    tags = model.tags or []
    return {
        "id": model.id,
        "author": model.id.split("/")[0],
        "name": model.id.split("/")[-1],
        "known": model.id.split("/")[0].lower() in KNOWN,
        "downloads": model.downloads or 0,
        "likes": model.likes or 0,
        "parameters": _parameters(model),
        "context_length": (model.gguf or {}).get("context_length"),
        "gated": bool(model.gated),
        "license": _license(tags),
        "updated": model.last_modified.timestamp() if model.last_modified else None,
    }


def _runnable(model, category: str) -> bool:
    tags = {t.lower() for t in model.tags or []}
    if "mlx" in tags or tags & ADULT_TAGS or HELPER.search(model.id) or any(t.startswith("base_model:adapter:") for t in tags):
        return False
    files = _files(model)
    has_gguf = any(f.lower().endswith(".gguf") for f in files)
    kind = CATEGORIES[category]["kind"]
    if kind != "text":
        return "model_index.json" in files
    if category in ("transformers", "vision"):
        # A GGUF repo without a config cannot go through Transformers.
        if model.pipeline_tag not in ("text-generation", "image-text-to-text"):
            return False
        return "config.json" in files and any(f.endswith((".safetensors", ".bin")) for f in files)
    return has_gguf and model.pipeline_tag in (None, "text-generation", "image-text-to-text", "any-to-any")


def search(category: str, text: str, sort: str = "downloads") -> List[dict]:
    if category not in CATEGORIES:
        raise ValueError(f"There is no category '{category}'.")
    if sort not in SORTS:
        raise ValueError(f"Cannot sort by '{sort}'.")
    entry = CATEGORIES[category]
    words = " ".join(w for w in (entry.get("search"), text.strip()) if w)
    found = HfApi().list_models(
        search=words or None, sort=SORTS[sort], limit=RESULTS, expand=FIELDS, token=resolve_token(), **entry["query"]
    )
    models = [{**_describe(m), "kind": entry["kind"]} for m in found if _runnable(m, category)]
    return sorted(models, key=lambda m: not m["known"])  # stable, so each half keeps its order


def _variants(sizes: Dict[str, int]) -> List[dict]:
    variants = []
    for name in sizes:
        shards = shard_names(name)
        if not name.lower().endswith(".gguf") or name != shards[0] or NOT_A_MODEL.search(name):
            continue
        if any(shard not in sizes for shard in shards):
            continue
        variants.append({"file": name, "quant": quant_name(name), "size": sum(sizes[s] for s in shards), "parts": len(shards)})
    return sorted(variants, key=lambda v: v["size"])


def _weights(sizes: Dict[str, int]) -> int:
    for suffix in (".safetensors", ".bin"):
        total = sum(size for name, size in sizes.items() if name.endswith(suffix))
        if total:
            return total
    return 0


def details(repo_id: str) -> dict:
    """Everything needed to choose a version before downloading gigabytes."""
    model = HfApi().model_info(repo_id, files_metadata=True, token=resolve_token())
    sizes = {s.rfilename: s.size or 0 for s in model.siblings or []}
    variants = _variants(sizes)
    diffusion = "model_index.json" in sizes
    return {
        **_describe(model),
        "format": "diffusers" if diffusion else "gguf" if variants else "transformers",
        "variants": variants,
        "manual_approval": model.gated == "manual",
        "size": _weights(sizes),
        "quantized": "quantization_config" in (model.config or {}),
    }


def has_access(repo_id: str) -> bool:
    """Whether the token in use may download this model."""
    try:
        HfApi().auth_check(repo_id, token=resolve_token())
        return True
    except GatedRepoError:
        return False


def readme(repo_id: str) -> str:
    """Read directly: a cached copy would make the model look downloaded."""
    url = hf_hub_url(repo_id, "README.md")
    response = get_session().get(url, headers=build_hf_headers(token=resolve_token()), follow_redirects=True)
    hf_raise_for_status(response)
    return FRONT_MATTER.sub("", response.text)[:README_LIMIT]
