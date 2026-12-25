"""Decides how much of a GGUF model goes on the GPU. The rest runs from RAM."""
from typing import Dict, List, Optional, Tuple, Union

GPU_RESERVE_MB = 1000  # llama.cpp's working buffers, on each GPU
RAM_RESERVE_MB = 1000
MB = 1024 ** 2

Share = Union[str, int]  # "auto", or the percentage of layers to put on the GPU


def _number(metadata: Dict[str, str], key: str) -> int:
    """Some models list one value per layer. The largest is the safe one."""
    values = metadata.get(f"{metadata.get('general.architecture', '')}.{key}", "")
    numbers = [int(v) for v in values.strip("[] ").replace(" ", "").split(",") if v.isdigit()]
    return max(numbers, default=0)


def layer_count(metadata: Dict[str, str]) -> int:
    """llama.cpp counts the output as one more layer. 0 when the file does not say."""
    blocks = _number(metadata, "block_count")
    return blocks + 1 if blocks else 0


def chat_memory_mb(metadata: Dict[str, str], n_ctx: int) -> float:
    """What one layer needs to remember a full conversation."""
    heads = _number(metadata, "attention.head_count")
    if not heads:
        return 0.0
    head_size = _number(metadata, "embedding_length") // heads
    key = _number(metadata, "attention.key_length") or head_size
    value = _number(metadata, "attention.value_length") or head_size
    kv_heads = _number(metadata, "attention.head_count_kv") or heads
    return n_ctx * kv_heads * (key + value) * 2 / MB


def layers_that_fit(metadata: Dict[str, str], size_mb: float, free_vram: List[float], n_ctx: int) -> int:
    """-1 means all of them."""
    usable = sum(max(free - GPU_RESERVE_MB, 0) for free in free_vram)
    total = layer_count(metadata)
    if not total:
        return -1 if size_mb <= usable else 0
    return min(int(usable / (size_mb / total + chat_memory_mb(metadata, n_ctx))), total)


def layers_for_share(share: int, total: int) -> int:
    if not total:
        return -1 if share else 0
    return round(total * share / 100)


def attempts(n_ctx: int, layers: int, automatic: bool) -> List[Tuple[int, int]]:
    """(context, layers) to try in order. An automatic split moves layers to RAM before it shortens
    the context, while a chosen split is kept."""
    if not automatic or layers == 0:
        return [(n_ctx, layers), (n_ctx // 2, layers), (n_ctx // 4, layers)]
    if layers < 0:
        return [(n_ctx, layers), (n_ctx // 2, layers), (n_ctx // 4, layers), (n_ctx, 0)]
    fewer = int(layers * 0.65)
    return [(n_ctx, layers), (n_ctx, int(layers * 0.85)), (n_ctx, fewer), (n_ctx // 2, fewer), (n_ctx // 4, fewer // 2)]


def describe(layers: int, total: int, size_mb: float, free_ram_mb: Optional[float]) -> Tuple[str, str]:
    """(where it runs, what slows it down)"""
    everything = layers < 0 or (total and layers >= total)
    if everything:
        return "GPU", ""
    in_ram = size_mb * (1 - layers / total) if total else size_mb
    notes = []
    if layers:
        notes.append(
            f"{layers} of {total} layers run on the GPU and the rest from RAM, which is slower. "
            "A smaller version of this model may fit on the GPU entirely."
        )
    if free_ram_mb is not None and in_ram > free_ram_mb - RAM_RESERVE_MB:
        notes.append("The part outside the GPU is larger than the free RAM, so it is read from disk again and again. Expect very slow answers.")
    return (f"GPU {round(layers / total * 100)}% + RAM" if layers else "CPU"), " ".join(notes)
