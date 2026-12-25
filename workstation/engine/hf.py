import base64
import threading
from io import BytesIO
from pathlib import Path
from typing import Iterator, List, Optional, Union

import torch
from PIL import Image
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from .base import Capabilities, ChatBackend, GenerationParams, Message, SpeedMeter, StopFilter, Usage
from .template import CHATML_TEMPLATE, merge_system_into_user, normalize_messages, supports_tools

VISION_TYPES = ("vision", "vl", "mllama", "llava", "paligemma", "internvl")


def decode_image(data_url: str) -> Image.Image:
    payload = data_url.split(",", 1)[-1]
    return Image.open(BytesIO(base64.b64decode(payload))).convert("RGB")


MIN_CTX = 2048
CPU_CTX = 8192
FALLBACK_CTX = 32768
CACHE_SHARE = 0.6  # of the memory left after loading, the rest is for computing
IMAGE_TOKENS = 1000  # rough, the real number depends on the picture's size
FULL_PRECISION_SHARE = 0.4
OUT_OF_MEMORY = "The GPU ran out of memory. Start a new chat, or load the model again with a smaller context size."


class _Cancelled(StoppingCriteria):
    def __init__(self, *events: threading.Event):
        self.events = events

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return any(event.is_set() for event in self.events)


class _CountingStreamer(TextIteratorStreamer):
    """Counts tokens. The pieces of text it hands out are words, not tokens."""

    def __init__(self, tokenizer, meter: SpeedMeter):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.meter = meter
        self.tokens = 0

    def put(self, value):
        if not self.next_tokens_are_prompt:
            self.tokens += 1
            self.meter.tick()
        super().put(value)


def context_limit(config, wanted: Optional[int], free_bytes: Optional[int]) -> int:
    """What the model was trained for, cut to what the memory can hold."""
    text = config.get_text_config()
    trained = int(getattr(text, "max_position_embeddings", 0) or FALLBACK_CTX)
    if wanted:
        return min(wanted, trained)
    if free_bytes is None:
        return min(trained, CPU_CTX)
    heads = getattr(text, "num_attention_heads", None)
    layers = getattr(text, "num_hidden_layers", None)
    if not heads or not layers:
        return min(trained, FALLBACK_CTX)
    head_size = getattr(text, "head_dim", None) or text.hidden_size // heads
    kept_heads = getattr(text, "num_key_value_heads", None) or heads
    bytes_per_token = 2 * layers * kept_heads * head_size * 2  # keys and values, 16 bit each
    affordable = int(free_bytes * CACHE_SHARE / bytes_per_token) // 1024 * 1024
    return min(trained, max(affordable, MIN_CTX))


def _half_precision() -> torch.dtype:
    try:
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    except TypeError:  # older torch
        return torch.float16


def _fits_unquantized(path: str, config, dtype: torch.dtype) -> bool:
    """4-bit saves memory but slows writing down, so small models skip it."""
    if dtype == torch.float16 and "gemma" in (getattr(config, "model_type", "") or ""):
        return False  # overflows in float16
    size = sum(f.stat().st_size for f in Path(path).glob("*.safetensors"))
    if "float32" in str(getattr(config, "dtype", "")):
        size //= 2
    return 0 < size < torch.cuda.mem_get_info()[0] * FULL_PRECISION_SHARE


PRECISIONS = ("auto", "4", "8", "16")


def _quantization(bits: str, dtype: torch.dtype) -> BitsAndBytesConfig:
    if bits == "8":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype
    )


def _load_weights(path: str, config: AutoConfig, precision: str = "auto", vision: bool = False) -> tuple:
    """Returns (model, the precision it really has). A choice the user made is never swapped for another."""

    model_class = AutoModelForImageTextToText if vision else AutoModelForCausalLM

    def load(**kwargs):
        return model_class.from_pretrained(path, trust_remote_code=True, **kwargs)

    if precision not in PRECISIONS:
        raise ValueError(f"Precision must be one of {', '.join(PRECISIONS)}.")
    if "quantization_config" in config.to_dict():
        return load(device_map="auto" if torch.cuda.is_available() else "cpu"), "as published"
    if not torch.cuda.is_available():
        if precision in ("4", "8"):
            raise ValueError(f"{precision}-bit needs an NVIDIA GPU. Choose 16-bit or Auto.")
        print("[HF] No GPU found, loading on CPU.")
        if precision == "16":
            return load(device_map="cpu", dtype=torch.bfloat16), "16-bit"
        return load(device_map="cpu"), "as published"

    dtype = _half_precision()
    if precision == "16":
        return load(device_map="auto", dtype=dtype), "16-bit"
    if precision in ("4", "8"):
        return load(device_map="auto", quantization_config=_quantization(precision, dtype)), f"{precision}-bit"

    order = ("16", "4") if _fits_unquantized(path, config, dtype) else ("4", "16")
    for bits in order:
        try:
            return _load_weights(path, config, bits, vision)
        except Exception as err:
            print(f"[HF] {bits}-bit load failed: {err}")
            failure = err
    raise failure


class HfBackend(ChatBackend):
    def __init__(self, path: str, model_id: str, n_ctx: Optional[int] = None, precision: str = "auto"):
        config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        model_type = (getattr(config, "model_type", "") or "").lower()
        # Newer families see images without saying so in their name.
        vision = bool(getattr(config, "vision_config", None)) or any(t in model_type for t in VISION_TYPES)

        self.processor = None
        if vision:
            try:
                self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
            except Exception as err:
                print(f"[HF] AutoProcessor failed ({err}), using plain tokenizer.")
        self.tokenizer = (
            self.processor.tokenizer if self.processor else AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if not self.tokenizer.chat_template:
            self.tokenizer.chat_template = CHATML_TEMPLATE

        self.model, self.precision = _load_weights(path, config, precision, vision)
        template = self.tokenizer.chat_template
        if isinstance(template, dict):
            template = "".join(template.values())
        elif isinstance(template, list):
            template = "".join(t.get("template", "") for t in template)
        gpu = torch.cuda.is_available()
        self.device = "GPU" if gpu else "CPU"
        if not gpu:
            self.note = "No GPU was found, so this model runs on the CPU and answers slowly."
        self.capabilities = Capabilities(
            tools=supports_tools(template),
            vision=bool(self.processor),
            context_length=context_limit(config, n_ctx, torch.cuda.mem_get_info()[0] if gpu else None),
        )

    def _render(self, messages: List[Message], tools: Optional[List[dict]]) -> str:
        args = dict(tokenize=False, add_generation_prompt=True, tools=tools or None)
        try:
            return self.tokenizer.apply_chat_template(messages, **args)
        except Exception:
            return self.tokenizer.apply_chat_template(merge_system_into_user(messages), **args)

    def count_tokens(self, messages: List[Message], tools: Optional[List[dict]] = None) -> int:
        used = len(self.tokenizer(self._render(normalize_messages(messages), tools)).input_ids)
        if self.processor:
            parts = [p for m in messages if isinstance(m.get("content"), list) for p in m["content"]]
            used += IMAGE_TOKENS * sum(p.get("type") == "image_url" for p in parts)
        return used

    def _build_inputs(self, messages: List[Message], tools: Optional[List[dict]]):
        images = []
        if self.processor:
            rich = normalize_messages(messages, keep_images=True)
            for msg in rich:
                if not isinstance(msg["content"], list):
                    continue
                parts = []
                for part in msg["content"]:
                    if part.get("type") == "image_url":
                        images.append(decode_image(part["image_url"]["url"]))
                        parts.append({"type": "image"})
                    else:
                        parts.append(part)
                msg["content"] = parts
            if images:
                prompt = self.processor.apply_chat_template(rich, tokenize=False, add_generation_prompt=True)
                inputs = self.processor(text=[prompt], images=images, padding=True, return_tensors="pt")
                return prompt, inputs.to(self.model.device)

        prompt = self._render(normalize_messages(messages), tools)
        return prompt, self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

    def stream(
        self,
        messages: List[Message],
        tools: Optional[List[dict]],
        params: GenerationParams,
        cancel: threading.Event,
    ) -> Iterator[Union[str, Usage]]:
        prompt, inputs = self._build_inputs(messages, tools)
        if prompt.rstrip().endswith("<think>"):
            yield "<think>"
        prompt_tokens = int(inputs["input_ids"].shape[1])
        if params.seed is not None:
            torch.manual_seed(params.seed)

        meter = SpeedMeter()
        streamer = _CountingStreamer(self.tokenizer, meter)
        # Kept apart from `cancel`: reaching a stop string is a normal end, not the user giving up.
        reached_stop = threading.Event()
        limit = max(min(params.max_tokens, self.capabilities.context_length - prompt_tokens), 1)
        sample = params.temperature > 0.0
        kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=limit,
            do_sample=sample,
            repetition_penalty=params.repeat_penalty,
            stopping_criteria=StoppingCriteriaList([_Cancelled(cancel, reached_stop)]),
        )
        if sample:
            kwargs.update(temperature=params.temperature, top_p=params.top_p, top_k=params.top_k, min_p=params.min_p)

        errors: List[Exception] = []

        def run():
            try:
                self.model.generate(**kwargs)
            except Exception as err:
                errors.append(err)
                streamer.end()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        stops = StopFilter(params.stop)
        for piece in streamer:
            text = stops.feed(piece)
            if text:
                yield text
            if stops.stopped:
                reached_stop.set()
        tail = stops.flush()
        if tail:
            yield tail
        thread.join()
        if errors:
            if isinstance(errors[0], torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
                raise RuntimeError(OUT_OF_MEMORY)
            raise errors[0]

        if stops.stopped:
            finish = "stop"
        elif cancel.is_set():
            finish = "cancelled"
        else:
            finish = "length" if streamer.tokens >= limit else "stop"
        yield meter.usage(prompt_tokens, streamer.tokens, finish)

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
        self.processor = None
