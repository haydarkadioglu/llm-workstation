"""Loads image and video pipelines and runs them."""
import inspect
import random
from contextlib import contextmanager
from typing import Callable, List, Optional

from PIL import Image, ImageOps

from ..hub import drive

GPU_SHARE = 0.75  # of the free memory. The rest is needed while generating
CACHE_THRESHOLD = 0.2  # the value in the diffusers documentation
START_PIXELS = 832 * 480
MAX_SEED = 2**31 - 1
# Text to video pipelines whose weights can also start from an image.
IMAGE_STARTS = {"LTXPipeline": "LTXImageToVideoPipeline", "LTX2Pipeline": "LTX2ImageToVideoPipeline", "WanPipeline": "WanImageToVideoPipeline"}


class Cancelled(Exception):
    def __init__(self):
        super().__init__("Cancelled.")


def _dtype():
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    # Newer models are made for bfloat16, and some give black pictures in float16.
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def choose_placement(sizes: List[int], free: int) -> str:
    """sizes: bytes of each part. The parts take turns, so only the largest has to fit when RAM helps out."""
    if sum(sizes) <= free * GPU_SHARE:
        return "gpu"
    return "parts" if max(sizes, default=0) <= free * GPU_SHARE else "layers"


def _place(pipeline) -> None:
    import torch

    pipeline.device_text, pipeline.speed_note = "CPU", ""
    if not torch.cuda.is_available():
        pipeline.speed_note = "No GPU was found, so this model runs on the CPU and is very slow."
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    modules = [m for m in pipeline.components.values() if isinstance(m, torch.nn.Module)]
    sizes = [sum(p.numel() * p.element_size() for p in m.parameters()) for m in modules]
    place = choose_placement(sizes, torch.cuda.mem_get_info()[0])
    pipeline.device_text = "GPU" if place == "gpu" else "GPU + RAM"
    if place == "gpu":
        pipeline.to("cuda")
    elif place == "parts":
        pipeline.enable_model_cpu_offload()
        pipeline.speed_note = "This model does not fit on the GPU as a whole. Its parts wait in RAM and take turns, which is a little slower."
    else:
        pipeline.enable_sequential_cpu_offload()
        pipeline.speed_note = "This model is much larger than the GPU, so it moves in layer by layer. Expect it to be slow."
    vae = getattr(pipeline, "vae", None)
    if place != "gpu" or "num_frames" in inspect.signature(pipeline.__call__).parameters:
        for name in ("enable_tiling", "enable_slicing"):  # decoding needs the most memory of all
            if hasattr(vae, name):
                try:
                    getattr(vae, name)()
                except NotImplementedError:
                    pass


def load_pipeline(model_id: str, kind: str, token: Optional[str]):
    import diffusers

    common = dict(torch_dtype=_dtype(), token=token, cache_dir=drive.cache_dir())
    if kind == "video":
        pipeline = diffusers.DiffusionPipeline.from_pretrained(model_id, **common)
    else:
        errors = []
        for cls, extra in (
            (diffusers.AutoPipelineForText2Image, {"use_safetensors": True}),
            (diffusers.DiffusionPipeline, {}),
        ):
            try:
                pipeline = cls.from_pretrained(model_id, **common, **extra)
                break
            except Exception as err:
                errors.append(f"{cls.__name__}: {err}")
        else:
            raise ValueError("Failed to load image model. " + "; ".join(errors))
    _place(pipeline)
    return pipeline


def _parameters(pipeline) -> set:
    return set(inspect.signature(pipeline.__call__).parameters)


def _image_name(pipeline) -> Optional[str]:
    return next((n for n in ("image", "init_image") if n in _parameters(pipeline)), None)


def from_image(pipeline):
    """The pipeline to use when a video starts from a picture, or None when the model cannot do that."""
    if _image_name(pipeline):
        return pipeline
    name = type(pipeline).__name__
    if name not in IMAGE_STARTS or (name == "WanPipeline" and not getattr(pipeline.config, "expand_timesteps", False)):
        return None
    if getattr(pipeline, "image_twin", None) is None:
        import diffusers

        target = getattr(diffusers, IMAGE_STARTS[name])
        wanted = inspect.signature(target.__init__).parameters
        parts = {**dict(pipeline.config), **pipeline.components}
        twin = target(**{k: v for k, v in parts.items() if k in wanted})
        if pipeline.device_text == "GPU + RAM":
            _place(twin)  # the parts are shared, but each pipeline moves them itself
        pipeline.image_twin = twin
    return pipeline.image_twin


def fit_image(image: Image.Image, width: Optional[int], height: Optional[int]) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    if not width or not height:
        scale = min((START_PIXELS / (image.width * image.height)) ** 0.5, 1.0)
        width, height = image.width * scale, image.height * scale
    size = tuple(max(round(edge / 32) * 32, 64) for edge in (width, height))
    return image if image.size == size else ImageOps.fit(image, size, Image.Resampling.LANCZOS)


@contextmanager
def _cache(pipeline, wanted: bool):
    """Skips most of a step when little changes in it. Only for models that keep their guided and
    plain passes apart, as the cache would mix them up otherwise."""
    model = getattr(pipeline, "transformer", None)
    usable = wanted and hasattr(model, "enable_cache") and "cache_context" in inspect.getsource(type(pipeline).__call__)
    if usable:
        from diffusers import FirstBlockCacheConfig

        models = [m for m in (model, getattr(pipeline, "transformer_2", None)) if m is not None]
        try:
            for item in models:
                item.enable_cache(FirstBlockCacheConfig(threshold=CACHE_THRESHOLD))
        except (ValueError, IndexError) as err:  # a kind of block the cache does not know
            print(f"[Media] The fast mode does not work with this model: {err}")
        try:
            yield
        finally:
            for item in models:
                item.disable_cache()
    else:
        yield


def _follow_steps(pipeline, steps: Optional[int], on_progress: Callable[[int, int], None], is_cancelled: Callable[[], bool]) -> dict:
    def tick(step: int):
        if is_cancelled():
            raise Cancelled()
        on_progress(step, getattr(pipeline, "num_timesteps", None) or steps or step)

    params = _parameters(pipeline)
    if "callback_on_step_end" in params:
        def on_step_end(pipe, step_index, timestep, values):
            tick(step_index + 1)
            return values

        return {"callback_on_step_end": on_step_end}
    if "callback" in params:
        return {"callback": lambda step, timestep, latents: tick(step + 1), "callback_steps": 1}
    return {}


def run(pipeline, *, prompt: str, seed: Optional[int], fast: bool, on_progress, is_cancelled, **wanted):
    """Options left at None keep the pipeline's own defaults, which suit the model best."""
    import torch

    params = _parameters(pipeline)
    open_ended = "kwargs" in params
    options = {k: v for k, v in wanted.items() if v is not None and v != "" and (k in params or open_ended)}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    options["generator"] = torch.Generator(device).manual_seed(random.randint(0, MAX_SEED) if seed is None else seed)
    options.update(_follow_steps(pipeline, wanted.get("num_inference_steps"), on_progress, is_cancelled))
    try:
        with torch.inference_mode(), _cache(pipeline, fast):
            return pipeline(prompt=prompt, **options)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise RuntimeError("The GPU ran out of memory. Try a smaller size or fewer frames.")
    except Cancelled:
        if hasattr(pipeline, "maybe_free_model_hooks"):
            pipeline.maybe_free_model_hooks()
        raise


def generate_image(pipeline, *, steps=None, guidance_scale=None, **options) -> Image.Image:
    return run(pipeline, num_inference_steps=steps, guidance_scale=guidance_scale, **options).images[0]
