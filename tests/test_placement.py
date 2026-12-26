import sys
from types import SimpleNamespace

import pytest

from workstation.engine import gguf, placement

# DeepSeek LLM 67B, the shape of a model far larger than a Colab GPU.
BIG = {
    "general.architecture": "llama", "llama.block_count": "95", "llama.context_length": "4096",
    "llama.embedding_length": "8192", "llama.attention.head_count": "64", "llama.attention.head_count_kv": "8",
}
SIZE = 40000


def test_chat_memory_counts_keys_and_values():
    assert placement.chat_memory_mb(BIG, 4096) == 4096 * 8 * 256 * 2 / 1024 ** 2


def test_only_what_fits_goes_on_the_gpu():
    layers = placement.layers_that_fit(BIG, SIZE, [15000], 4096)
    per_layer = SIZE / 96 + placement.chat_memory_mb(BIG, 4096)
    assert 0 < layers < 96
    assert layers * per_layer <= 14000 < (layers + 1) * per_layer
    assert placement.layers_that_fit(BIG, SIZE, [80000], 4096) == 96
    assert placement.layers_that_fit(BIG, SIZE, [500], 4096) == 0


def test_two_gpus_hold_more_than_one():
    one = placement.layers_that_fit(BIG, SIZE, [15000], 4096)
    assert placement.layers_that_fit(BIG, SIZE, [15000, 15000], 4096) in (2 * one, 2 * one + 1)


def test_unknown_layer_count_is_all_or_nothing():
    assert placement.layers_that_fit({}, 5000, [15000], 4096) == -1
    assert placement.layers_that_fit({}, 20000, [15000], 4096) == 0


def test_values_listed_per_layer():
    listed = {**BIG, "llama.attention.head_count_kv": "[8, 0, 8]"}
    assert placement.chat_memory_mb(listed, 4096) == placement.chat_memory_mb(BIG, 4096)


def test_notes_explain_what_is_slow():
    assert placement.describe(96, 96, SIZE, 12000) == ("GPU", "")
    device, note = placement.describe(48, 96, SIZE, 50000)
    assert device == "GPU 50% + RAM" and "48 of 96" in note and "disk" not in note
    assert "disk" in placement.describe(48, 96, SIZE, 12000)[1]
    assert placement.describe(0, 96, 1000, 12000) == ("CPU", "")


# A 35B mixture of experts with a long trained context.
LONG = {
    "general.architecture": "moe", "moe.block_count": "40", "moe.context_length": "262144", "moe.embedding_length": "2048",
    "moe.attention.head_count": "16", "moe.attention.head_count_kv": "2",
    "moe.attention.key_length": "256", "moe.attention.value_length": "256",
}


def fills(vram, size=20000, **kwargs):
    context, compact = placement.plan_context(LONG, 262144, size, [vram], "auto", **kwargs)
    used = size + placement.GPU_RESERVE_MB + 41 * placement.chat_memory_mb(LONG, context, compact)
    return context, compact, used


def test_the_context_uses_the_memory_the_model_leaves_free():
    context, compact, used = fills(39500)
    assert context > 131072 and not compact and 30000 < used < 39500
    assert fills(80000)[0] == 262144  # never more than the model was trained for
    tight, compact, used = fills(24000)
    assert 32768 < tight < context and compact and used < 24000


def test_a_context_the_user_chose_is_kept():
    assert fills(39500, wanted=65536)[:2] == (65536, False)
    assert fills(22500, wanted=32768)[:2] == (32768, True)


def test_context_without_room_on_the_gpu():
    assert fills(15000)[0] == placement.SPLIT_CTX
    assert placement.plan_context(LONG, 262144, 2000, [], "auto") == (8192, False)
    assert placement.plan_context(LONG, 262144, 2000, [15000], 0) == (8192, False)
    assert placement.plan_context({}, 0, 2000, [15000], "auto") == (32768, False)


def test_a_long_context_is_shortened_before_layers_leave_the_gpu():
    tries = placement.load_plan(262144, 41, 41, True, True)
    assert tries[0] == (262144, 41, True)
    assert [t for t in tries if t[1] < 41][0][0] == 32768
    assert not any(compact for _, _, compact in tries[1:])


@pytest.fixture
def llama(monkeypatch):
    """Stands in for llama.cpp and refuses more GPU layers than it has room for."""
    state = SimpleNamespace(room=96, offload=True, loads=[])

    class Llama:
        metadata = BIG

        def __init__(self, vocab_only=False, n_gpu_layers=0, n_ctx=0, **_):
            self.ctx = n_ctx
            if not vocab_only:
                state.loads.append((n_ctx, n_gpu_layers))
                if n_gpu_layers > state.room:
                    raise ValueError("Failed to load model from file: m.gguf")

        def n_ctx(self):
            return self.ctx

        def detokenize(self, tokens, special):
            return b"</s>"

        def token_eos(self):
            return 2

        def token_bos(self):
            return 1

    module = SimpleNamespace(Llama=Llama, llama_supports_gpu_offload=lambda: state.offload)
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    return state


def load(share="auto", vram=(15000,), ram=50000):
    return gguf.GgufBackend("m-Q4_K_M.gguf", None, share, list(vram), ram, SIZE)


def test_auto_splits_a_model_that_is_too_big(llama):
    backend = load()
    assert backend.device.startswith("GPU ") and backend.device.endswith("+ RAM")
    assert len(llama.loads) == 1 and 0 < llama.loads[0][1] < 96


def test_auto_moves_more_to_ram_when_the_estimate_was_too_high(llama):
    llama.room = 22
    load()
    context, layers = zip(*llama.loads)
    assert layers[-1] <= 22 and set(context) == {4096}


def test_a_chosen_split_is_kept_or_explained(llama):
    load(25)
    assert llama.loads == [(4096, 24)]
    llama.room = 10
    with pytest.raises(RuntimeError, match="smaller share, or Auto"):
        load(100)
    assert {layers for _, layers in llama.loads[1:]} == {96}


def test_ram_only_and_no_gpu(llama):
    assert load(0).device == "CPU"
    assert load("auto", vram=()).device == "CPU"
    assert load(100, vram=()).device == "CPU"
    llama.offload = False
    backend = load()
    assert backend.device == "CPU" and "CUDA" in backend.note
    assert {layers for _, layers in llama.loads} == {0}


@pytest.mark.parametrize("share, status", [("auto", 200), (0, 200), (40, 200), (101, 422), ("half", 422)])
def test_the_api_checks_the_share(share, status, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from workstation.api import models

    seen = []
    app = FastAPI()
    app.include_router(models.router)
    app.state.manager = SimpleNamespace(load=lambda *args: seen.append(args[3]))
    reply = TestClient(app).post("/api/model/load", json={"model_id": "a/b/c.gguf", "gpu_share": share})
    assert reply.status_code == status
    assert seen == ([{"gpu_share": share}] if status == 200 else [])
