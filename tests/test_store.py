from datetime import datetime
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

from workstation import secrets
from workstation.config import Settings
from workstation.engine.gguf import quant_name
from workstation.hub import store
from workstation.mcp.registry import McpRegistry
from workstation.server import create_app


def model(name, *files, tags=(), pipeline="text-generation", sizes=1):
    return SimpleNamespace(
        id=name, downloads=5, likes=1, pipeline_tag=pipeline, gated=False, tags=["license:mit", *tags], safetensors=None,
        gguf={"total": 7_000_000_000, "context_length": 4096}, last_modified=datetime(2026, 1, 1), config={},
        siblings=[SimpleNamespace(rfilename=f, size=sizes) for f in files],
    )


@pytest.fixture
def hub(monkeypatch):
    hub = SimpleNamespace(models=[], calls=[], error=None)

    def answer(value, kwargs):
        hub.calls.append(kwargs)
        if hub.error:
            raise hub.error
        return value

    api = SimpleNamespace(
        list_models=lambda **kw: answer(hub.models, kw), model_info=lambda repo, **kw: answer(hub.models[0], kw),
        auth_check=lambda repo, **kw: answer(None, kw),
    )
    monkeypatch.setattr(store, "HfApi", lambda: api)
    return hub


def ids(*args):
    return [m["id"] for m in store.search(*args, "")]


def test_only_runnable_chat_models_are_offered(hub):
    hub.models = [
        model("Qwen/a", "a.gguf"),
        model("x/no-weights", "README.md"),
        model("x/embedding", "e.gguf", pipeline="feature-extraction"),
        model("x/adult", "a.gguf", tags=["not-for-all-audiences"]),
        model("x/helper-DFlash2-GGUF", "a.gguf"),
        model("x/lora", "a.gguf", tags=["base_model:adapter:Qwen/a"]),
    ]
    assert ids("chat") == ["Qwen/a"]


def test_image_models_need_a_pipeline(hub):
    hub.models = [model("a/full", "model_index.json"), model("a/single", "x.safetensors")]
    assert ids("image") == ["a/full"]


def test_transformers_shelf_skips_gguf_only_repos(hub):
    hub.models = [model("a/ok", "config.json", "m.safetensors"), model("a/gguf", "m.gguf")]
    assert ids("transformers") == ["a/ok"]


def test_known_publishers_come_first(hub):
    hub.models = [model("someone/b", "b.gguf"), model("Qwen/a", "a.gguf"), model("Qwen/c", "c.gguf")]
    assert ids("chat") == ["Qwen/a", "Qwen/c", "someone/b"]


def test_every_search_is_live_and_short(hub):
    store.search("coding", " qwen ")
    store.search("coding", "qwen")
    assert len(hub.calls) == 2
    assert hub.calls[0]["search"] == "coder qwen" and hub.calls[0]["limit"] == store.RESULTS


def test_versions_are_sorted_and_whole(hub):
    hub.models = [model(
        "a/b", "m-Q8_0.gguf", "mmproj-f16.gguf", "MTP/mtp-m-Q4_0.gguf", "m-Q4_K_M-00001-of-00002.gguf", "m-Q4_K_M-00002-of-00002.gguf",
        "broken-Q2_K-00001-of-00002.gguf", sizes=10,
    )]
    details = store.details("a/b")
    assert details["format"] == "gguf"
    assert [(v["quant"], v["size"], v["parts"]) for v in details["variants"]] == [("Q8_0", 10, 1), ("Q4_K_M", 20, 2)]


@pytest.mark.parametrize(
    "name,quant",
    [("qwen2.5-7b-instruct-q4_k_m.gguf", "Q4_K_M"), ("a/B-IQ4_XS.gguf", "IQ4_XS"), ("C:\\x\\m-fp16.gguf", "FP16"), ("model.gguf", ""), ("m-UD-Q3_K_XL.gguf", "Q3_K_XL")],
)
def test_quant_names(name, quant):
    assert quant_name(name) == quant


def test_store_errors_are_explained(hub, tmp_path):
    client = TestClient(create_app(Settings(model=None, tunnel=False), McpRegistry(tmp_path / "m.json")))
    assert client.get("/api/store/models?category=nope").status_code == 400
    hub.models = [model("a/b")]
    hub.error = RepositoryNotFoundError("x", response=SimpleNamespace(headers={}, status_code=404, request=None))
    assert client.get("/api/store/model?repo_id=a/b").status_code == 404
    hub.error = OSError("offline")
    assert client.get("/api/store/models").status_code == 502


@pytest.fixture
def loads(monkeypatch):
    from workstation.engine import hf

    calls = []
    monkeypatch.setattr(hf.AutoModelForCausalLM, "from_pretrained", lambda path, **kw: calls.append(kw) or "model")
    monkeypatch.setattr(hf.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(hf, "_half_precision", lambda: hf.torch.float16)
    monkeypatch.setattr(hf, "_fits_unquantized", lambda *a: True)
    monkeypatch.setattr(hf, "BitsAndBytesConfig", lambda **kw: kw)
    return hf, calls


CONFIG = SimpleNamespace(to_dict=lambda: {})


@pytest.mark.parametrize("choice,label,marker", [("4", "4-bit", "load_in_4bit"), ("8", "8-bit", "load_in_8bit")])
def test_the_chosen_precision_is_used(loads, choice, label, marker):
    hf, calls = loads
    assert hf._load_weights("p", CONFIG, choice) == ("model", label)
    assert calls[0]["quantization_config"][marker]


def test_sixteen_bit_and_auto(loads):
    hf, calls = loads
    assert hf._load_weights("p", CONFIG, "16")[1] == "16-bit" and "quantization_config" not in calls[0]
    assert hf._load_weights("p", CONFIG, "auto")[1] == "16-bit"


def test_a_failed_choice_is_reported_not_replaced(loads, monkeypatch):
    hf, _ = loads

    def fail(path, **kw):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(hf.AutoModelForCausalLM, "from_pretrained", fail)
    with pytest.raises(RuntimeError):
        hf._load_weights("p", CONFIG, "16")
    monkeypatch.setattr(hf.torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="GPU"):
        hf._load_weights("p", CONFIG, "4")


def test_vision_models_use_their_own_class(loads, monkeypatch):
    hf, _ = loads
    monkeypatch.setattr(hf.AutoModelForImageTextToText, "from_pretrained", lambda path, **kw: "sees")
    assert hf._load_weights("p", CONFIG, "auto", vision=True) == ("sees", "16-bit")


def test_apple_only_models_are_left_out(hub):
    apple, normal = model("Qwen/a-mlx", "a.gguf"), model("Qwen/a", "a.gguf")
    apple.tags = [*(apple.tags or []), "mlx"]
    hub.models = [apple, normal]
    assert ids("chat") == ["Qwen/a"]


def test_permission_is_checked_before_a_download(hub, tmp_path, monkeypatch):
    monkeypatch.setattr("workstation.secrets.SECRETS_FILE", tmp_path / "secrets.json")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    client = TestClient(create_app(Settings(model=None, tunnel=False), McpRegistry(tmp_path / "m.json")))
    url = "/api/store/access?repo_id=a/b"
    reply = SimpleNamespace(headers={}, status_code=403, request=None)
    hub.error = GatedRepoError("x", response=reply)
    assert client.get(url).json() == {"access": False, "token": {"source": None, "hint": None, "account": None}}

    secrets.save_token("hf_secret_1234", "someone")
    hub.error = None
    body = client.get(url)
    assert body.json()["access"] is True and body.json()["token"]["account"] == "someone"
    assert "secret" not in body.text
    assert hub.calls[-1]["token"] == "hf_secret_1234"

    hub.error = RepositoryNotFoundError("x", response=reply)
    assert client.get(url).status_code == 404
