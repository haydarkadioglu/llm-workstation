import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from workstation.api import skills as skills_api
from workstation.skills.generate import draft_skill
from workstation.skills.learn import learn_from_task
from workstation.skills.store import Skill, SkillStore, parse_skill, slugify


@pytest.fixture
def store(tmp_path):
    return SkillStore(tmp_path / "skills")


def sample(name="weekly-report"):
    return Skill(name, "Writes a weekly report.", "# Report\n1. List the wins.\n2. List the risks.")


def test_markdown_round_trip():
    skill = sample()
    assert parse_skill(skill.to_markdown()) == skill


def test_plain_markdown_is_accepted():
    skill = parse_skill("# Be kind\nAlways say please.", "manners.md")
    assert skill.description == "Be kind"
    assert "please" in skill.instructions


def test_unclosed_header_from_real_model_output():
    text = "---\nname: product_summary\ndescription: 'Makes a table.'\nrules:\n- Use a table.\n- End with a note."
    skill = parse_skill(text)
    assert skill.name == "product-summary"
    assert skill.description == "Makes a table."
    assert "- Use a table." in skill.instructions
    assert "name:" not in skill.instructions


def test_empty_skill_is_rejected():
    with pytest.raises(ValueError):
        parse_skill("---\nname: x\n---\n")


def test_slugify_blocks_paths():
    assert "/" not in slugify("../../etc/passwd")
    assert slugify("Haftalık Rapor!") == "haftal-k-rapor"


def test_saved_skill_survives_a_new_store(store):
    store.save(sample())
    fresh = SkillStore(store.root)
    assert fresh.get("weekly-report").description == "Writes a weekly report."
    assert fresh.describe_all()[0]["enabled"] is True


def test_invalid_name_cannot_reach_outside(store):
    with pytest.raises(ValueError):
        store.get("../secret")


def test_only_enabled_skills_reach_the_prompt(store):
    store.save(sample("one"))
    store.save(sample("two"))
    store.set_enabled("two", False)
    prompt = store.prompt(10000)
    assert "Skill: one" in prompt and "Skill: two" not in prompt


def test_prompt_is_empty_without_skills(store):
    assert store.prompt(1000) == ""


def test_large_skills_switch_to_lookup(store):
    store.save(Skill("big", "d", "x" * 5000))
    assert store.needs_lookup(100)
    assert "use_skill" in store.prompt(100)
    assert "xxx" not in store.prompt(100)
    assert not store.needs_lookup(10000)
    assert "xxx" in store.prompt(10000)


def test_zip_moves_skills_to_another_machine(store, tmp_path):
    store.save(sample("one"))
    store.save(sample("two"))
    other = SkillStore(tmp_path / "elsewhere")
    assert sorted(s.name for s in other.import_zip(store.export_zip())) == ["one", "two"]
    assert other.get("two").instructions == sample().instructions


def test_zip_without_skills_is_rejected(store):
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("notes.txt", "hello")
    with pytest.raises(ValueError):
        store.import_zip(buffer.getvalue())


def test_delete_removes_file_and_flag(store):
    store.save(sample())
    assert store.delete("weekly-report")
    assert store.get("weekly-report") is None
    assert store.prompt(1000) == ""


def test_draft_parses_model_output(make_manager):
    manager = make_manager(["```markdown\n---\nname: Sea Poems\ndescription: Writes sea poems.\n---\n\n# Poems\n1. Rhyme.\n```"])
    skill = draft_skill(manager, "write poems about the sea")
    assert skill.name == "sea-poems"
    assert skill.description == "Writes sea poems."
    assert skill.instructions.startswith("# Poems")
    assert "```" not in skill.instructions


def test_draft_without_header_still_gives_a_skill(make_manager):
    manager = make_manager(["<think>hmm</think>Always answer in haiku."])
    skill = draft_skill(manager, "answer in haiku")
    assert skill.instructions == "Always answer in haiku."
    assert skill.name == "answer-in-haiku"


def test_refinement_sends_the_current_skill(make_manager):
    manager = make_manager(["---\nname: a\ndescription: b\n---\nc"])
    skill = draft_skill(manager, "make it shorter", "OLD SKILL TEXT", "keep-this-name")
    assert "OLD SKILL TEXT" in manager.backend.prompts[0][1]["content"]
    assert skill.name == "keep-this-name"


# Getting better over time


def test_a_change_can_be_undone(store):
    store.save(sample())
    store.save(Skill("weekly-report", "New.", "# Worse"), origin="model")
    assert store.describe_all()[0]["versions"] == 1 and store.describe_all()[0]["origin"] == "model"
    assert store.go_back("weekly-report").instructions == sample().instructions
    assert store.describe_all()[0]["versions"] == 0 and store.describe_all()[0]["origin"] == "user"
    assert store.go_back("weekly-report") is None


def test_saving_the_same_text_keeps_no_version(store):
    store.save(sample())
    store.save(sample())
    assert store.describe_all()[0]["versions"] == 0


def test_skill_folders_from_other_agents(store):
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("repo/README.md", "# About")
        archive.writestr("repo/tidy-up/SKILL.md", "Put things back.")
        archive.writestr("repo/tidy-up/reference.md", "# More")
    assert [s.name for s in store.import_zip(buffer.getvalue())] == ["tidy-up"]


def task(**changes):
    events = [
        {"type": "tool_call", "name": "run_command", "arguments": {"command": "pytest"}},
        {"type": "tool_result", "name": "run_command", "is_error": True, "text": "no module named pytest"},
    ]
    return {"id": "t1", "goal": "Test the app", "plan": [], "notes": ["install first"], "events": events, "result": "ok", **changes}


LEARNED = "---\nname: run-tests\ndescription: Runs tests.\n---\n1. Install pytest first."


def test_a_finished_task_becomes_a_skill(store, make_manager):
    manager = make_manager([LEARNED])
    assert learn_from_task(manager, store, task()).name == "run-tests"
    assert store.describe_all()[0]["origin"] == "task" and "run-tests" in store.enabled()
    prompt = manager.backend.prompts[0][1]["content"]
    assert "failed: no module named pytest" in prompt and "install first" in prompt


@pytest.mark.parametrize("reply", ["NOTHING", "<think>hm</think>NOTHING", "There is nothing to keep here.", ""])
def test_nothing_learned_saves_nothing(store, make_manager, reply):
    assert learn_from_task(make_manager([reply]), store, task()) is None
    assert store.all() == []


def test_learning_adds_to_a_skill_instead_of_replacing_it(store, make_manager):
    store.save(Skill("run-tests", "Runs tests.", "1. Use python -m pytest."))
    manager = make_manager([LEARNED, "---\nname: x\ndescription: Runs tests.\n---\n1. Install pytest.\n2. Use python -m pytest."])
    learn_from_task(manager, store, task())
    assert "Use python -m pytest." in manager.backend.prompts[1][1]["content"]  # the model saw the old text
    assert "Install" in store.get("run-tests").instructions and store.describe_all()[0]["versions"] == 1


def test_a_skill_that_is_off_is_left_alone(store, make_manager):
    store.save(Skill("run-tests", "Runs tests.", "old"), enabled=False)
    assert learn_from_task(make_manager([LEARNED]), store, task()) is None
    assert store.get("run-tests").instructions == "old"


@pytest.fixture
def client(store, make_manager):
    app = FastAPI()
    app.include_router(skills_api.router)
    app.state.skills, app.state.manager = store, make_manager([])
    return TestClient(app)


def test_skills_from_a_link(client, store, monkeypatch):
    asked = []

    def fetch(url):
        asked.append(url)
        return LEARNED.split("---\n")[-1].encode(), "text/plain", url

    monkeypatch.setattr(skills_api, "fetch", fetch)
    reply = client.post("/api/skills/import", json={"url": "https://github.com/a/b/blob/main/skills/run-tests/SKILL.md"})
    assert reply.json()["imported"] == ["run-tests"]
    assert asked == ["https://raw.githubusercontent.com/a/b/main/skills/run-tests/SKILL.md"]
    monkeypatch.setattr(skills_api, "fetch", lambda url: (b"<html>", "text/html", url))
    assert client.post("/api/skills/import", json={"url": "https://example.com"}).status_code == 400


def test_learning_switch_and_undo_over_http(client, store):
    assert client.get("/api/skills/learning").json() == {"on": True}
    assert client.put("/api/skills/learning", json={"on": False}).json() == {"on": False}
    assert store.learning is False
    store.save(sample())
    assert client.post("/api/skills/weekly-report/undo").status_code == 409
    assert client.post("/api/skills/nope/undo").status_code == 404
