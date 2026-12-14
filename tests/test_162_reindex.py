"""1.6.2: an index built for another embedding model is reported clearly, and `who-twin reindex` fixes it."""

import json
import logging
import sys

import pytest
from typer.testing import CliRunner

import who.vault.vector_embedder as vector
from who.cli import app
from who.config import get_embedding, settings
from who.engine.explainability_engine import ExplainabilityEngine
from who.providers.manager import provider_manager
from who.vault.vector_embedder import HASH_MODEL, VectorEmbedder, index_state

runner = CliRunner()
NAME = "Index User"


class FakeProvider:
    """A cloud provider with a three-dimensional embedding space; nothing leaves the process."""

    provider_id = "fakecloud"
    display_name = "Fake Cloud"
    default_model = "fake-chat"
    default_embedding_model = "fake-embed"
    is_local = False

    def __init__(self):
        self.calls = 0
        self.fail_after = None

    def is_available(self):
        return True

    def generate(self, *args, **kwargs):
        return ""

    def embed(self, text, model=None):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("quota")
        self.last_embed_was_fallback = False
        self.last_embed_model = "fake-embed"
        return [1.0, float(len(text) % 7), 0.5]


@pytest.fixture
def dirs():
    """A profile whose index was built offline."""
    VectorEmbedder._incompatible_warned.clear()
    d = settings.get_target_dirs(NAME)
    (d.raw_data_dir / "a.md").write_text(
        "---\nauthorship_mode: self\n---\n\nI require independent audits before signing any contract.\n", encoding="utf-8"
    )
    (d.raw_data_dir / "b.md").write_text(
        "---\nauthorship_mode: self\n---\n\nI reject hidden fees in every customer agreement.\n", encoding="utf-8"
    )
    assert runner.invoke(app, ["reindex", "--target", NAME]).exit_code == 0
    return d


@pytest.fixture
def cloud(dirs, monkeypatch):
    """Switch to the fake provider after the offline index exists."""
    provider = FakeProvider()
    monkeypatch.setattr(type(provider_manager), "detect_active_provider", lambda self: provider)
    monkeypatch.setattr(type(provider_manager), "get_provider", lambda self, provider_id=None: provider)
    return provider


def _flat(text):
    return " ".join(text.split())


def test_warning_is_clear_and_shown_once(dirs, cloud, caplog):
    with caplog.at_level(logging.WARNING, logger="who.vault.vector"):
        for _ in range(3):
            ExplainabilityEngine(NAME, dirs).explain_claim("Requires independent audits")
    messages = [r.getMessage() for r in caplog.records if r.name == "who.vault.vector"]
    assert len(messages) == 1
    assert "Semantic search is off" in messages[0]
    assert f'who-twin reindex --target "{NAME}"' in messages[0]
    assert "sends the profile's own passages to Fake Cloud" in messages[0]


def test_reindex_makes_semantic_search_work_again(dirs, cloud):
    graph_before = sorted(p.name for p in dirs.vault_dir.iterdir())
    assert index_state(dirs.chroma_dir)["status"] == "INDEX_INCOMPATIBLE"
    res = runner.invoke(app, ["reindex", "--target", NAME])
    assert res.exit_code == 0, res.output
    assert "passages are sent to Fake Cloud" in _flat(res.output)
    assert index_state(dirs.chroma_dir) == {
        "status": "OK", "index_model": "fake-embed", "active_model": "fake-embed", "index_provider": "fakecloud",
    }
    store = VectorEmbedder(NAME, chroma_dir=dirs.chroma_dir)
    assert store.search_similar("audits") and store.last_search_status == "OK"
    # Only the index is rebuilt.
    assert sorted(p.name for p in dirs.vault_dir.iterdir()) == graph_before


@pytest.mark.parametrize("fail_after", [0, 1])
def test_failed_embedding_keeps_the_old_index(dirs, cloud, fail_after):
    files = ["local_vector_index.json", "vector_index_meta.json"]
    before = [(dirs.chroma_dir / f).read_bytes() for f in files]
    cloud.fail_after = fail_after
    res = runner.invoke(app, ["reindex", "--target", NAME])
    assert res.exit_code == 1
    assert "previous search index was kept" in _flat(res.output)
    assert "rebuilt" not in res.output
    assert [(dirs.chroma_dir / f).read_bytes() for f in files] == before


def test_failed_question_embedding_does_not_advise_a_rebuild(dirs, cloud, caplog):
    assert runner.invoke(app, ["reindex", "--target", NAME]).exit_code == 0
    cloud.fail_after = 0
    with caplog.at_level(logging.WARNING, logger="who.vault.vector"):
        assert VectorEmbedder(NAME, chroma_dir=dirs.chroma_dir).search_similar("audits") == []
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "could not create an embedding for this question" in text
    assert "reindex" not in text


def test_failed_provider_vector_is_marked(cloud):
    cloud.fail_after = 0
    assert len(get_embedding("text")) == 128
    assert cloud.last_embed_was_fallback is True


def test_targets_and_doctor_show_the_problem(dirs, cloud):
    res = runner.invoke(app, ["targets"], env={"COLUMNS": "200"})
    assert "Semantic search is off" in _flat(res.output)
    res = runner.invoke(app, ["doctor"], env={"COLUMNS": "200"})
    assert res.exit_code == 0 and "REBUILD" in res.output
    runner.invoke(app, ["reindex", "--target", NAME])
    assert "Semantic search is off" not in _flat(runner.invoke(app, ["targets"]).output)
    assert "REBUILD" not in runner.invoke(app, ["doctor"]).output


def test_refuses_empty_corpus_missing_profile_and_the_demo(monkeypatch):
    d = settings.get_target_dirs("Empty User")
    (d.raw_data_dir / "a.md").write_text("---\nauthorship_mode: third_party\n---\n\nSomeone wrote about them.\n", encoding="utf-8")
    res = runner.invoke(app, ["reindex", "--target", "Empty User"])
    assert res.exit_code == 1 and "EMPTY_CORPUS" in res.output
    assert not (d.chroma_dir / "local_vector_index.json").exists()

    assert runner.invoke(app, ["reindex", "--target", "Nobody Here"]).exit_code == 1

    monkeypatch.setenv("WHO_ALLOW_DEMO_WRITE", "1")
    demo = settings.get_target_dirs("Target X")
    (demo.raw_data_dir / "systems_doctrine.md").write_text("---\nauthorship_mode: self\n---\n\nI require audits.\n", encoding="utf-8")
    monkeypatch.delenv("WHO_ALLOW_DEMO_WRITE")
    res = runner.invoke(app, ["reindex", "--target", "Target X"])
    assert res.exit_code == 1 and "read-only" in res.output
    assert "WHO_ALLOW_DEMO_WRITE=1" in vector.incompatible_index_message("Target X", demo.chroma_dir, HASH_MODEL, "m")


def test_incomplete_save_is_not_reported_as_success(dirs, cloud, monkeypatch):
    monkeypatch.setattr(VectorEmbedder, "_persist_local_vector_index", lambda self: None)
    res = runner.invoke(app, ["reindex", "--target", NAME])
    assert res.exit_code == 1 and "could not be saved" in _flat(res.output)


def test_index_built_before_chromadb_was_installed_is_used(tmp_path, monkeypatch):
    pytest.importorskip("chromadb")
    docs = [{"content": "I require audits before signing any contract.", "source_id": "a"}]
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "chromadb", None)
        VectorEmbedder("T", chroma_dir=tmp_path).add_documents(docs, replace=True)
    store = VectorEmbedder("T", chroma_dir=tmp_path)
    assert store.collection is not None and store.collection.count() == 0
    assert store.search_similar("audits")


def test_chromadb_collection_changes_dimension(tmp_path, monkeypatch):
    """With chromadb installed, a rebuild kept failing after a switch to a model with another dimension."""
    pytest.importorskip("chromadb")
    docs = [{"content": "I require audits before signing any contract.", "source_id": "a"}]
    folder = tmp_path / "chroma"
    folder.mkdir()
    VectorEmbedder("T", chroma_dir=folder).add_documents(docs, replace=True)
    monkeypatch.setattr(vector, "get_embedding", lambda text: [0.1] * 300)
    for _ in range(2):
        store = VectorEmbedder("T", chroma_dir=folder)
        store.add_documents(docs, replace=True, strict_backend=True)
    reopened = VectorEmbedder("T", chroma_dir=folder)
    assert reopened.collection.count() == 1
    assert reopened.search_similar("audits") and reopened.last_search_status == "OK"
    meta = json.loads((folder / "vector_index_meta.json").read_text(encoding="utf-8"))
    assert meta["dimension"] == 300
