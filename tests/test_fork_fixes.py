"""Regression tests for the fixes carried on top of upstream 6691591."""
from __future__ import annotations

import importlib
import inspect
import json
from types import SimpleNamespace

import pytest
from test_memory_loop import FakeEmbedder, _load_plugin


def _provider(tmp_path):
    plugin = _load_plugin()
    provider = plugin.LanceDBMemoryProvider()
    provider._embedder = FakeEmbedder()
    provider.initialize("s1", hermes_home=str(tmp_path), agent_context="primary")
    return provider


def _mod(name):
    return importlib.import_module(f"{_load_plugin().__name__}.src.{name}")


def test_slug_is_lancedb_memory():
    assert _load_plugin().LanceDBMemoryProvider().name == "lancedb-memory"


def test_extraction_goes_through_plugin_llm_with_the_real_host_signature(monkeypatch):
    """Loads through the real memory-provider collector, so task ownership is checked."""
    aux = pytest.importorskip("agent.auxiliary_client")
    from plugins.memory import _ProviderCollector

    signature = inspect.signature(aux.call_llm)
    seen = {}

    def fake_call_llm(**kwargs):
        signature.bind(**kwargs)  # TypeError on unknown kwargs, as in the real function
        seen.update(kwargs)
        body = json.dumps({"facts": [{"content": "User prefers pytest.", "category": "preference"}]})
        message = SimpleNamespace(content=body)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None, model="m")

    monkeypatch.setattr(aux, "call_llm", fake_call_llm)
    plugin = _load_plugin()
    collector = _ProviderCollector("lancedb-memory")
    collector.collect(plugin.register)

    extraction = importlib.import_module(f"{plugin.__name__}.src.extraction")
    facts = extraction.extract([{"role": "user", "content": "I prefer pytest."}])

    assert [f["content"] for f in facts] == ["User prefers pytest."]
    assert seen["task"] == "lancedb_extraction"


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_read_failure_is_an_error_not_an_empty_result(tmp_path, mode):
    provider = _provider(tmp_path)

    def broken(*_a, **_k):
        raise RuntimeError("embedder offline")

    provider._embedder.embed_one = broken
    out = json.loads(provider.handle_tool_call("lancedb_recall", {"query": "x", "mode": mode}))
    assert "embedder offline" in out["error"]
    assert "results" not in out

    provider.queue_prefetch("x")
    assert "recall failed" in provider.prefetch("x")
    provider.shutdown()


def test_open_store_sees_rows_written_by_another(tmp_path):
    store_mod = _mod("store")
    reader = store_mod.LanceDBStore(tmp_path, FakeEmbedder())
    writer = store_mod.LanceDBStore(tmp_path, FakeEmbedder())
    reader.open()
    writer.open()
    writer.add_row({"id": "fact_1", "kind": "fact", "content": "hello"})
    assert reader.get_by_id("fact_1") is not None


def test_writer_thread_survives_a_failed_batch(tmp_path):
    import time

    store = _mod("store").LanceDBStore(tmp_path, FakeEmbedder())
    embed = store.embedder.embed
    failures = []

    def flaky(texts):
        if not failures:
            failures.append(1)
            raise RuntimeError("429")
        return embed(texts)

    store.embedder.embed = flaky
    store.start_worker()

    def wait_for(predicate):
        deadline = time.time() + 5
        while time.time() < deadline and not predicate():
            time.sleep(0.05)
        return predicate()

    store.enqueue({"id": "a", "kind": "turn", "content": "lost"})
    assert wait_for(lambda: failures)
    store.enqueue({"id": "b", "kind": "turn", "content": "kept"})
    assert wait_for(lambda: store.get_by_id("b"))
    assert store._worker.is_alive()
    store.shutdown()


@pytest.mark.parametrize("offset", [-1, 1])
def test_embedding_count_mismatch_never_writes_partial_rows(tmp_path, offset):
    store = _mod("store").LanceDBStore(tmp_path, FakeEmbedder())
    embed = store.embedder.embed

    def mismatched(texts):
        vectors = embed(texts)
        return vectors[:-1] if offset < 0 else vectors + vectors[:1]

    store.embedder.embed = mismatched
    rows = [
        {"id": "fact_1", "kind": "fact", "content": "first"},
        {"id": "fact_2", "kind": "fact", "content": "second"},
    ]
    with pytest.raises(RuntimeError, match="embedding count mismatch"):
        store.add_rows(rows)
    assert store.get_by_id("fact_1") is None
    assert store.get_by_id("fact_2") is None
