"""Regression tests: shutdown row loss, contextvar propagation, user isolation by ID/hash."""
from __future__ import annotations

import contextvars
import importlib
import json
import logging
import queue
import threading
import time

from test_memory_loop import FakeEmbedder, _load_plugin

CTX = contextvars.ContextVar("lancedb_test_ctx", default="default")
WAIT = 10.0


def _mod(plugin, name):
    return importlib.import_module(f"{plugin.__name__}.src.{name}")


def _provider(tmp_path, embedder=None, user_id="", workspace="ws"):
    plugin = _load_plugin()
    provider = plugin.LanceDBMemoryProvider()
    provider._embedder = embedder or FakeEmbedder()
    provider.initialize(
        "s1",
        hermes_home=str(tmp_path),
        platform="cli",
        agent_context="primary",
        agent_workspace=workspace,
        user_id=user_id,
    )
    return plugin, provider


def _call(provider, tool, args):
    return json.loads(provider.handle_tool_call(tool, args))


def _row(plugin, **over):
    store = _mod(plugin, "store")
    row = {
        "id": store.make_id("fact"),
        "kind": "fact",
        "content": "some fact",
        "agent_workspace": "ws",
        "user_id": "",
    }
    row["content_hash"] = store.content_hash(row["content"], workspace="ws", kind=row["kind"])
    row.update(over)
    return row


# --- Defect 1: shutdown must not lose a partially built batch -------------------


class _HoldQueue(queue.Queue):
    """Blocks the worker right after it appended its 2nd item to the batch."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.held = threading.Event()
        self.release = threading.Event()
        self._done_calls = 0

    def task_done(self):
        super().task_done()
        self._done_calls += 1
        if self._done_calls == 2:
            self.held.set()
            self.release.wait(WAIT)


def test_shutdown_while_worker_holds_partial_batch_writes_every_row(tmp_path):
    plugin = _load_plugin()
    store = _mod(plugin, "store").LanceDBStore(tmp_path, FakeEmbedder())
    hold = _HoldQueue(maxsize=256)
    store._queue = hold
    store.start_worker()
    store.enqueue(_row(plugin, content="one"))
    store.enqueue(_row(plugin, content="two"))
    assert hold.held.wait(WAIT)  # worker owns a 2-row batch, nothing written yet
    closer = threading.Thread(target=store.shutdown)
    closer.start()
    assert store._closed.wait(WAIT)  # _closed is set while the batch is held
    hold.release.set()
    closer.join(WAIT)
    assert not closer.is_alive()
    assert store.table.count_rows() == 2


def test_sync_turn_then_shutdown_repeatedly_keeps_both_rows(tmp_path):
    for i in range(8):
        home = tmp_path / f"run{i}"
        home.mkdir()
        _, provider = _provider(home)
        provider.sync_turn("hello", "world")
        provider.shutdown()
        assert provider.store.table.count_rows() == 2, f"run {i} lost rows"


class _BlockingEmbedder(FakeEmbedder):
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def embed(self, texts):
        self.started.set()
        self.release.wait(WAIT)
        return super().embed(texts)


def test_shutdown_logs_warning_when_worker_outlives_join(tmp_path, caplog):
    plugin = _load_plugin()
    embedder = _BlockingEmbedder()
    store = _mod(plugin, "store").LanceDBStore(tmp_path, embedder)
    store.open()  # open() must not need the blocked embed
    store.start_worker()
    store.enqueue(_row(plugin, content="TOPSECRET-CONTENT"))
    assert embedder.started.wait(WAIT)
    with caplog.at_level(logging.WARNING):
        store.shutdown(timeout=0.05)
    embedder.release.set()
    store._worker.join(WAIT)
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("writer" in m and "alive" in m for m in warnings)
    assert not any("TOPSECRET" in m for m in warnings)


# --- Defect 2: background threads keep the spawner's contextvars ----------------


class _CtxEmbedder(FakeEmbedder):
    def __init__(self):
        self.seen = []
        self.lock = threading.Lock()
        self.wrote = threading.Event()

    def embed(self, texts):
        with self.lock:
            self.seen.append((threading.current_thread().name, CTX.get()))
        if threading.current_thread().name == "lancedb-writer":
            self.wrote.set()
        return super().embed(texts)


def test_writer_thread_sees_spawner_contextvars(tmp_path):
    embedder = _CtxEmbedder()
    token = CTX.set("profile-a")
    try:
        _, provider = _provider(tmp_path, embedder)
    finally:
        CTX.reset(token)
    provider.sync_turn("hello", "world")  # enqueued from a context without the var
    assert embedder.wrote.wait(WAIT)
    provider.shutdown()
    writer = [v for n, v in embedder.seen if n == "lancedb-writer"]
    assert writer and set(writer) == {"profile-a"}


def test_prefetch_thread_sees_spawner_contextvars(tmp_path):
    embedder = _CtxEmbedder()
    _, provider = _provider(tmp_path, embedder)
    token = CTX.set("profile-b")
    try:
        provider.queue_prefetch("what do I like")
        provider._prefetch_thread.join(WAIT)
    finally:
        CTX.reset(token)
    provider.shutdown()
    pre = [v for n, v in embedder.seen if n == "lancedb-prefetch"]
    assert pre and set(pre) == {"profile-b"}


def test_optimize_thread_sees_spawner_contextvars(tmp_path):
    plugin = _load_plugin()
    store = _mod(plugin, "store").LanceDBStore(tmp_path, FakeEmbedder(), optimize_every_commits=1)
    store.open()
    seen = {}
    done = threading.Event()

    def fake_optimize(version):
        seen["name"] = threading.current_thread().name
        seen["ctx"] = CTX.get()
        store._optimize_lock.release()
        done.set()

    store._run_optimize = fake_optimize
    token = CTX.set("profile-c")
    try:
        store.add_row(_row(plugin))
    finally:
        CTX.reset(token)
    assert done.wait(WAIT)
    assert seen == {"name": "lancedb-optimize", "ctx": "profile-c"}


# --- Defect 4: ID and hash paths honour user isolation --------------------------


def _wait_for_rows(store, count):
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        if store.table.count_rows() >= count:
            return
        time.sleep(0.05)


def _as(provider, user_id):
    provider.on_session_switch("s1", user_id=user_id)


def test_other_user_cannot_read_or_delete_by_id(tmp_path):
    _, provider = _provider(tmp_path, user_id="alice")
    stored = _call(provider, "lancedb_remember", {"content": "alice secret fact"})
    mid = stored["id"]
    _as(provider, "bob")
    missing = _call(provider, "lancedb_read", {"id": "does-not-exist"})
    read = _call(provider, "lancedb_read", {"id": mid})
    assert read["error"] == f"memory not found: {mid}"
    assert read["error"].replace(mid, "X") == missing["error"].replace("does-not-exist", "X")
    forget = _call(provider, "lancedb_forget", {"action": "delete", "id": mid})
    assert forget["error"] == f"memory not found: {mid}"
    _as(provider, "alice")
    assert _call(provider, "lancedb_read", {"id": mid})["memory"]["content"] == "alice secret fact"
    provider.shutdown()


def test_delete_by_id_enforces_user_in_the_delete_predicate(tmp_path):
    plugin = _load_plugin()
    store = _mod(plugin, "store").LanceDBStore(tmp_path, FakeEmbedder())
    row = _row(plugin, user_id="alice")
    store.add_row(row)
    store.delete_by_id(row["id"], user_id="bob")
    assert store.table.count_rows() == 1
    assert store.get_by_id(row["id"], user_id="bob") is None
    assert store.get_by_ids([row["id"]], user_id="bob") == []
    assert store.find_by_hash(row["content_hash"], workspace="ws", user_id="bob") is None
    store.delete_by_id(row["id"], user_id="alice")
    assert store.table.count_rows() == 0


def test_other_user_remembering_same_text_gets_stored_and_recalls_it(tmp_path):
    _, provider = _provider(tmp_path, user_id="alice")
    text = "the deploy key rotates monthly"
    alice = _call(provider, "lancedb_remember", {"content": text})
    assert alice["status"] == "stored"
    _as(provider, "bob")
    bob = _call(provider, "lancedb_remember", {"content": text})
    assert bob["status"] == "stored"
    assert bob["id"] != alice["id"]
    recalled = _call(provider, "lancedb_recall", {"query": text})
    assert bob["id"] in [r["id"] for r in recalled["results"]]
    assert alice["id"] not in [r["id"] for r in recalled["results"]]
    provider.shutdown()


def test_same_user_dedup_still_returns_exists(tmp_path):
    _, provider = _provider(tmp_path, user_id="alice")
    first = _call(provider, "lancedb_remember", {"content": "dedupe me"})
    second = _call(provider, "lancedb_remember", {"content": "dedupe me"})
    assert second["status"] == "exists" and second["id"] == first["id"]
    provider.shutdown()


def test_provenance_hides_other_users_rows(tmp_path):
    plugin, provider = _provider(tmp_path, user_id="bob")
    store = provider.store
    a_turn = _row(plugin, kind="turn", content="alice turn", user_id="alice")
    s_turn = _row(plugin, kind="turn", content="shared turn", user_id="")
    b_turn = _row(plugin, kind="turn", content="bob turn", user_id="bob")
    fact = _row(plugin, content="bob fact", user_id="bob",
                provenance_turn_ids=[a_turn["id"], s_turn["id"], b_turn["id"]])
    store.add_rows([a_turn, s_turn, b_turn, fact])
    read = _call(provider, "lancedb_read", {"id": fact["id"], "include_provenance": True})
    contents = sorted(p["content"] for p in read["provenance"])
    assert contents == ["bob turn", "shared turn"]
    provider.shutdown()


def test_shared_rows_visible_to_both_and_unscoped_sees_everything(tmp_path):
    plugin, provider = _provider(tmp_path, user_id="alice")
    shared = _row(plugin, content="shared fact", user_id="")
    mine = _row(plugin, content="alice fact", user_id="alice")
    theirs = _row(plugin, content="bob fact", user_id="bob")
    provider.store.add_rows([shared, mine, theirs])
    for uid in ("alice", "bob"):
        _as(provider, uid)
        assert _call(provider, "lancedb_read", {"id": shared["id"]})["memory"]["content"] == "shared fact"
    _as(provider, "")
    for row in (shared, mine, theirs):
        assert _call(provider, "lancedb_read", {"id": row["id"]})["memory"]["content"] == row["content"]
    provider.shutdown()


def test_memory_write_mirror_not_skipped_by_other_users_row(tmp_path):
    _, provider = _provider(tmp_path, user_id="alice")
    text = "user prefers dark mode"
    provider.on_memory_write("add", "user", text)
    _wait_for_rows(provider.store, 1)
    _as(provider, "bob")
    provider.on_memory_write("add", "user", text)
    _wait_for_rows(provider.store, 2)
    rows = provider.store.table.search().where("kind = 'fact'").limit(10).to_list()
    assert sorted(r["user_id"] for r in rows) == ["alice", "bob"]
    provider.shutdown()


def test_extraction_dedup_ignores_other_users_row(tmp_path, monkeypatch):
    plugin, provider = _provider(tmp_path, user_id="alice")
    text = "extracted durable fact"
    store = provider.store
    store.add_row(_row(plugin, content=text, user_id="alice",
                       content_hash=_mod(plugin, "store").content_hash(text, workspace="ws", kind="fact")))
    _as(provider, "bob")
    pmod = _mod(plugin, "provider")
    monkeypatch.setattr(pmod, "extract", lambda messages, ctx: [
        {"content": text, "abstract": "", "category": "general", "tags": [], "evidence": []}])
    messages = [{"role": "user", "content": f"m{i}"} for i in range(3)]
    inserted = provider._extract_and_store(messages, source="session_end")
    assert len(inserted) == 1 and inserted[0]["user_id"] == "bob"
    provider.shutdown()


# --- Shutdown and restart: one owner for the queue ------------------------------


def _blocked_store(tmp_path):
    plugin = _load_plugin()
    embedder = _BlockingEmbedder()
    store = _mod(plugin, "store").LanceDBStore(tmp_path, embedder)
    store.start_worker()
    for i in range(16):  # a full batch, so the writer goes straight to embed()
        store.enqueue(_row(plugin, content=f"batch {i}"))
    assert embedder.started.wait(WAIT)
    return plugin, embedder, store


def test_row_enqueued_after_shutdown_is_reported_not_silently_queued(tmp_path, caplog):
    plugin = _load_plugin()
    store = _mod(plugin, "store").LanceDBStore(tmp_path, FakeEmbedder())
    store.start_worker()
    store.shutdown()
    with caplog.at_level(logging.WARNING):
        store.enqueue(_row(plugin, id="fact_late", content="TOPSECRET-CONTENT"))
    messages = [r.getMessage() for r in caplog.records]
    assert any("fact_late" in m for m in messages)
    assert not any("TOPSECRET" in m for m in messages)
    assert store._queue.empty()


def test_blocked_writer_keeps_the_queue_and_shutdown_honours_its_timeout(tmp_path):
    plugin, embedder, store = _blocked_store(tmp_path)
    store.enqueue(_row(plugin, content="still queued"))
    closer = threading.Thread(target=store.shutdown, kwargs={"timeout": 0.05})
    closer.start()
    closer.join(3)
    returned = not closer.is_alive()
    embedder.release.set()
    closer.join(WAIT)
    store._worker.join(WAIT)
    assert returned, "shutdown wrote queued rows on the caller thread"
    assert store.table.count_rows() == 17


def test_restart_while_the_old_writer_is_closing_still_writes_new_rows(tmp_path):
    plugin, embedder, store = _blocked_store(tmp_path)
    store.shutdown(timeout=0.05)
    store.start_worker()
    store.enqueue(_row(plugin, content="after restart"))
    embedder.release.set()
    _wait_for_rows(store, 17)
    assert store.table.count_rows() == 17
    store.shutdown()


# --- Prefetch must not cross users or a session reset ---------------------------


def test_finished_prefetch_is_not_given_to_another_user(tmp_path):
    _, provider = _provider(tmp_path, user_id="alice")
    _call(provider, "lancedb_remember", {"content": "alice secret fact"})
    provider.queue_prefetch("alice secret fact")
    provider._prefetch_thread.join(WAIT)
    _as(provider, "bob")
    assert provider.prefetch("anything") == ""
    provider.shutdown()


def test_in_flight_prefetch_is_discarded_when_the_user_changes(tmp_path):
    _, provider = _provider(tmp_path, user_id="alice")
    _call(provider, "lancedb_remember", {"content": "alice secret fact"})
    started, release, recall = threading.Event(), threading.Event(), provider.recall

    def slow(*args, **kwargs):
        rows = recall(*args, **kwargs)
        started.set()
        release.wait(WAIT)
        return rows

    provider.recall = slow
    provider.queue_prefetch("alice secret fact")
    assert started.wait(WAIT)
    _as(provider, "bob")
    release.set()
    provider._prefetch_thread.join(WAIT)
    assert provider.prefetch("anything") == ""
    provider.shutdown()


def test_prefetch_is_dropped_on_reset_but_survives_a_plain_session_rotation(tmp_path):
    _, provider = _provider(tmp_path, user_id="alice")
    _call(provider, "lancedb_remember", {"content": "alice fact"})
    for reset in (False, True):
        provider.queue_prefetch("alice fact")
        provider._prefetch_thread.join(WAIT)
        provider.on_session_switch("s2", reset=reset)
        assert ("alice fact" in provider.prefetch("anything")) is not reset
    provider.shutdown()
