"""Secret redaction, error sanitization and read-failure visibility."""
from __future__ import annotations

import importlib
import json
import logging
from types import SimpleNamespace

import pytest
from test_memory_loop import FakeEmbedder, _load_plugin

# Built by concatenation so secret scanners do not flag the fixtures.
API_KEY = "sk-" + "a1B2c3D4e5F6g7H8i9J0"
SECRETS = {
    "openai": API_KEY,
    "google": "AIza" + "b" * 35,
    "github": "ghp_" + "c" * 36,
    "slack": "xoxb-" + "1234567890-abcdef",
    "aws": "AKIA" + "ABCDEFGHIJKLMNOP",
    "bearer": "Bearer " + "abcdef0123456789xyz",
    "env": "DB_PASSWORD=" + "hunter2hunter2",
    "pem": "-----BEGIN " + "PRIVATE KEY-----\nMIIfakefake\n-----END PRIVATE KEY-----",
}
LEAKS = {
    "bearer": "abcdef0123456789xyz",
    "env": "hunter2hunter2",
    "pem": "MIIfakefake",
}


def _mod(name):
    return importlib.import_module(f"{_load_plugin().__name__}.src.{name}")


class RecordingEmbedder(FakeEmbedder):
    def __init__(self):
        self.seen = []

    def embed(self, texts):
        self.seen.extend(texts)
        return super().embed(texts)

    def embed_one(self, text):
        self.seen.append(text)
        return super().embed_one(text)


@pytest.fixture
def provider(tmp_path):
    instance = _load_plugin().LanceDBMemoryProvider()
    instance._embedder = RecordingEmbedder()
    instance.initialize("s1", hermes_home=str(tmp_path), agent_context="primary")
    yield instance
    instance.shutdown()


@pytest.mark.parametrize("kind", sorted(SECRETS))
def test_secret_patterns_are_masked_and_logs_carry_only_counts(kind, caplog):
    secret = SECRETS[kind]
    leak = LEAKS.get(kind, secret)
    caplog.set_level(logging.DEBUG)

    out = _mod("redaction").Redactor().redact(f"value: {secret} end")

    assert leak not in out
    assert out.startswith("value: ") and out.endswith(" end")
    assert leak not in caplog.text


@pytest.mark.parametrize(
    "text",
    [
        "set max_tokens=4096 and token_count=12",
        "read OPENAI_API_KEY from the environment",
        "commit 6691591e62e10438ee32ff671afad337208fdd43 fixed it",
        "the password policy requires rotation",
    ],
)
def test_ordinary_technical_text_is_untouched(text):
    assert _mod("redaction").Redactor().redact(text) == text


def test_extra_patterns_and_disable_switch():
    redactor_cls = _mod("redaction").Redactor
    custom = redactor_cls.from_config({"extra_patterns": ["(", r"ACME-\d+"]})
    assert custom.redact("id ACME-1234") == "id [REDACTED:custom]"
    assert redactor_cls.from_config({"enabled": False}).redact(API_KEY) == API_KEY


def test_secret_never_reaches_store_or_embedder(provider):
    out = provider.handle_tool_call(
        "lancedb_remember",
        {"content": f"key {API_KEY}", "abstract": API_KEY, "tags": [API_KEY]},
    )
    stored = provider.store.get_by_id(json.loads(out)["id"])
    turn = provider._build_turn_row("user", f"mine is {API_KEY}", "s1")
    provider.recall(f"find {API_KEY}", mode="vector")

    assert API_KEY not in out
    assert API_KEY not in str({k: v for k, v in stored.items() if k != "vector"})
    assert API_KEY not in str(turn)
    assert provider._embedder.seen
    assert API_KEY not in str(provider._embedder.seen)


def test_extractor_gets_redacted_copy_and_separate_system_prompt(provider, monkeypatch):
    llm = pytest.importorskip("agent.plugin_llm")
    seen = {}

    def fake(self, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(parsed={"facts": []})

    monkeypatch.setattr(llm.PluginLlm, "complete_structured", fake)
    messages = [{"role": "user", "content": f"message {i} {API_KEY}"} for i in range(3)]

    provider.on_session_end(messages)

    assert API_KEY not in str(seen["input"])
    assert API_KEY in messages[0]["content"]
    extraction = _mod("extraction")
    assert seen["system_prompt"] == extraction.EXTRACTION_SYSTEM
    assert seen["instructions"] == extraction.EXTRACTION_INSTRUCTIONS


@pytest.mark.parametrize("payload", [None, [], {}, {"facts": "nope"}])
def test_bad_extraction_payload_warns(payload, monkeypatch, caplog):
    llm = pytest.importorskip("agent.plugin_llm")
    monkeypatch.setattr(
        llm.PluginLlm, "complete_structured", lambda self, **_k: SimpleNamespace(parsed=payload)
    )

    assert _mod("extraction").extract([{"role": "user", "content": "hi"}]) == []
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_describe_error_hides_http_body_and_secrets():
    describe = _mod("redaction").describe_error

    class APIStatusError(Exception):
        status_code = 401

    class BodyError(Exception):
        @property
        def body(self):
            return {"echo": "private transcript"}

    assert describe(APIStatusError("private transcript")) == "APIStatusError (HTTP 401)"
    assert describe(BodyError("private transcript")) == "BodyError"
    assert API_KEY not in describe(RuntimeError(f"bad key {API_KEY}"))
    assert len(describe(RuntimeError("x " * 1000))) < 340


def test_legacy_config_block_warns_without_touching_the_file(tmp_path, monkeypatch, caplog):
    pytest.importorskip("hermes_cli.config")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = tmp_path / "config.yaml"
    config.write_text("plugins:\n  lancedb:\n    retrieval:\n      top_k: 3\n", encoding="utf-8")
    before = config.read_bytes()

    loaded = _mod("config").load_config()

    assert loaded == _mod("config").DEFAULTS
    assert "legacy plugins.lancedb block" in caplog.text
    assert config.read_bytes() == before


class BrokenQuery:
    """Proxy over a LanceDB table/query builder whose materialization fails."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        if name in {"to_list", "to_arrow", "to_pandas"}:

            def fail(*_a, **_k):
                raise RuntimeError("disk read failed")

            return fail
        attr = getattr(self._real, name)
        if not callable(attr):
            return attr
        return lambda *a, **k: BrokenQuery(attr(*a, **k))


@pytest.mark.parametrize("mode", ["vector", "hybrid", "fts"])
def test_query_failure_is_reported_by_recall(provider, mode):
    provider.handle_tool_call("lancedb_remember", {"content": "a fact about pytest"})
    provider.store._table = BrokenQuery(provider.store.table)

    out = json.loads(provider.handle_tool_call("lancedb_recall", {"query": "pytest", "mode": mode}))

    assert "disk read failed" in out["error"]
    assert "results" not in out


def test_query_failure_is_reported_by_read(provider):
    stored = json.loads(provider.handle_tool_call("lancedb_remember", {"content": "a fact"}))
    provider.store._table = BrokenQuery(provider.store.table)

    out = json.loads(provider.handle_tool_call("lancedb_read", {"id": stored["id"]}))

    assert "disk read failed" in out["error"]
    assert "not found" not in out["error"]


def test_embedding_key_comes_from_the_profile_scope_without_sdk_fallback(monkeypatch):
    scope = pytest.importorskip("agent.secret_scope")
    embedder_cls = _mod("embeddings").OpenAICompatibleEmbedder
    monkeypatch.delenv("LANCEDB_SCOPED_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-used")

    token = scope.set_secret_scope({"LANCEDB_SCOPED_KEY": "scoped-value"})
    try:
        scoped = embedder_cls(api_key_env="LANCEDB_SCOPED_KEY")
    finally:
        scope.reset_secret_scope(token)
    assert scoped.client.api_key == "scoped-value"

    with pytest.raises(RuntimeError, match="LANCEDB_SCOPED_KEY is not set"):
        _ = embedder_cls(api_key_env="LANCEDB_SCOPED_KEY", base_url="http://127.0.0.1:1/v1").client


@pytest.mark.parametrize("masked", ["sk-a1B...i9J0", "sk-p...7890", "ghp_ab...wxyz", "AIzaSy...Qx_9"])
def test_already_masked_keys_are_removed_entirely(masked):
    redactor = _mod("redaction").Redactor()
    assert redactor.redact(f"Dummy key {masked}.") == "Dummy key [REDACTED:api_key]."


def test_ellipsis_in_ordinary_text_is_preserved():
    text = "Run sk-... then wait...done; the range is abc...wxyz and task-ab...cdef."
    assert _mod("redaction").Redactor().redact(text) == text
