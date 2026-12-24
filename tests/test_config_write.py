"""config.yaml writes: atomic, comment-preserving, limited to the keys the caller chose."""
from __future__ import annotations

import errno
import importlib
import os

import pytest
import yaml
from test_memory_loop import _load_plugin


def _mod(name):
    return importlib.import_module(f"{_load_plugin().__name__}.{name}")


@pytest.fixture
def home(monkeypatch, tmp_path):
    pytest.importorskip("ruamel.yaml")
    pytest.importorskip("hermes_cli.config")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _read(home):
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))


def test_comments_and_unrelated_keys_survive(home):
    text = (
        "# top comment\nmodel: x  # inline note\n"
        "plugins:\n  other:\n    a: 1  # keep me\n"
    )
    (home / "config.yaml").write_text(text, encoding="utf-8")
    _mod("src.config").save_plugin_config({"retrieval": {"mode": "vector"}}, str(home))
    out = (home / "config.yaml").read_text(encoding="utf-8")
    assert "# top comment" in out and "# inline note" in out and "# keep me" in out
    data = _read(home)
    assert data["model"] == "x" and data["plugins"]["other"] == {"a": 1}
    assert data["plugins"]["lancedb-memory"] == {"retrieval": {"mode": "vector"}}


def test_defaults_are_not_pinned(home):
    config = _mod("src.config")
    config.save_embedding(str(home), "local", "m-1")
    assert _read(home)["plugins"]["lancedb-memory"] == {"embedding": {"provider": "local", "model": "m-1"}}


def test_existing_override_not_in_the_save_survives(home):
    (home / "config.yaml").write_text(
        "plugins:\n  lancedb-memory:\n    retrieval:\n      mode: vector\n"
        "    embedding:\n      provider: openai\n      model: old\n",
        encoding="utf-8",
    )
    _mod("src.config").save_plugin_config({"embedding": {"model": "new"}}, str(home))
    block = _read(home)["plugins"]["lancedb-memory"]
    assert block == {"retrieval": {"mode": "vector"}, "embedding": {"provider": "openai", "model": "new"}}


@pytest.mark.parametrize("text", ["plugins:\n", "plugins:\n  lancedb-memory:\n", "plugins: ~\nmodel: x\n"])
def test_null_plugins_or_block_counts_as_empty(home, text):
    (home / "config.yaml").write_text(text, encoding="utf-8")
    _mod("src.config").save_plugin_config({"retrieval": {"mode": "fts"}}, str(home))
    assert _read(home)["plugins"]["lancedb-memory"] == {"retrieval": {"mode": "fts"}}


def test_missing_config_is_created(home):
    assert not (home / "config.yaml").exists()
    _mod("src.config").save_plugin_config({"retrieval": {"mode": "fts"}}, str(home))
    assert _read(home) == {"plugins": {"lancedb-memory": {"retrieval": {"mode": "fts"}}}}


def test_malformed_yaml_raises_and_leaves_bytes(home):
    raw = b"secret: [unclosed\nmodel: x\n"
    (home / "config.yaml").write_bytes(raw)
    with pytest.raises(RuntimeError, match="formatting error"):
        _mod("src.config").save_plugin_config({"retrieval": {"mode": "fts"}}, str(home))
    assert (home / "config.yaml").read_bytes() == raw


@pytest.mark.parametrize(
    "text",
    ["plugins: hunter2-token\n", "plugins:\n  - hunter2-token\n", "plugins:\n  lancedb-memory: hunter2-token\n"],
)
def test_non_mapping_raises_without_quoting_and_leaves_bytes(home, text):
    raw = text.encode("utf-8")
    (home / "config.yaml").write_bytes(raw)
    with pytest.raises(ValueError) as exc:
        _mod("src.config").save_plugin_config({"retrieval": {"mode": "fts"}}, str(home))
    assert "hunter2" not in str(exc.value)
    assert (home / "config.yaml").read_bytes() == raw


def test_failure_at_the_replace_step_leaves_bytes(home, monkeypatch):
    raw = b"# keep\nmodel: x\nplugins:\n  other:\n    a: 1\n"
    (home / "config.yaml").write_bytes(raw)

    def boom(src, dst, *args, **kwargs):
        raise OSError(errno.EIO, "injected failure")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        _mod("src.config").save_plugin_config({"retrieval": {"mode": "fts"}}, str(home))
    monkeypatch.undo()
    assert (home / "config.yaml").read_bytes() == raw


def test_provider_save_config_writes_only_supplied_keys_and_keeps_full_config(home):
    config = _mod("src.config")
    provider = _load_plugin().LanceDBMemoryProvider()
    provider.save_config({"retrieval_mode": "vector", "embedding_model": "m-9"}, str(home))
    assert _read(home)["plugins"]["lancedb-memory"] == {
        "retrieval": {"mode": "vector"},
        "embedding": {"model": "m-9"},
    }
    cfg = provider._config
    assert cfg["retrieval"]["mode"] == "vector" and cfg["embedding"]["model"] == "m-9"
    assert cfg["embedding"]["provider"] == config.DEFAULTS["embedding"]["provider"]
    assert cfg["retrieval"]["reranker"] == config.DEFAULTS["retrieval"]["reranker"]


def test_provider_save_config_without_values_writes_nothing(home):
    provider = _load_plugin().LanceDBMemoryProvider()
    provider.save_config({}, str(home))
    assert not (home / "config.yaml").exists()


def test_post_setup_does_not_pin_defaults(home, monkeypatch):
    import io
    import sys

    import hermes_cli.config as host_config

    provider_mod = _mod("src.provider")
    provider = _load_plugin().LanceDBMemoryProvider()
    monkeypatch.setattr(provider, "is_available", lambda: True)
    saved = []
    monkeypatch.setattr(host_config, "save_config", lambda cfg: saved.append(cfg))

    class _Embedder:
        def warm(self):
            return 4

    monkeypatch.setattr(provider_mod, "embedder_from_config", lambda cfg: _Embedder())
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    provider.post_setup(str(home), {})
    assert saved and saved[0]["memory"]["provider"] == "lancedb-memory"
    assert not (home / "config.yaml").exists()


def test_unrelated_values_keep_their_meaning(home):
    text = "odd: 012\nflag: on\nplugins:\n  other:\n    a: 1\n"
    (home / "config.yaml").write_text(text, encoding="utf-8")
    _mod("src.config").save_plugin_config({"retrieval": {"mode": "fts"}}, str(home))
    after = _read(home)
    assert after["plugins"].pop("lancedb-memory") == {"retrieval": {"mode": "fts"}}
    assert after == {"odd": 10, "flag": True, "plugins": {"other": {"a": 1}}}


def test_concurrent_saves_of_different_keys_both_survive(home, monkeypatch):
    """A second writer lands between this save's read and its write."""
    import hermes_cli.config as host_config

    config = _mod("src.config")
    (home / "config.yaml").write_text(
        "plugins:\n  lancedb-memory:\n    retrieval:\n      mode: hybrid\n", encoding="utf-8"
    )
    real = host_config.require_readable_config_before_write
    calls = []

    def racing(path=None):
        data = real(path)
        if not calls:
            calls.append(1)
            config.save_plugin_config({"retrieval": {"mode": "fts"}}, str(home))
        return data

    monkeypatch.setattr(host_config, "require_readable_config_before_write", racing)
    config.save_plugin_config({"embedding": {"model": "m"}}, str(home))
    assert calls
    assert _read(home)["plugins"]["lancedb-memory"] == {
        "retrieval": {"mode": "fts"}, "embedding": {"model": "m"},
    }


def test_settings_are_read_through_the_host_reader(home, monkeypatch):
    """Saves go to the host's config backend, so reads must not open the file directly."""
    import hermes_cli.config as host_config

    doc = {"plugins": {"lancedb-memory": {"retrieval": {"mode": "fts"}}}}
    monkeypatch.setattr(host_config, "read_user_config_raw", lambda path=None: doc)
    assert not (home / "config.yaml").exists()
    assert _mod("src.config").load_config()["retrieval"]["mode"] == "fts"
