"""Embedding endpoint selection from the Hermes ``providers:`` config."""
from __future__ import annotations

import importlib

import pytest
from test_memory_loop import _load_plugin

ENTRIES = [
    {"name": "CF Gateway", "provider_key": "cf-gateway",
     "base_url": "https://gw.example/v1", "key_cmd": "print-key"},
    {"name": "local", "provider_key": "local",
     "base_url": "http://127.0.0.1:1/v1", "key_env": "LOCAL_KEY"},
]


def _mod(name):
    return importlib.import_module(f"{_load_plugin().__name__}.{name}")


@pytest.fixture
def providers(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    mod = _mod("src.providers")
    monkeypatch.setattr(mod, "_entries", lambda: ENTRIES)
    monkeypatch.setattr(mod, "_command_token", lambda cmd, label: lambda: f"token:{cmd}")
    return mod


@pytest.fixture
def host_writer():
    """The Hermes config writer needs ruamel.yaml, which this repo does not install."""
    pytest.importorskip("ruamel.yaml")


def test_choices_list_manual_first_and_keep_a_stale_value(providers):
    assert providers.choices() == ["openai", "cf-gateway", "local"]
    assert providers.choices("gone")[-1] == "gone"


def test_resolve_uses_key_cmd_as_a_token_callable(providers):
    base_url, key = providers.resolve("cf-gateway")
    assert base_url == "https://gw.example/v1"
    assert key() == "token:print-key"


def test_resolve_reads_key_env_and_accepts_custom_prefix(providers, monkeypatch):
    monkeypatch.setattr(providers, "_read_secret", lambda name: f"value-of-{name}")
    assert providers.resolve("custom:local")[1] == "value-of-LOCAL_KEY"


@pytest.mark.parametrize("ref", ["nope", "local"])
def test_resolve_fails_loudly(providers, monkeypatch, ref):
    monkeypatch.setattr(providers, "_read_secret", lambda name: None)
    with pytest.raises(RuntimeError):
        providers.resolve(ref)


def test_real_hermes_config_is_read_and_disabled_entries_hidden(monkeypatch, tmp_path):
    pytest.importorskip("ruamel.yaml")
    pytest.importorskip("hermes_cli.config")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "providers:\n  on-one:\n    base_url: https://a.example/v1\n    key_env: A_KEY\n"
        "  off-one:\n    base_url: https://b.example/v1\n    enabled: false\n",
        encoding="utf-8",
    )
    assert _mod("src.providers").provider_names() == ["on-one"]


def test_embedder_takes_endpoint_and_token_from_the_named_provider(providers):
    embedder = _mod("src.embeddings").embedder_from_config(
        {"provider": "cf-gateway", "model": "m", "base_url": "https://ignored/v1"}
    )
    assert embedder.base_url == "https://gw.example/v1"
    client = embedder.client
    assert str(client.base_url).startswith("https://gw.example/v1")


def test_unknown_provider_fails_on_use_and_never_reaches_openai(providers, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder")
    embedder = _mod("src.embeddings").embedder_from_config({"provider": "nope", "model": "m"})
    with pytest.raises(RuntimeError, match="nope"):
        _ = embedder.client


def _saved(tmp_path):
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    return data["plugins"]["lancedb-memory"]["embedding"]


@pytest.mark.usefixtures("host_writer")
def test_picker_saves_provider_and_model(providers, tmp_path):
    picker = _mod("src.picker")
    assert picker.pick(str(tmp_path), select=lambda *a, **k: 1, ask=lambda prompt: "m-1")
    assert _saved(tmp_path)["provider"] == "cf-gateway"
    assert _saved(tmp_path)["model"] == "m-1"


def test_picker_cancel_writes_nothing(providers, tmp_path):
    picker = _mod("src.picker")
    assert not picker.pick(str(tmp_path), select=lambda *a, **k: -1, ask=lambda prompt: "x")
    assert not (tmp_path / "config.yaml").exists()


def test_schema_offers_providers_as_a_select_with_the_current_value(providers):
    provider = _load_plugin().LanceDBMemoryProvider()
    provider._config["embedding"].update(provider="local", model="m-2")
    fields = {f["key"]: f for f in provider.get_config_schema()}
    assert fields["embedding_provider"]["choices"] == ["openai", "cf-gateway", "local"]
    assert fields["embedding_provider"]["default"] == "local"
    assert fields["embedding_model"]["default"] == "m-2"


@pytest.mark.usefixtures("host_writer")
def test_save_config_persists_the_embedding_choice(providers, tmp_path):
    provider = _load_plugin().LanceDBMemoryProvider()
    provider.save_config({"embedding_provider": "local", "embedding_model": "m-3"}, str(tmp_path))
    assert (_saved(tmp_path)["provider"], _saved(tmp_path)["model"]) == ("local", "m-3")


def test_write_config_fields_refuses_an_unknown_provider(providers, tmp_path):
    provider = _load_plugin().LanceDBMemoryProvider()
    with pytest.raises(ValueError):
        provider.write_config_fields({"embedding_provider": "nope"}, str(tmp_path))
    assert not (tmp_path / "config.yaml").exists()


def _schema(path):
    import importlib.util
    import sys

    pytest.importorskip("plugins.memory.config_schema")
    spec = importlib.util.spec_from_file_location("lmem_schema_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.CONFIG_SCHEMA


def test_desktop_schema_lists_the_profile_providers(tmp_path):
    import shutil
    from pathlib import Path

    target = tmp_path / "plugins" / "lancedb-memory"
    target.mkdir(parents=True)
    shutil.copy(Path(__file__).resolve().parents[1] / "config_schema.py", target)
    (tmp_path / "config.yaml").write_text(
        "providers:\n  a:\n    base_url: https://a.example/v1\n"
        "  b:\n    base_url: https://b.example/v1\n    enabled: false\n",
        encoding="utf-8",
    )
    schema = _schema(target / "config_schema.py")
    fields = {f.key: f for f in schema.fields}
    assert schema.name == "lancedb-memory" and schema.storage == "provider"
    assert fields["embedding_provider"].kind == "select"
    field = fields["embedding_provider"]
    assert field.default == "__keep__"
    assert [o.value for o in field.options] == ["__keep__", "openai", "a"]
    assert field.options[0].label == "Keep current setting"
    assert set(fields) == {"embedding_provider", "embedding_model", "retrieval_mode", "reranker_type"}


@pytest.mark.usefixtures("host_writer")
def test_keep_current_preserves_stale_provider(providers, tmp_path):
    provider = _load_plugin().LanceDBMemoryProvider()
    provider.save_config({"embedding_provider": "gone"}, str(tmp_path))
    provider.write_config_fields({"embedding_provider": "__keep__", "embedding_model": "new"}, str(tmp_path))
    assert _saved(tmp_path)["provider"] == "gone"
    assert _saved(tmp_path)["model"] == "new"


def test_unexpected_resolver_error_is_safe_and_deferred(providers, monkeypatch):
    def fail(ref):
        raise ValueError("sensitive-detail")

    monkeypatch.setattr(providers, "resolve", fail)
    embedder = _mod("src.embeddings").embedder_from_config({"provider": "local"})
    with pytest.raises(RuntimeError) as exc:
        _ = embedder.client
    assert "local" in str(exc.value) and "ValueError" in str(exc.value)
    assert "sensitive-detail" not in str(exc.value)


def test_missing_base_url_is_runtime_error(providers, monkeypatch):
    monkeypatch.setattr(providers, "_entries", lambda: [{"name": "broken", "api_key": "placeholder"}])
    with pytest.raises(RuntimeError, match="base_url"):
        providers.resolve("broken")


def test_reserved_names_are_available_as_custom_providers(providers, monkeypatch):
    entries = [{"name": name, "base_url": "https://example.invalid/v1", "api_key": "placeholder"}
               for name in ("openai", "manual")]
    monkeypatch.setattr(providers, "_entries", lambda: entries)
    assert providers.choices() == ["openai", "custom:openai", "custom:manual"]
    for name in ("openai", "manual"):
        assert providers.resolve(f"custom:{name}")[0] == "https://example.invalid/v1"


def test_desktop_schema_prefixes_reserved_provider_names(tmp_path):
    import shutil
    from pathlib import Path

    target = tmp_path / "plugins" / "lancedb-memory"
    target.mkdir(parents=True)
    shutil.copy(Path(__file__).resolve().parents[1] / "config_schema.py", target)
    (tmp_path / "config.yaml").write_text(
        "providers:\n  openai: {}\ncustom_providers:\n  - name: manual\n"
        "plugins:\n  lancedb-memory:\n    embedding:\n      provider: stale\n", encoding="utf-8"
    )
    field = next(f for f in _schema(target / "config_schema.py").fields if f.key == "embedding_provider")
    assert [o.value for o in field.options] == ["__keep__", "openai", "custom:openai", "custom:manual", "stale"]


@pytest.mark.usefixtures("host_writer")
def test_save_embedding_uses_default_model_when_none(providers, tmp_path):
    config = _mod("src.config")
    config.save_embedding(str(tmp_path), "local", None)
    assert _saved(tmp_path)["model"] == config.DEFAULTS["embedding"]["model"]


def _run_cli(*argv):
    import argparse

    parser = argparse.ArgumentParser()
    _mod("cli").register_cli(parser)
    args = parser.parse_args(list(argv))
    args.func(args)


@pytest.mark.usefixtures("host_writer")
def test_cli_sets_provider_and_model_without_a_prompt(providers, tmp_path, capsys):
    _run_cli("embedding", "--provider", "local", "--model", "m-4")
    assert (_saved(tmp_path)["provider"], _saved(tmp_path)["model"]) == ("local", "m-4")


def test_cli_rejects_an_unknown_provider(providers, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        _run_cli("embedding", "--provider", "nope")
    assert exc.value.code == 2
    assert not (tmp_path / "config.yaml").exists()


def test_cli_lists_choices(providers, capsys):
    _run_cli("embedding", "--list")
    assert capsys.readouterr().out.split() == ["openai", "cf-gateway", "local"]


@pytest.mark.usefixtures("host_writer")
def test_cli_warns_about_stored_vectors_only_when_the_model_changes(providers, tmp_path, capsys):
    (tmp_path / "lancedb").mkdir()
    _run_cli("embedding", "--provider", "local")
    assert "Move" not in capsys.readouterr().out
    _run_cli("embedding", "--model", "another-model")
    assert "Move" in capsys.readouterr().out


def test_client_log_names_the_provider_as_the_credential_source(providers, caplog):
    embedder = _mod("src.embeddings").embedder_from_config({"provider": "cf-gateway", "model": "m"})
    with caplog.at_level("INFO"):
        _ = embedder.client
    assert "credential=provider cf-gateway" in caplog.text
    assert "api_key_env" not in caplog.text
    assert "token:print-key" not in caplog.text
