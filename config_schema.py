"""Desktop config panel. May import only ``plugins.memory.config_schema`` from Hermes."""
from __future__ import annotations

from pathlib import Path

import yaml
from plugins.memory.config_schema import (
    KIND_SELECT,
    KIND_TEXT,
    STORAGE_PROVIDER,
    ProviderConfigSchema,
    ProviderField,
    ProviderFieldOption,
)


def _provider_name(name) -> str:
    value = str(name).strip().lower()
    return f"custom:{value}" if value in ("openai", "manual") else value


def _provider_values() -> list[str]:
    """Return manual and profile providers as read when the panel first loads."""
    values = ["openai"]
    try:
        path = Path(__file__).parents[2] / "config.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
        for name, entry in (config.get("providers") or {}).items():
            enabled = str((entry or {}).get("enabled", True)).lower()
            if enabled not in ("false", "0", "no", "off"):
                values.append(_provider_name(name))
        for entry in config.get("custom_providers") or []:
            values.append(_provider_name(entry.get("name", "")))
        current = config.get("plugins", {}).get("lancedb-memory", {}).get("embedding", {})
        if current.get("provider") not in (None, "", "manual"):
            values.append(current["provider"])
    except (OSError, AttributeError, TypeError, yaml.YAMLError):
        pass
    return list(dict.fromkeys(v for v in values if v))


def _options(values) -> tuple:
    return tuple(ProviderFieldOption(value=v, label=v) for v in values)


CONFIG_SCHEMA = ProviderConfigSchema(
    name="lancedb-memory",
    label="LanceDB memory",
    storage=STORAGE_PROVIDER,
    fields=(
        ProviderField(
            key="embedding_provider", label="Embedding provider", kind=KIND_SELECT,
            default="__keep__",
            options=(ProviderFieldOption(value="__keep__", label="Keep current setting"), *_options(_provider_values())),
            inline=True,
            description="A name from `providers:`, or openai = base_url/api_key_env in config.yaml.",
        ),
        ProviderField(
            key="embedding_model", label="Embedding model", kind=KIND_TEXT,
            default="text-embedding-3-small", inline=True,
            description="Changing models needs a new store (move <home>/lancedb aside).",
        ),
        ProviderField(
            key="retrieval_mode", label="Recall mode", kind=KIND_SELECT,
            default="vector", options=_options(["vector", "hybrid", "fts"]),
        ),
        ProviderField(
            key="reranker_type", label="Reranker", kind=KIND_SELECT,
            default="rrf", options=_options(["rrf", "cross-encoder"]),
        ),
    ),
)
