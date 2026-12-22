"""Embedding endpoints taken from the Hermes ``providers:`` config.

Every Hermes import needed for that lives here.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

MANUAL = "openai"
"""``embedding.provider`` value meaning: use ``base_url`` + ``api_key_env``."""


def is_manual(ref: str | None) -> bool:
    return str(ref or "").strip().lower() in ("", "openai", "manual")


def _key(entry: dict[str, Any]) -> str:
    return str(entry.get("provider_key") or entry.get("name") or "").strip().lower()


def _entries() -> list[dict[str, Any]]:
    try:
        from hermes_cli.config import get_compatible_custom_providers, load_config
    except ImportError:
        return []
    config = load_config()
    disabled = {
        str(name).strip().lower()
        for name, entry in (config.get("providers") or {}).items()
        if isinstance(entry, dict)
        and str(entry.get("enabled", True)).lower() in ("false", "0", "no", "off")
    }
    return [e for e in get_compatible_custom_providers(config) if _key(e) not in disabled]


def _read_secret(name: str) -> str | None:
    from agent.secret_scope import get_secret

    return get_secret(name)


def _command_token(command: str, label: str) -> Callable[[], str]:
    # Private Hermes API, on purpose: same key_cmd parsing and caching as the main model.
    from agent.command_token_source import build_command_token_provider

    return build_command_token_provider(command, label)


def provider_names() -> list[str]:
    names = [_key(entry) for entry in _entries()]
    return [f"custom:{name}" if name in ("openai", "manual") else name for name in names]


def choices(current: str | None = None) -> list[str]:
    """Select values: manual, every provider, plus ``current`` if it no longer exists."""
    values = [MANUAL, *provider_names()]
    if current and not is_manual(current) and current not in values:
        values.append(current)
    return values


def resolve(ref: str) -> tuple[str, str | Callable[[], str]]:
    """``(base_url, api_key)`` for a named provider. Never falls back to another endpoint."""
    wanted = ref.strip().lower().removeprefix("custom:")
    entry = next(
        (e for e in _entries() if wanted in (_key(e), str(e.get("name", "")).strip().lower())),
        None,
    )
    if entry is None:
        raise RuntimeError(
            f"embedding.provider {ref!r} is not an enabled entry of `providers:` in config.yaml; "
            "run `hermes lancedb-memory embedding`"
        )
    if not entry.get("base_url"):
        raise RuntimeError(f"embedding provider {ref!r} has no base_url")
    if entry.get("key_cmd"):
        key = _command_token(entry["key_cmd"], wanted)
    elif entry.get("key_env"):
        key = _read_secret(entry["key_env"])
    else:
        key = entry.get("api_key")
    if not key:
        raise RuntimeError(f"no credential available for embedding provider {ref!r}")
    return entry["base_url"], key
