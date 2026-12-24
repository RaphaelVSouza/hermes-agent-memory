"""Plugin config.

The plugin's default settings live in ``default_config.yaml`` (the single
source of truth). This module loads them and merges any user overrides from
``$HERMES_HOME/config.yaml`` under ``plugins.lancedb-memory``.

Users configure the plugin by editing ``~/.hermes/config.yaml`` — copy-paste
``default_config.yaml`` to get started. Do not edit this module or
``default_config.yaml`` to change your own setup; a plugin update overwrites
both.
"""
from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = Path(__file__).parent / "default_config.yaml"
_SLUG = "lancedb-memory"
# Upstream releases read ``plugins.lancedb``; that block is no longer consulted.
_LEGACY_SLUG = "lancedb"


def _load_defaults() -> Dict[str, Any]:
    """Load the plugin's defaults from default_config.yaml (single source).

    Returns the ``plugins.lancedb-memory`` block. Raised errors are intentional — a
    missing or malformed defaults file is a packaging bug, not a runtime
    fallback condition.
    """
    raw = yaml.safe_load(_DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    return (raw.get("plugins", {}) or {}).get("lancedb-memory", {}) or {}


DEFAULTS: Dict[str, Any] = _load_defaults()


def _deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `overlay` over `base`. Returns a new dict."""
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _warn_if_legacy_only(raw: Any, config_path: Path) -> None:
    """Warn when only the pre-rename block exists; migrating it is the user's call."""
    plugins = raw.get("plugins") if isinstance(raw, dict) else None
    if not isinstance(plugins, dict) or _LEGACY_SLUG not in plugins or _SLUG in plugins:
        return
    logger.warning(
        "%s has a legacy plugins.%s block but no plugins.%s block; the legacy block is "
        "ignored and plugin defaults are used. To migrate, rename the key plugins.%s to "
        "plugins.%s (keep its contents) and set memory.provider: %s, then start a new session.",
        config_path,
        _LEGACY_SLUG,
        _SLUG,
        _LEGACY_SLUG,
        _SLUG,
        _SLUG,
    )


def load_config() -> Dict[str, Any]:
    """Return defaults merged with user overrides from ~/.hermes/config.yaml.

    Falls back to the defaults when running outside Hermes (e.g. unit tests
    where the hermes_* modules aren't importable) or when no config.yaml exists.
    """
    try:
        from hermes_cli.config import cfg_get, read_user_config_raw
        from hermes_constants import get_hermes_home
    except ImportError:
        return copy.deepcopy(DEFAULTS)

    config_path = get_hermes_home() / "config.yaml"
    try:
        raw = read_user_config_raw(config_path)
        _warn_if_legacy_only(raw, config_path)
        user_cfg = cfg_get(raw, "plugins", "lancedb-memory", default={}) or {}
        return _deep_merge(DEFAULTS, user_cfg)
    except Exception as exc:
        # Type only: YAML errors quote the offending line, which may hold a secret.
        logger.warning(
            "Failed to load lancedb-memory plugin config (%s); using defaults", type(exc).__name__
        )
        return copy.deepcopy(DEFAULTS)


def save_plugin_config(values: Dict[str, Any], hermes_home: str) -> None:
    """Set only the given leaves under plugins.lancedb-memory in config.yaml.

    Defaults are not written, so later default changes still reach the user. The host
    store applies the keys in one locked, atomic write that leaves the rest of the file alone.
    """
    from hermes_cli.config import ConfigStore, require_readable_config_before_write

    config_path = Path(hermes_home) / "config.yaml"
    node: Any = require_readable_config_before_write(config_path)
    for key in ("plugins", _SLUG):
        node = node.get(key)
        if node is None:
            break
        if not isinstance(node, dict):
            raise ValueError(f"config.yaml: '{key}' must be a mapping; nothing was written")  # noqa: TRY004
    ConfigStore.for_path(config_path).patch_keys(set_keys=_leaves(values, f"plugins.{_SLUG}"))


def _leaves(values: dict[str, Any], prefix: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in values.items():
        path = f"{prefix}.{key}"
        out.update(_leaves(value, path) if isinstance(value, dict) else {path: value})
    return out


def save_embedding(hermes_home: str, provider: str, model: str) -> None:
    """Persist the embedding provider and model, keeping every other setting."""
    save_plugin_config(
        {"embedding": {"provider": provider, "model": model or DEFAULTS["embedding"]["model"]}},
        hermes_home,
    )
