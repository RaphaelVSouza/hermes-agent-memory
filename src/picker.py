"""Interactive embedding selection, shared by setup and ``hermes lancedb-memory``."""
from __future__ import annotations

from collections.abc import Callable

from . import providers
from .config import load_config, save_embedding

MANUAL_LABEL = "openai (manual: base_url + api_key_env from config.yaml)"


def pick(hermes_home: str, select: Callable | None = None, ask: Callable = input) -> bool:
    """Ask for provider and model. False when cancelled."""
    if select is None:
        # Private Hermes API, on purpose: the native CLI select has no public equivalent.
        from hermes_cli.curses_ui import curses_radiolist as select

    embedding = load_config().get("embedding") or {}
    current = embedding.get("provider")
    current = providers.MANUAL if providers.is_manual(current) else current
    values = providers.choices(current)
    labels = [MANUAL_LABEL if v == providers.MANUAL else v for v in values]
    index = select(
        "Embedding provider", labels, selected=values.index(current), cancel_returns=-1
    )
    if index < 0:
        return False
    model = ask(f"  Embedding model [{embedding.get('model')}]: ").strip()
    save_embedding(hermes_home, values[index], model or embedding.get("model"))
    return True
