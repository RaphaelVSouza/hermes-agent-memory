"""``hermes lancedb-memory`` subcommands (shown only while this provider is active)."""
from __future__ import annotations

import sys
from pathlib import Path


def register_cli(subparser) -> None:
    subs = subparser.add_subparsers(dest="lancedb_command")
    embedding = subs.add_parser("embedding", help="Choose the embedding provider and model")
    embedding.add_argument("--provider", help="a `providers:` name, or openai for manual settings")
    embedding.add_argument("--model", help="embedding model id")
    embedding.add_argument("--list", action="store_true", help="list provider choices")
    embedding.add_argument("--test", action="store_true", help="embed one string with the result")
    subparser.set_defaults(func=_run)


def _run(args) -> None:
    if getattr(args, "lancedb_command", None) != "embedding":
        print("Usage: hermes lancedb-memory embedding [--provider N] [--model M] [--list] [--test]")
        return
    from hermes_constants import get_hermes_home

    from .src import providers
    from .src.config import load_config, save_embedding
    from .src.picker import pick

    home = str(get_hermes_home())
    if args.list:
        print("\n".join(providers.choices()))
        return
    before = dict(load_config().get("embedding") or {})
    if args.provider or args.model:
        chosen = args.provider or before.get("provider") or providers.MANUAL
        if not providers.is_manual(chosen) and chosen not in providers.provider_names():
            print(f"Unknown provider: {chosen}. Choices: {', '.join(providers.choices())}")
            raise SystemExit(2)
        save_embedding(home, chosen, args.model or before.get("model"))
    elif not args.test:
        if not sys.stdin.isatty():
            print(f"provider={before.get('provider')} model={before.get('model')}")
            return
        if not pick(home):
            print("Cancelled.")
            return

    after = load_config().get("embedding") or {}
    changed = (before.get("provider"), before.get("model")) != (after.get("provider"), after.get("model"))
    if changed and (Path(home) / "lancedb").exists():
        print(f"Note: stored vectors came from the previous model. Move {Path(home) / 'lancedb'} aside")
        print("before using a different model.")
    if args.test:
        from .src.embeddings import embedder_from_config
        from .src.redaction import describe_error

        try:
            dim = len(embedder_from_config(after).embed_one("connection test"))
        except Exception as exc:  # noqa: BLE001 - any failure is the test result
            print(f"Embedding test failed: {describe_error(exc)}")
            raise SystemExit(1)
        print(f"Embedding test ok (dim {dim}).")
