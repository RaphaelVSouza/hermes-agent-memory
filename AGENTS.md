# hermes-lancedb-memory

`lancedb-memory` memory provider for Hermes Agent, derived from `lancedb/hermes-agent-memory` (commit `6691591`, Apache-2.0, remote `upstream`).

## Layout

- `__init__.py`: registers the provider and the `lancedb_extraction` auxiliary task.
- `src/`: `provider`, `store`, `retrieval`, `extraction`, `redaction`, `embeddings`, `config`, `tools`.
- `tests/`: pytest suite. `benchmarks/`: not part of the plugin runtime.

## Commands (bash)

Set `HERMES_AGENT_DIR` to your `hermes-agent` checkout.

```bash
export HERMES_HOME="$(mktemp -d)"
python -m pytest -q -p no:cacheprovider -o pythonpath="$HERMES_AGENT_DIR"
python -m ruff check .
```

Ruff reports findings inherited from upstream: compare with `HEAD` and add no new ones.

On Windows, use native paths (`C:/...`) for both variables.

## Conventions

- Preserve the existing line endings.
- Keep the diff against upstream small; preserve `LICENSE` and authorship.
- Slug and config block: `lancedb-memory` / `plugins.lancedb-memory`. The `lancedb_*` tools and the `<hermes_home>/lancedb/` directory keep their names.
- Resolve paths through the profile's `hermes_home`; never hardcode `~/.hermes`.
- A read failure never becomes an empty result. A background write failure does not kill the thread.
- Text that is persisted or sent to models goes through `src/redaction.py`; exposed errors go through `describe_error`. Never log secrets.

## Guardrails

- Do not install the plugin or change config, profiles or `hermes-agent` without an explicit request.
- Commit, push, dependency and CI changes only on explicit request.
- Tests use a temporary `HERMES_HOME` and never reach real endpoints.

## Done

Tests pass, no new ruff findings, docs match the code, and anything unverified is reported (runtime inside Hermes, real endpoint, `hermes plugins validate`).
