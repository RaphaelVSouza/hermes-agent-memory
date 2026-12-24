# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Changes in the local working tree, not a released version:

- Write `config.yaml` through the Hermes config writer: atomic, comment-preserving, and limited to the settings you chose. Setup no longer copies the plugin defaults; blocks that already contain them are left as they are.
- Write rows still queued when the provider shuts down, and warn about rows that arrive later or a writer that does not finish in time.
- Drop a pending prefetch when the user, workspace, or conversation changes, so it cannot reach another user.
- Run the prefetch, writer, and compaction threads in the host context, so they keep the active profile.
- Apply the recall visibility rule (own and shared rows) to read, delete, provenance, and dedupe by ID or hash.

- Select the embedding endpoint from Hermes providers: (Desktop panel, setup wizard, hermes lancedb-memory embedding). post_setup no longer resets embedding settings.

- Relax OpenAI, requests, and botocore dependency floors while limiting upgrades to their current major versions, improving compatibility with Hermes dependency pins.

- Rename the provider and configuration block to `lancedb-memory`. Tool names and the `lancedb/` database directory remain unchanged. Warn about a legacy-only settings block without migrating it.
- Use structured `PluginLlm` extraction with task `lancedb_extraction` and a separate system prompt. Direct construction conflicts with host guidance; host-isolated extraction is a source-inspection concern, not a reproduced result.
- Add configurable best-effort local secret redaction and sanitization on covered error paths, with dedicated tests.
- Redact keys that arrive already masked (`sk-abc...wxyz`) for the locally known prefixes, so no head or tail is stored.
- Resolve the embedding key through the Hermes profile secret scope. A missing key is now an error: there is no SDK fallback to `OPENAI_API_KEY`, which could reach a custom endpoint.
- Surface read failures, request immediate LanceDB read consistency, and keep the background writer alive after a failed batch. Failed queued rows are lost without writer-level retry.
- Correct cross-encoder query handling and rebuild the query after reranker failure; warn on degraded retrieval.

## [0.1.0]

- Initial upstream release: a LanceDB-backed Hermes memory provider exposing four tools — `lancedb_remember`, `lancedb_recall`, `lancedb_read`, and `lancedb_forget`.
- Vector recall by default, with optional hybrid (vector + BM25) retrieval and RRF / vector-biased linear / cross-encoder fusion.
- Mid-session fact extraction on pre-compress and session end, with provenance back to the source messages.
- Workspace-scoped storage, content-hash dedupe, and background auto-compaction.
- OpenAI-compatible embeddings client and LongMemEval benchmark harness under `benchmarks/`.
