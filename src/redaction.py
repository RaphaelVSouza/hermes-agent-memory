"""Local secret redaction for text that leaves the plugin or is persisted.

Text is scrubbed before it is written to LanceDB and before it is sent to the
embeddings endpoint or the extraction LLM. The host's public redactor
(``agent.redact.redact_sensitive_text``, listed in ``plugin_api.json``) runs
after the local patterns when Hermes is importable; the local patterns keep
the PRD's coverage when it is not. Logs carry only per-category counts, never
captured values.
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

_MAX_ERROR_CHARS = 300

# Names are matched case-sensitively (``.env`` convention) and values need 8+
# characters, so technical text such as ``max_tokens=4096`` stays untouched.
_ENV_NAME = r"[A-Z0-9_]*(?:SECRET|TOKEN|PASSWORD|API_KEY|PRIVATE_KEY)[A-Z0-9_]*"

_BUILTIN_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "pem_private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED:pem_private_key]",
    ),
    (
        "env_secret",
        re.compile(rf"\b({_ENV_NAME})(\s*[=:]\s*)(['\"]?)([^\s'\"]{{8,}})\3"),
        r"\1\2\3[REDACTED:env_secret]\3",
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
        r"\1[REDACTED:bearer_token]",
    ),
    (
        "api_key",
        re.compile(
            r"(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{30,}"
            r"|gh[pousr]_[A-Za-z0-9]{20,}|xox[abprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16})"
        ),
        "[REDACTED:api_key]",
    ),
    (
        # A key another layer already masked (``sk-abc...wxyz``) still leaks
        # its head and tail.
        "masked_api_key",
        re.compile(
            r"(?<![A-Za-z0-9])(?:sk-|AIza|gh[pousr]_|xox[abprs]-|AKIA)"
            r"[A-Za-z0-9_-]{0,6}\.\.\.[A-Za-z0-9_-]{4}(?![A-Za-z0-9_-])"
        ),
        "[REDACTED:api_key]",
    ),
)


def _host_redact(text: str, *, urls: bool = False) -> str:
    """Apply the host redactor when Hermes is importable; local passes already ran."""
    try:
        from agent.redact import redact_sensitive_text
    except ImportError:
        return text
    try:
        return redact_sensitive_text(text, force=True, redact_url_credentials=urls)
    except Exception as exc:
        # The local passes already covered the PRD categories; keep their result.
        logger.warning("lancedb host redactor failed (%s); using local patterns only", type(exc).__name__)
        return text


def _compile_extra(patterns: Any) -> tuple[re.Pattern[str], ...]:
    if not isinstance(patterns, list):
        if patterns:
            logger.warning("lancedb redaction.extra_patterns must be a list; ignoring it")
        return ()
    compiled = []
    for index, pattern in enumerate(patterns):
        if not isinstance(pattern, str) or not pattern.strip():
            logger.warning("lancedb redaction.extra_patterns[%d] is empty or not a string; skipped", index)
            continue
        try:
            compiled.append(re.compile(pattern))
        except re.error as exc:
            logger.warning("lancedb redaction.extra_patterns[%d] does not compile (%s); skipped", index, exc)
    return tuple(compiled)


@dataclass(frozen=True)
class Redactor:
    """Masks secrets in text; ``enabled=False`` turns every pass off."""

    enabled: bool = True
    extra_patterns: tuple[re.Pattern[str], ...] = ()

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> Redactor:
        cfg = cfg if isinstance(cfg, Mapping) else {}
        return cls(
            enabled=bool(cfg.get("enabled", True)),
            extra_patterns=_compile_extra(cfg.get("extra_patterns") or []),
        )

    def redact_with_counts(self, text: Any) -> tuple[str, Counter]:
        counts: Counter = Counter()
        value = "" if text is None else str(text)
        if not self.enabled or not value:
            return value, counts
        for category, pattern, replacement in _BUILTIN_PATTERNS:
            value, hits = pattern.subn(replacement, value)
            counts[category] += hits
        for pattern in self.extra_patterns:
            value, hits = pattern.subn("[REDACTED:custom]", value)
            counts["custom"] += hits
        hosted = _host_redact(value)
        if hosted != value:
            counts["host"] += 1
        return hosted, +counts

    def redact(self, text: Any) -> str:
        value, counts = self.redact_with_counts(text)
        if counts:
            logger.info("lancedb redaction applied: %s", dict(sorted(counts.items())))
        return value

    def redact_list(self, values: Iterable[Any]) -> list[str]:
        return [self.redact(value) for value in values]

    def redact_messages(self, messages: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Return copies with redacted ``content``; the caller's list is not mutated."""
        out = []
        for message in messages:
            copy = dict(message)
            if isinstance(copy.get("content"), str):
                copy["content"] = self.redact(copy["content"])
            out.append(copy)
        return out


_ERROR_REDACTOR = Redactor()


def describe_error(exc: BaseException) -> str:
    """Safe one-line description of ``exc`` for logs and tool/prefetch output.

    HTTP errors are reduced to class name and status code so response bodies
    (which may echo request input or credentials) never surface.
    """
    name = type(exc).__name__
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    if isinstance(status, int):
        return f"{name} (HTTP {status})"
    if response is not None or getattr(exc, "body", None) is not None:
        return name
    message, _ = _ERROR_REDACTOR.redact_with_counts(" ".join(str(exc).split()))
    message = _host_redact(message, urls=True)
    if len(message) > _MAX_ERROR_CHARS:
        message = message[: _MAX_ERROR_CHARS - 3] + "..."
    return f"{name}: {message}" if message else name
