"""LLM fact extraction for LanceDB memory."""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from .redaction import describe_error

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM = """Extract durable workspace memories from this conversation.
Return JSON with a facts array. Each fact has:
  content    - one concise durable fact
  abstract   - optional one-sentence summary
  category   - preference, entity, event, case, pattern, or general
  tags       - short search tags
  evidence   - message indexes that support the fact

Skip trivial, temporary, repeated, or purely session-local details."""

EXTRACTION_INSTRUCTIONS = "Extract durable memories from the transcript below as a JSON object with a facts array."

VALID_CATEGORIES = {"preference", "entity", "event", "case", "pattern", "general"}


class ExtractionFailure(list):
    """An extraction failed; callers may retry without confusing it with no facts."""


def format_messages_with_indexes(messages: List[Dict[str, Any]]) -> str:
    lines = []
    for idx, message in enumerate(messages):
        role = message.get("role", "")
        if role not in {"user", "assistant"}:
            continue
        content = str(message.get("content") or "").strip()
        if not content:
            continue
        lines.append(f"[{idx}] {role}: {content}")
    return "\n\n".join(lines)


def extract(messages: List[Dict[str, Any]], context: Dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Extract durable facts through the host-owned plugin LLM (``lancedb_extraction`` task)."""
    if not messages:
        return []
    transcript = format_messages_with_indexes(messages)
    if not transcript:
        # Only system/tool/empty messages: nothing to extract, no LLM call.
        return []
    try:
        from agent.plugin_llm import PluginLlm

        result = PluginLlm(plugin_id="lancedb-memory").complete_structured(
            instructions=EXTRACTION_INSTRUCTIONS,
            system_prompt=EXTRACTION_SYSTEM,
            input=[{"type": "text", "text": transcript}],
            json_mode=True,
            task="lancedb_extraction",
            purpose="memory extraction",
        )
    except Exception as exc:
        logger.warning("lancedb extraction call failed: %s", describe_error(exc))
        return ExtractionFailure()

    payload = getattr(result, "parsed", None)
    if not isinstance(payload, dict):
        logger.warning(
            "lancedb extraction returned a non-object payload (%s); no facts extracted",
            type(payload).__name__,
        )
        return ExtractionFailure()

    if "facts" not in payload:
        logger.warning("lancedb extraction payload has no 'facts' key; no facts extracted")
        return ExtractionFailure()
    facts = payload["facts"]
    if not isinstance(facts, list):
        logger.warning(
            "lancedb extraction 'facts' is %s, expected a list; no facts extracted",
            type(facts).__name__,
        )
        return ExtractionFailure()
    cleaned = []
    for fact in facts:
        if not isinstance(fact, dict):
            continue
        content = str(fact.get("content") or "").strip()
        if not content:
            continue
        category = str(fact.get("category") or "general").strip()
        if category not in VALID_CATEGORIES:
            category = "general"
        evidence = fact.get("evidence") or []
        if not isinstance(evidence, list):
            evidence = []
        tags = fact.get("tags") or []
        if not isinstance(tags, list):
            tags = []
        cleaned.append(
            {
                "content": content,
                "abstract": str(fact.get("abstract") or "").strip(),
                "category": category,
                "tags": [str(tag).strip() for tag in tags if str(tag).strip()],
                "evidence": [int(i) for i in evidence if isinstance(i, int) or str(i).isdigit()],
            }
        )
    return cleaned
