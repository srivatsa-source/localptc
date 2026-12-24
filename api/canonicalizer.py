"""KV-Cache-Safe Prompt Canonicalizer, Prefix Stability Checker, and Tool Result Cache.

Provides:
1. Deterministic recursive sorting of tool schemas (OpenAI Chat, OpenAI Responses, MCP).
2. Volatile timestamp/request-ID stripping from system/developer prefixes with relocation
   into a trailing user context block so KV-cache prefixes stay byte-identical across turns.
3. SHA-256 prefix stability tracking backed by Redis (with in-memory fallback when offline).
4. Deterministic idempotent tool-result caching in Redis (with in-memory TTL fallback).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

try:
    import redis.asyncio as aioredis
except ImportError:  # pragma: no cover
    aioredis = None  # type: ignore[assignment]


# Patterns that silently bust KV-cache prefixes when injected into system prompts
_VOLATILE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "labeled_timestamp",
        re.compile(
            r"(?im)^[ \t]*(?:current[ _]?(?:time|date|datetime|timestamp)|today(?:'s)?[ _]?date|"
            r"server[ _]?time|now|timestamp|date|request[ _]?id|trace[ _]?id|correlation[ _]?id)"
            r"[ \t]*[:=][ \t]*[^\n]+(?:\r?\n|$)"
        ),
    ),
    (
        "iso8601_datetime",
        re.compile(
            r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
        ),
    ),
    (
        "rfc2822_datetime",
        re.compile(
            r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),\s+\d{1,2}\s+"
            r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}\s+"
            r"\d{2}:\d{2}:\d{2}(?:\s+(?:GMT|UTC|[+-]\d{4}))?\b"
        ),
    ),
    (
        "labeled_unix_epoch",
        re.compile(r"(?i)\b(?:epoch|unix[ _]?ts|ts)\s*[:=]\s*\d{10,13}\b"),
    ),
]


def _canonical_sort_value(value: Any, *, sort_required: bool = False) -> Any:
    """Recursively sort dict keys (and JSON Schema `required` lists) for determinism."""
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key in sorted(value.keys()):
            child = value[key]
            if sort_required and key == "required" and isinstance(child, list):
                if all(isinstance(x, str) for x in child):
                    result[key] = sorted(set(child))
                    continue
            result[key] = _canonical_sort_value(child, sort_required=sort_required)
        return result
    if isinstance(value, list):
        return [_canonical_sort_value(item, sort_required=sort_required) for item in value]
    return value


def canonical_json(obj: Any) -> str:
    """Serialize any JSON-compatible object to a deterministic compact string."""
    return json.dumps(
        _canonical_sort_value(obj, sort_required=True),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def get_tool_name(tool: dict[str, Any]) -> str:
    """Extract tool name from OpenAI Chat, OpenAI Responses, or MCP tool definitions."""
    if isinstance(tool.get("function"), dict) and tool["function"].get("name"):
        return str(tool["function"]["name"])
    if tool.get("name"):
        return str(tool["name"])
    return ""


def canonicalize_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Deterministically sort tool schemas and all nested keys/required arrays."""
    if not tools:
        return []
    sorted_items = [_canonical_sort_value(copy.deepcopy(t), sort_required=True) for t in tools]
    sorted_items.sort(key=lambda t: (get_tool_name(t), canonical_json(t)))
    return sorted_items


def strip_and_extract_volatiles(text: str) -> tuple[str, list[str]]:
    """Remove volatile timestamps/request IDs from a system prefix string.

    Returns (cleaned_text, relocated_fragments).
    """
    extracted: list[str] = []
    cleaned = text
    for _label, pattern in _VOLATILE_PATTERNS:
        matches = [m.group(0).strip() for m in pattern.finditer(cleaned) if m.group(0).strip()]
        if matches:
            for item in matches:
                if item not in extracted:
                    extracted.append(item)
            cleaned = pattern.sub("", cleaned)

    # Collapse excessive blank lines left behind by stripped lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    # Clean dangling empty brackets or trailing punctuation artifacts like "()" or "at ."
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = "\n".join(line.rstrip() for line in cleaned.splitlines()).strip()
    return cleaned, extracted


def _extract_text_content(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    return None


def canonicalize_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Clean volatile content from system/developer messages and relocate to last user msg.

    Preserves non-system messages untouched except for appending a compact runtime-context
    trailer on the final user message if volatile fragments were relocated.
    """
    new_messages = copy.deepcopy(messages)
    relocated: list[str] = []

    for msg in new_messages:
        role = msg.get("role", "")
        if role not in {"system", "developer"}:
            continue
        content = msg.get("content")
        text = _extract_text_content(content)
        if text is not None:
            cleaned, found = strip_and_extract_volatiles(text)
            msg["content"] = cleaned
            for item in found:
                if item not in relocated:
                    relocated.append(item)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in {"text", "input_text"}:
                    part_text = part.get("text")
                    if isinstance(part_text, str):
                        cleaned, found = strip_and_extract_volatiles(part_text)
                        part["text"] = cleaned
                        for item in found:
                            if item not in relocated:
                                relocated.append(item)

    if relocated:
        ephemeral_note = (
            "\n\n[Runtime Context relocated from system prefix for KV-cache stability: "
            + " | ".join(relocated)
            + "]"
        )
        # Relocate to the last user message so the static prefix stays cacheable
        target_idx: int | None = None
        for idx in range(len(new_messages) - 1, -1, -1):
            if new_messages[idx].get("role") == "user":
                target_idx = idx
                break

        if target_idx is not None:
            target = new_messages[target_idx]
            if isinstance(target.get("content"), str):
                target["content"] = target["content"] + ephemeral_note
            elif isinstance(target.get("content"), list):
                target["content"].append({"type": "text", "text": ephemeral_note.strip()})
            else:
                target["content"] = ephemeral_note.strip()
        else:
            new_messages.append({"role": "user", "content": ephemeral_note.strip()})

    return new_messages, relocated


@dataclass
class CanonicalizationResult:
    """Result of canonicalizing a prompt payload for KV-cache stability."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    instructions: str | None
    prefix_hash: str
    previous_prefix_hash: str | None
    stable: bool
    diff_reason: str | None
    relocated_items: list[str] = field(default_factory=list)
    session_id: str = "default"
    canonical_prefix_chars: int = 0


class PrefixStabilityTracker:
    """Tracks SHA-256 hashes of canonicalized system+tools prefixes per session."""

    def __init__(self, redis_url: str | None = None) -> None:
        self._redis_url = redis_url
        self._redis: Any = None
        self._redis_checked = False
        self._memory: dict[str, str] = {}
        self.checks = 0
        self.stable_hits = 0

    async def _get_redis(self) -> Any:
        if self._redis_checked:
            return self._redis
        self._redis_checked = True
        if not self._redis_url or aioredis is None:
            return None
        try:
            client = aioredis.from_url(self._redis_url, decode_responses=True, socket_connect_timeout=0.5)
            await client.ping()
            self._redis = client
        except Exception:
            self._redis = None
        return self._redis

    async def record_and_compare(self, session_id: str, prefix_hash: str) -> tuple[str | None, bool, str | None]:
        key = f"localptc:prefix:{session_id}"
        previous: str | None = None
        client = await self._get_redis()
        if client is not None:
            try:
                previous = await client.get(key)
                await client.set(key, prefix_hash, ex=3600)
            except Exception:
                self._redis = None
                previous = self._memory.get(session_id)
                self._memory[session_id] = prefix_hash
        else:
            previous = self._memory.get(session_id)
            self._memory[session_id] = prefix_hash

        self.checks += 1
        if previous is None:
            # First observation establishes baseline (stable baseline)
            self.stable_hits += 1
            return None, True, None
        if previous == prefix_hash:
            self.stable_hits += 1
            return previous, True, None
        return previous, False, f"Prefix hash changed: {previous[:12]} -> {prefix_hash[:12]}"

    async def close(self) -> None:
        if self._redis is not None:
            try:
                await self._redis.aclose()
            except Exception:
                pass
            self._redis = None

    @property
    def backend(self) -> str:
        return "redis" if self._redis is not None else "memory"

    @property
    def stability_rate(self) -> float:
        return round(self.stable_hits / self.checks, 4) if self.checks else 1.0


def compute_prefix_hash(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    instructions: str | None = None,
) -> tuple[str, int]:
    """Compute SHA-256 fingerprint over system/developer prefix + instructions + canonical tools."""
    prefix_messages = [m for m in messages if m.get("role") in {"system", "developer"}]
    prefix_payload = {
        "instructions": instructions or "",
        "system_messages": prefix_messages,
        "tools": tools,
    }
    serialized = canonical_json(prefix_payload)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return digest, len(serialized)


async def canonicalize_request(
    *,
    messages: list[dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    instructions: str | None = None,
    session_id: str = "default",
    tracker: PrefixStabilityTracker | None = None,
) -> CanonicalizationResult:
    """Full canonicalization pipeline for Chat Completions and Responses API requests."""
    canon_tools = canonicalize_tools(tools)
    canon_msgs, relocated = canonicalize_messages(messages or [])

    canon_instructions = instructions
    if instructions:
        cleaned_inst, found_inst = strip_and_extract_volatiles(instructions)
        canon_instructions = cleaned_inst
        for item in found_inst:
            if item not in relocated:
                relocated.append(item)

        if found_inst:
            note = (
                "\n\n[Runtime Context relocated from instructions for KV-cache stability: "
                + " | ".join(found_inst)
                + "]"
            )
            target_idx: int | None = None
            for idx in range(len(canon_msgs) - 1, -1, -1):
                if canon_msgs[idx].get("role") == "user":
                    target_idx = idx
                    break
            if target_idx is not None and isinstance(canon_msgs[target_idx].get("content"), str):
                canon_msgs[target_idx]["content"] += note
            else:
                canon_msgs.append({"role": "user", "content": note.strip()})

    prefix_hash, prefix_chars = compute_prefix_hash(canon_msgs, canon_tools, canon_instructions)
    previous_hash: str | None = None
    stable = True
    diff_reason: str | None = None

    if tracker is not None:
        previous_hash, stable, diff_reason = await tracker.record_and_compare(session_id, prefix_hash)

    return CanonicalizationResult(
        messages=canon_msgs,
        tools=canon_tools,
        instructions=canon_instructions,
        prefix_hash=prefix_hash,
        previous_prefix_hash=previous_hash,
        stable=stable,
        diff_reason=diff_reason,
        relocated_items=relocated,
        session_id=session_id,
        canonical_prefix_chars=prefix_chars,
    )


class ToolResultCache:
    """Caches idempotent tool call results in Redis (with in-memory TTL fallback)."""

    def __init__(
        self,
        redis_url: str | None = None,
        ttl_sec: int = 300,
        non_idempotent_tools: set[str] | None = None,
    ) -> None:
        self._redis_url = redis_url
        self._ttl_sec = ttl_sec
        self._non_idempotent = set(non_idempotent_tools or set())
        self._redis: Any = None
        self._redis_checked = False
        self._memory: dict[str, tuple[float, str]] = {}
        self.hits = 0
        self.misses = 0

    async def _get_redis(self) -> Any:
        if self._redis_checked:
            return self._redis
        self._redis_checked = True
        if not self._redis_url or aioredis is None:
            return None
        try:
            client = aioredis.from_url(self._redis_url, decode_responses=True, socket_connect_timeout=0.5)
            await client.ping()
            self._redis = client
        except Exception:
            self._redis = None
        return self._redis

    @staticmethod
    def build_key(tool_name: str, args: dict[str, Any]) -> str:
        digest = hashlib.sha256(canonical_json(args).encode("utf-8")).hexdigest()
        return f"localptc:toolcache:{tool_name}:{digest}"

    async def get(self, tool_name: str, args: dict[str, Any]) -> tuple[bool, Any]:
        if tool_name in self._non_idempotent:
            return False, None
        key = self.build_key(tool_name, args)
        client = await self._get_redis()
        raw: str | None = None
        if client is not None:
            try:
                raw = await client.get(key)
            except Exception:
                self._redis = None
                raw = self._mem_get(key)
        else:
            raw = self._mem_get(key)

        if raw is not None:
            self.hits += 1
            return True, json.loads(raw)
        self.misses += 1
        return False, None

    async def set(self, tool_name: str, args: dict[str, Any], result: Any) -> None:
        if tool_name in self._non_idempotent:
            return
        key = self.build_key(tool_name, args)
        payload = json.dumps(result, ensure_ascii=False)
        client = await self._get_redis()
        if client is not None:
            try:
                await client.set(key, payload, ex=self._ttl_sec)
                return
            except Exception:
                self._redis = None
        self._memory[key] = (time.monotonic() + self._ttl_sec, payload)

    def _mem_get(self, key: str) -> str | None:
        entry = self._memory.get(key)
        if entry is None:
            return None
        expires_at, val = entry
        if time.monotonic() >= expires_at:
            self._memory.pop(key, None)
            return None
        return val

    def clear_memory(self) -> None:
        self._memory.clear()

    @property
    def backend(self) -> str:
        return "redis" if self._redis is not None else "memory"

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0

    async def close(self) -> None:
        if self._redis is not None:
            try:
                await self._redis.aclose()
            except Exception:
                pass
            self._redis = None
