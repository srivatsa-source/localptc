"""Token counter and /v1/responses/compact summarizer preserving user messages verbatim."""

from __future__ import annotations

import base64
import json
import uuid
from dataclasses import dataclass
from typing import Any

import httpx

try:
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None  # type: ignore[assignment]


_ENCODER: Any = None
_ENCODER_FAILED = False


def _get_encoder() -> Any:
    global _ENCODER, _ENCODER_FAILED
    if _ENCODER is not None:
        return _ENCODER
    if _ENCODER_FAILED or tiktoken is None:
        return None
    try:
        _ENCODER = tiktoken.get_encoding("cl100k_base")
    except Exception:
        # Offline environment without cached BPE file -> deterministic char-based estimator
        _ENCODER_FAILED = True
        return None
    return _ENCODER


def count_tokens_text(text: str) -> int:
    """Count tokens using tiktoken cl100k_base (with offline char fallback)."""
    if not text:
        return 0
    enc = _get_encoder()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return max(1, (len(text) + 3) // 4)


def item_to_text(item: Any) -> str:
    """Flatten a Chat/Responses API message or tool item to readable text for token counting."""
    if isinstance(item, str):
        return item
    if not isinstance(item, dict):
        return str(item)
    parts: list[str] = []
    if "role" in item:
        parts.append(str(item["role"]))
    content = item.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, dict):
                if isinstance(block.get("text"), str):
                    parts.append(block["text"])
                else:
                    parts.append(json.dumps(block, ensure_ascii=False))
            else:
                parts.append(str(block))
    if "tool_calls" in item:
        parts.append(json.dumps(item["tool_calls"], ensure_ascii=False))
    if item.get("type") in {"function_call", "function_call_output"}:
        parts.append(json.dumps(item, ensure_ascii=False))
    if item.get("type") == "compaction":
        parts.append(str(item.get("summary") or item.get("encrypted_content") or ""))
    if not parts:
        parts.append(json.dumps(item, ensure_ascii=False))
    return "\n".join(parts)


def count_tokens_items(items: list[dict[str, Any]]) -> int:
    """Count total tokens across a list of conversation items (including framing overhead)."""
    total = 0
    for item in items:
        total += count_tokens_text(item_to_text(item)) + 4
    return total


def extract_compaction_threshold(context_management: list[dict[str, Any]] | None) -> int | None:
    """Extract `compact_threshold` from OpenAI-style `context_management` array."""
    if not context_management:
        return None
    for entry in context_management:
        if isinstance(entry, dict) and entry.get("type") == "compaction":
            threshold = entry.get("compact_threshold")
            if isinstance(threshold, (int, float)) and threshold > 0:
                return int(threshold)
    return None


def is_user_item(item: dict[str, Any]) -> bool:
    """Identify user messages so compaction preserves them strictly verbatim."""
    if not isinstance(item, dict):
        return False
    role = item.get("role")
    if role == "user":
        return True
    if item.get("type") == "message" and role == "user":
        return True
    return False


def _deterministic_summary(non_user_items: list[dict[str, Any]], max_chars: int = 800) -> str:
    """Create a compact extractive summary of assistant/tool items without calling an LLM."""
    bullets: list[str] = []
    tool_calls = 0
    tool_outputs = 0
    assistant_msgs = 0

    for item in non_user_items:
        item_type = item.get("type", "")
        role = item.get("role", "")
        if item_type == "function_call":
            tool_calls += 1
            bullets.append(f"- Tool call `{item.get('name', 'tool')}` invoked.")
        elif item_type == "function_call_output" or role == "tool":
            tool_outputs += 1
            raw = str(item.get("output") or item.get("content") or "")
            snippet = raw.replace("\n", " ").strip()[:100]
            name = item.get("name") or item.get("call_id") or "tool"
            bullets.append(f"- Tool result ({name}, {len(raw)} chars): {snippet}...")
        elif role == "assistant":
            assistant_msgs += 1
            raw = item_to_text(item).replace("assistant\n", "", 1).replace("\n", " ").strip()
            snippet = raw[:120]
            if snippet:
                bullets.append(f"- Assistant: {snippet}{'...' if len(raw) > 120 else ''}")
        elif item_type == "compaction" and item.get("summary"):
            bullets.append(f"- Prior summary: {str(item['summary'])[:180]}")

    header = (
        f"Compacted {len(non_user_items)} prior non-user items "
        f"({assistant_msgs} assistant, {tool_calls} tool calls, {tool_outputs} tool outputs):"
    )
    summary = header + "\n" + "\n".join(bullets)
    if len(summary) > max_chars:
        summary = summary[: max_chars - 20].rstrip() + "\n... [truncated]"
    return summary


async def _llm_summarize(
    non_user_items: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout_sec: float = 20.0,
) -> str | None:
    """Summarize prior assistant/tool history using the configured upstream LLM."""
    transcript = "\n\n".join(item_to_text(i)[:600] for i in non_user_items[-20:])
    prompt = (
        "Summarize the following prior assistant responses and tool results into concise, "
        "fact-preserving bullet points (max 120 words). Keep key IDs, numbers, decisions, "
        "and file names. Do NOT invent facts.\n\n"
        f"{transcript}"
    )
    try:
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            resp = await client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 220,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            return str(text).strip() if text else None
    except Exception:
        return None


@dataclass
class CompactionResult:
    """Result returned by `compact_items`."""

    compaction_item: dict[str, Any]
    preserved_user_items: list[dict[str, Any]]
    output_items: list[dict[str, Any]]
    original_tokens: int
    compacted_tokens: int
    dropped_items: int
    method: str  # "llm" | "extractive" | "noop"


async def compact_items(
    items: list[dict[str, Any]],
    *,
    model: str = "",
    upstream_base_url: str | None = None,
    upstream_api_key: str = "ollama",
    use_llm: bool = False,
) -> CompactionResult:
    """Compact conversation history while preserving ALL user messages verbatim.

    Emits an opaque-style `{"type": "compaction", "id": "cmp_...", "encrypted_content": ..., "summary": ...}`
    item followed by every verbatim user message in original order.
    """
    original_tokens = count_tokens_items(items)
    preserved_users: list[dict[str, Any]] = []
    non_user_items: list[dict[str, Any]] = []

    for item in items:
        if is_user_item(item):
            preserved_users.append(item)
        else:
            non_user_items.append(item)

    if not non_user_items:
        compaction_item = {
            "id": f"cmp_{uuid.uuid4().hex[:20]}",
            "type": "compaction",
            "summary": "No prior assistant or tool items to compact.",
            "encrypted_content": base64.b64encode(b"noop").decode("ascii"),
            "original_tokens": original_tokens,
            "compacted_tokens": original_tokens,
            "preserved_user_turns": len(preserved_users),
            "dropped_items": 0,
        }
        return CompactionResult(
            compaction_item=compaction_item,
            preserved_user_items=preserved_users,
            output_items=list(preserved_users),
            original_tokens=original_tokens,
            compacted_tokens=original_tokens,
            dropped_items=0,
            method="noop",
        )

    method = "extractive"
    summary: str | None = None
    if use_llm and upstream_base_url and model:
        summary = await _llm_summarize(
            non_user_items,
            base_url=upstream_base_url,
            api_key=upstream_api_key,
            model=model,
        )
        if summary:
            method = "llm"

    if not summary:
        summary = _deterministic_summary(non_user_items)
        method = "extractive"

    # Keep compaction summary compact so compacted output is strictly smaller when history is large
    encoded = base64.b64encode(summary.encode("utf-8")).decode("ascii")
    compaction_item: dict[str, Any] = {
        "id": f"cmp_{uuid.uuid4().hex[:20]}",
        "type": "compaction",
        "summary": summary,
        "encrypted_content": encoded,
        "original_tokens": original_tokens,
        "preserved_user_turns": len(preserved_users),
        "dropped_items": len(non_user_items),
        "method": method,
    }

    output_items = [compaction_item, *preserved_users]
    compacted_tokens = count_tokens_items(output_items)
    compaction_item["compacted_tokens"] = compacted_tokens

    return CompactionResult(
        compaction_item=compaction_item,
        preserved_user_items=preserved_users,
        output_items=output_items,
        original_tokens=original_tokens,
        compacted_tokens=compacted_tokens,
        dropped_items=len(non_user_items),
        method=method,
    )
