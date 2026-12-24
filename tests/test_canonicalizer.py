"""Unit tests for api.canonicalizer (tool sorting, volatile stripping, prefix stability, Redis cache)."""

from __future__ import annotations

import pytest

from api.canonicalizer import (
    PrefixStabilityTracker,
    ToolResultCache,
    canonicalize_request,
    canonicalize_tools,
    strip_and_extract_volatiles,
)


def test_tool_schema_sorting_is_byte_deterministic() -> None:
    tools_a = [
        {
            "type": "function",
            "function": {
                "name": "query_metrics",
                "parameters": {
                    "type": "object",
                    "required": ["metric", "service"],
                    "properties": {"metric": {"type": "string"}, "service": {"type": "string"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "fetch_issue",
                "parameters": {
                    "properties": {"issue_id": {"type": "integer"}, "repo": {"type": "string"}},
                    "required": ["repo", "issue_id"],
                    "type": "object",
                },
            },
        },
    ]
    tools_b = list(reversed(tools_a))
    # Flip key order inside second copy
    tools_b[0] = {
        "function": {
            "parameters": {
                "type": "object",
                "properties": {"repo": {"type": "string"}, "issue_id": {"type": "integer"}},
                "required": ["issue_id", "repo"],
            },
            "name": "fetch_issue",
        },
        "type": "function",
    }

    canon_a = canonicalize_tools(tools_a)
    canon_b = canonicalize_tools(tools_b)

    assert canon_a == canon_b
    assert [t["function"]["name"] for t in canon_a] == ["fetch_issue", "query_metrics"]
    assert canon_a[0]["function"]["parameters"]["required"] == ["issue_id", "repo"]


def test_strip_volatile_timestamps_and_request_ids() -> None:
    raw = (
        "You are a precise engineering assistant.\n"
        "Current time: 2026-12-24T17:39:06+05:30\n"
        "Request ID: req_98a7bc65\n"
        "Always return concise factual summaries."
    )
    cleaned, relocated = strip_and_extract_volatiles(raw)
    assert "2026-12-24" not in cleaned
    assert "req_98a7bc65" not in cleaned
    assert "You are a precise engineering assistant." in cleaned
    assert "Always return concise factual summaries." in cleaned
    assert len(relocated) >= 2


@pytest.mark.asyncio
async def test_prefix_hash_stays_stable_across_volatile_timestamps_and_tool_reorder() -> None:
    tracker = PrefixStabilityTracker(redis_url=None)
    tools_v1 = [
        {"type": "function", "function": {"name": "b_tool", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "a_tool", "parameters": {"type": "object", "properties": {}}}},
    ]
    tools_v2 = list(reversed(tools_v1))

    res1 = await canonicalize_request(
        messages=[
            {
                "role": "system",
                "content": "Helpful assistant.\nCurrent time: 2026-12-24T10:00:00Z\nRequest ID: abc123",
            },
            {"role": "user", "content": "Check service health."},
        ],
        tools=tools_v1,
        session_id="sess-1",
        tracker=tracker,
    )
    res2 = await canonicalize_request(
        messages=[
            {
                "role": "system",
                "content": "Helpful assistant.\nCurrent time: 2026-12-24T10:05:42Z\nRequest ID: xyz789",
            },
            {"role": "user", "content": "Check service health."},
        ],
        tools=tools_v2,
        session_id="sess-1",
        tracker=tracker,
    )

    assert res1.prefix_hash == res2.prefix_hash
    assert res1.stable is True
    assert res2.stable is True
    assert tracker.stability_rate == 1.0
    # Relocated timestamps must appear in trailing user message so info is not lost
    assert "2026-12-24T10:00:00Z" in res1.messages[-1]["content"]
    assert "2026-12-24T10:05:42Z" in res2.messages[-1]["content"]
    # Static system prefix must NOT contain timestamps
    assert "2026-12-24" not in res1.messages[0]["content"]
    assert "2026-12-24" not in res2.messages[0]["content"]


@pytest.mark.asyncio
async def test_prefix_tracker_detects_real_prefix_change() -> None:
    tracker = PrefixStabilityTracker(redis_url=None)
    r1 = await canonicalize_request(
        messages=[{"role": "system", "content": "Role A"}, {"role": "user", "content": "Hi"}],
        tools=[],
        session_id="sess-drift",
        tracker=tracker,
    )
    r2 = await canonicalize_request(
        messages=[{"role": "system", "content": "Role B"}, {"role": "user", "content": "Hi"}],
        tools=[],
        session_id="sess-drift",
        tracker=tracker,
    )
    assert r1.stable is True
    assert r2.stable is False
    assert r2.diff_reason is not None


@pytest.mark.asyncio
async def test_tool_result_cache_deterministic_and_respects_non_idempotent() -> None:
    cache = ToolResultCache(redis_url=None, ttl_sec=60, non_idempotent_tools={"write_issue"})

    hit, val = await cache.get("search_docs", {"limit": 5, "query": "kv-cache"})
    assert hit is False and val is None

    await cache.set("search_docs", {"limit": 5, "query": "kv-cache"}, {"hits": [1, 2, 3]})
    # Different key order must produce the exact same cache key
    hit, val = await cache.get("search_docs", {"query": "kv-cache", "limit": 5})
    assert hit is True
    assert val == {"hits": [1, 2, 3]}
    assert cache.hits == 1
    assert cache.misses == 1

    # Non-idempotent tool is never cached
    await cache.set("write_issue", {"title": "boom"}, {"id": 99})
    hit, _ = await cache.get("write_issue", {"title": "boom"})
    assert hit is False
