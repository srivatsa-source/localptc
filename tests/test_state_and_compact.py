"""Unit tests for state_store (previous_response_id chaining) and compactor (verbatim user preservation)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from api.compactor import compact_items, count_tokens_items, extract_compaction_threshold
from api.ptc.stub_generator import build_ptc_system_prompt, generate_stubs
from api.state_store import ResponseRecord, StateStore, new_response_id


@pytest.mark.asyncio
async def test_state_store_chains_previous_response_ids(tmp_path: Path) -> None:
    db_file = tmp_path / "state.db"
    store = StateStore(database_url=f"sqlite:///{db_file.as_posix()}", redis_url=None)
    await store.init()
    try:
        r1 = ResponseRecord(
            id=new_response_id(),
            model="qwen2.5-coder:7b",
            created_at=int(time.time()),
            input_items=[{"role": "user", "content": "First question"}],
            output_items=[{"role": "assistant", "content": "First answer"}],
        )
        await store.save_response(r1)

        r2 = ResponseRecord(
            id=new_response_id(),
            model="qwen2.5-coder:7b",
            created_at=int(time.time()),
            previous_response_id=r1.id,
            input_items=[{"role": "user", "content": "Follow-up question"}],
            output_items=[{"role": "assistant", "content": "Follow-up answer"}],
        )
        await store.save_response(r2)

        fetched = await store.get_response(r2.id)
        assert fetched is not None
        assert fetched.previous_response_id == r1.id

        chain = await store.get_chain(r2.id)
        assert [r.id for r in chain] == [r1.id, r2.id]

        items = await store.build_context_items(r2.id)
        assert [m["content"] for m in items] == [
            "First question",
            "First answer",
            "Follow-up question",
            "Follow-up answer",
        ]

        deleted = await store.delete_response(r1.id)
        assert deleted is True
        assert await store.get_response(r1.id) is None
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_state_store_stops_chain_at_compaction_checkpoint(tmp_path: Path) -> None:
    db_file = tmp_path / "compact_chain.db"
    store = StateStore(database_url=f"sqlite:///{db_file.as_posix()}", redis_url=None)
    await store.init()
    try:
        old = ResponseRecord(
            id="resp_old",
            model="qwen2.5-coder:7b",
            created_at=int(time.time()),
            input_items=[{"role": "user", "content": "Old noisy turn"}],
            output_items=[{"role": "assistant", "content": "Huge tool dump " * 200}],
        )
        await store.save_response(old)

        checkpoint = await store.save_compaction_checkpoint(
            model="qwen2.5-coder:7b",
            previous_response_id=old.id,
            compaction_item={"id": "cmp_1", "type": "compaction", "summary": "Short summary"},
            preserved_user_items=[{"role": "user", "content": "Old noisy turn"}],
        )
        latest = ResponseRecord(
            id="resp_latest",
            model="qwen2.5-coder:7b",
            created_at=int(time.time()),
            previous_response_id=checkpoint.id,
            input_items=[{"role": "user", "content": "New question"}],
            output_items=[{"role": "assistant", "content": "New answer"}],
        )
        await store.save_response(latest)

        items = await store.build_context_items(latest.id)
        assert items[0]["type"] == "compaction"
        assert items[1]["content"] == "Old noisy turn"
        assert items[2]["content"] == "New question"
        assert all("Huge tool dump" not in str(i) for i in items)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_compactor_preserves_all_user_messages_verbatim_and_shrinks_tokens() -> None:
    noisy_tool_payload = json.dumps(
        {
            "results": [
                {"id": i, "trace": "00-4bf92f3577b34da6a3ce929d0e0e0001", "notes": "verbose debug log " * 8}
                for i in range(25)
            ]
        }
    )
    items = [
        {"role": "user", "content": "Please analyze latency regression in checkout-api."},
        {"type": "function_call", "call_id": "c1", "name": "query_metrics", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "name": "query_metrics", "output": noisy_tool_payload},
        {"role": "assistant", "content": "I inspected the metrics payload. " + ("Detail line. " * 120)},
        {"role": "user", "content": "Remember: NEVER remove the canary region check! Exact ID: INC-2026-8841."},
        {"type": "function_call_output", "call_id": "c2", "name": "fetch_issue", "output": noisy_tool_payload},
    ]

    before_tokens = count_tokens_items(items)
    result = await compact_items(items, use_llm=False)

    assert result.compacted_tokens < before_tokens
    assert result.compaction_item["type"] == "compaction"
    assert result.compaction_item["encrypted_content"]
    assert result.preserved_user_items == [items[0], items[4]]
    assert result.output_items[0]["type"] == "compaction"
    assert result.output_items[1] == items[0]
    assert result.output_items[2] == items[4]
    assert extract_compaction_threshold([{"type": "compaction", "compact_threshold": 2048}]) == 2048
    assert extract_compaction_threshold([]) is None


def test_stub_generator_supports_openai_and_mcp_schemas() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search-docs",
                "description": "Search docs.",
                "parameters": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": {"type": "string", "description": "Query text"},
                        "limit": {"type": "integer", "default": 5},
                    },
                },
            },
        },
        {
            "name": "get.pricing",
            "description": "MCP pricing tool.",
            "inputSchema": {
                "type": "object",
                "required": ["service"],
                "properties": {
                    "service": {"type": "string"},
                    "region": {"type": "string", "enum": ["us-east-1", "eu-west-1"]},
                },
            },
        },
    ]
    stubs, name_map = generate_stubs(tools)
    assert "def search_docs(query: str, limit: int = 5) -> dict[str, Any]:" in stubs
    assert "def get_pricing(service: str, region: Literal['us-east-1', 'eu-west-1'] | None = None) -> dict[str, Any]:" in stubs
    assert "async def" not in stubs
    assert name_map == {"get_pricing": "get.pricing", "search_docs": "search-docs"}

    prompt, _ = build_ptc_system_prompt(tools)
    assert "synchronous" in prompt
    assert "print" in prompt
    assert "N/A" in prompt


def test_stub_generator_renders_return_schema_hints() -> None:
    from api.demo.mock_tools import MOCK_TOOL_SCHEMAS

    stubs, _ = generate_stubs(MOCK_TOOL_SCHEMAS)
    assert "Returns: {query: str, total_hits: int, results: list[{id: str, title: str, score: float}]}" in stubs
    assert "Returns: {service: str, metric: str, window: str, unit: str, summary: {min: float, max: float, avg: float, p99: float}}" in stubs
    assert "Returns: {org: str, total_repos: int, repositories: list[{name: str, stars: int, language: str, archived: bool, open_issues: int}]}" in stubs
    assert "estimated_monthly_usd: float" in stubs
    assert "severity: str" in stubs


def test_benchmark_accuracy_checker_catches_na_and_missing_values() -> None:
    from tests.benchmark import evaluate_accuracy

    good = "doc-kv-01, P1, $1058.50, 486.75 ms, active repos: 3"
    res_good = evaluate_accuracy(good, "parallel")
    assert res_good["passed"] is True
    assert res_good["score"] == 5

    bad = "doc-kv-01, P1, N/A, 486.75 ms, active repos: 3"
    res_bad = evaluate_accuracy(bad, "parallel")
    assert res_bad["passed"] is False
    assert res_bad["has_na"] is True

    chained_good = "acme/localptc-core, acme/sandbox-runner, acme/localptc-ui, total open issues: 25, p99: 486.75"
    res_chained = evaluate_accuracy(chained_good, "chained")
    assert res_chained["passed"] is True
    assert res_chained["score"] == 5
