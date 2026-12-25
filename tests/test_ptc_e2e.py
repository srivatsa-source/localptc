"""End-to-end tests for PTC orchestration: happy path, 1-retry self-heal, and fallback-to-standard."""

from __future__ import annotations

import json
from typing import Any

import pytest

from api.canonicalizer import PrefixStabilityTracker, ToolResultCache
from api.demo.mock_tools import MOCK_TOOL_SCHEMAS, call_mock_tool
from api.ptc.orchestrator import run_ptc_request
from api.ptc.sandbox_runner import (
    SandboxResult,
    SandboxUnavailableError,
    is_docker_available,
    is_sandbox_image_present,
)


def _mock_chat_msg(content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "mock-model",
        "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
    }


async def _raw_tool_exec(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return await call_mock_tool(name, args, simulated_latency_ms=5.0)


@pytest.mark.asyncio
async def test_ptc_e2e_docker_happy_path() -> None:
    docker_ok, _ = is_docker_available()
    if not docker_ok or not is_sandbox_image_present():
        pytest.fail("Docker sandbox required for live E2E PTC test.")

    turn = 0

    async def llm_call(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn
        turn += 1
        if turn == 1:
            return _mock_chat_msg(
                """```python
docs = search_docs(query="kv-cache", limit=2)
issue = fetch_issue(repo="acme/localptc", issue_id=42)
pricing = get_pricing(service="gpu-inference", region="us-east-1")
metrics = query_metrics(service="localptc-api", metric="latency_p99", window="24h")
repos = list_repos(org="acme", include_archived=False)
print(f"top_doc={docs['results'][0]['id']}")
print(f"issue_severity={issue['severity']}")
print(f"monthly_usd={pricing['estimated_monthly_usd']}")
print(f"p99_ms={metrics['summary']['p99']}")
print(f"active_repos={repos['total_repos']}")
```"""
            )
        return _mock_chat_msg("All 5 tools aggregated successfully: doc-kv-01, P1, $1058.50/mo, 3 active repos.")

    tracker = PrefixStabilityTracker()
    cache = ToolResultCache()
    res = await run_ptc_request(
        {
            "model": "mock-model",
            "messages": [
                {"role": "system", "content": "Ops assistant.\nCurrent time: 2026-12-24T12:00:00Z"},
                {"role": "user", "content": "Summarize our latency issue, docs, pricing, metrics, and repos."},
            ],
            "tools": MOCK_TOOL_SCHEMAS,
        },
        llm_call=llm_call,
        raw_executor=_raw_tool_exec,
        tool_cache=cache,
        tracker=tracker,
        mode="ptc",
    )

    assert res.mode_used == "ptc"
    assert res.llm_turns == 2
    assert res.tool_calls_count == 5
    assert res.raw_tool_bytes > 18000
    assert res.sandbox_stdout is not None
    assert "top_doc=doc-kv-01" in res.sandbox_stdout
    assert "issue_severity=P1" in res.sandbox_stdout
    assert "active_repos=3" in res.sandbox_stdout
    assert res.self_healed is False
    # Second identical run should hit tool cache on all 5 calls
    turn = 0
    res2 = await run_ptc_request(
        {
            "model": "mock-model",
            "messages": [
                {"role": "system", "content": "Ops assistant.\nCurrent time: 2026-12-24T12:09:59Z"},
                {"role": "user", "content": "Summarize our latency issue, docs, pricing, metrics, and repos."},
            ],
            "tools": list(reversed(MOCK_TOOL_SCHEMAS)),
        },
        llm_call=llm_call,
        raw_executor=_raw_tool_exec,
        tool_cache=cache,
        tracker=tracker,
        mode="ptc",
    )
    assert res2.tool_cache_hits == 5
    assert res2.prefix_hash == res.prefix_hash
    assert res2.prefix_stable is True


@pytest.mark.asyncio
async def test_ptc_e2e_one_retry_self_heal() -> None:
    docker_ok, _ = is_docker_available()
    if not docker_ok or not is_sandbox_image_present():
        pytest.fail("Docker sandbox required for live self-heal test.")

    turn = 0

    async def llm_call(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn
        turn += 1
        if turn == 1:
            # Intentional syntax error on first attempt
            return _mock_chat_msg("```python\nres = search_docs(query='kv-cache'\nprint(res)\n```")
        if turn == 2:
            # Ensure traceback was supplied for self-heal
            last_msg = payload["messages"][-1]["content"]
            assert "SyntaxError" in last_msg
            return _mock_chat_msg(
                "```python\nres = search_docs(query='kv-cache')\nprint(res['results'][0]['id'])\n```"
            )
        return _mock_chat_msg("Recovered via self-heal: doc-kv-01")

    res = await run_ptc_request(
        {
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Find top doc ID."}],
            "tools": MOCK_TOOL_SCHEMAS,
        },
        llm_call=llm_call,
        raw_executor=_raw_tool_exec,
        mode="ptc",
        max_retries=1,
    )

    assert res.mode_used == "ptc"
    assert res.self_healed is True
    assert res.sandbox_attempts == 2
    assert res.llm_turns == 3
    assert res.sandbox_stdout == "doc-kv-01"


@pytest.mark.asyncio
async def test_ptc_e2e_fallback_to_standard_when_retries_exhausted(monkeypatch: pytest.MonkeyPatch) -> None:
    """If sandbox fails after exhausting retries, orchestrator must cleanly fall back to standard loop."""
    calls: list[str] = []

    async def fake_execute_with_retry(*args: Any, **kwargs: Any):
        return (
            SandboxResult(
                ok=False,
                stdout="",
                stderr="ZeroDivisionError: division by zero",
                exit_code=1,
                duration_ms=12.0,
                error_type="runtime",
                attempts=2,
            ),
            "print(1/0)",
        )

    monkeypatch.setattr("api.ptc.orchestrator.execute_with_retry", fake_execute_with_retry)

    step = 0

    async def llm_call(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal step
        step += 1
        if step == 1:
            return _mock_chat_msg("```python\nprint(1/0)\n```")
        if step == 2:
            # Standard fallback turn 1: emit tool call
            return _mock_chat_msg(
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "list_repos", "arguments": json.dumps({"org": "acme"})},
                    }
                ]
            )
        calls.append("final")
        return _mock_chat_msg("Fallback succeeded with 3 repos.")

    res = await run_ptc_request(
        {
            "model": "mock-model",
            "messages": [{"role": "user", "content": "List repos."}],
            "tools": MOCK_TOOL_SCHEMAS,
        },
        llm_call=llm_call,
        raw_executor=_raw_tool_exec,
        mode="ptc",
        max_retries=1,
    )

    assert res.mode_used == "ptc_fallback_standard"
    assert res.fallback_reason is not None
    assert "runtime" in res.fallback_reason
    assert res.tool_calls_count == 1
    assert "Fallback succeeded" in res.response["choices"][0]["message"]["content"]


@pytest.mark.asyncio
async def test_ptc_e2e_fallback_when_sandbox_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    async def raise_unavailable(*args: Any, **kwargs: Any):
        raise SandboxUnavailableError("Docker daemon offline")

    monkeypatch.setattr("api.ptc.orchestrator.execute_with_retry", raise_unavailable)

    step = 0

    async def llm_call(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal step
        step += 1
        if step == 1:
            return _mock_chat_msg("```python\nprint('hi')\n```")
        return _mock_chat_msg("Answered via standard fallback.")

    res = await run_ptc_request(
        {
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": MOCK_TOOL_SCHEMAS,
        },
        llm_call=llm_call,
        raw_executor=_raw_tool_exec,
        mode="ptc",
    )
    assert res.mode_used == "ptc_fallback_standard"
    assert "Docker daemon offline" in (res.fallback_reason or "")


def test_extract_python_code_slm_variants() -> None:
    from api.ptc.orchestrator import extract_python_code

    # ```python3 fence
    t1 = "Sure! Here is the script:\n```python3\ndocs = search_docs(query='kv-cache')\nprint(docs['results'][0]['id'])\n```"
    c1 = extract_python_code(t1, allowed_tools=["search_docs"])
    assert c1 is not None and "search_docs(" in c1 and "print(" in c1

    # ```py fence
    t2 = "```py\nres = list_repos(org='acme')\nprint(res['total_repos'])\n```"
    c2 = extract_python_code(t2, allowed_tools=["list_repos"])
    assert c2 is not None and "list_repos" in c2

    # Bare ``` fence (no language tag)
    t3 = "Here you go:\n```\nissue = fetch_issue(repo='acme/localptc', issue_id=42)\nprint(issue['severity'])\n```"
    c3 = extract_python_code(t3, allowed_tools=["fetch_issue"])
    assert c3 is not None and "fetch_issue" in c3 and "```" not in c3

    # Unfenced synchronous tool call surrounded by prose
    t4 = (
        "Let me gather the pricing info directly.\n"
        "pricing = get_pricing(service='gpu-inference', region='us-east-1')\n"
        "print(pricing['estimated_monthly_usd'])\n"
        "Hope that helps!"
    )
    c4 = extract_python_code(t4, allowed_tools=["get_pricing", "search_docs"])
    assert c4 is not None
    assert "get_pricing(" in c4
    assert "print(pricing['estimated_monthly_usd'])" in c4
    assert "Let me gather" not in c4
    assert "Hope that helps" not in c4

    # Plain prose with no tool call returns None
    assert extract_python_code("The answer is probably 42.", allowed_tools=["search_docs"]) is None


@pytest.mark.asyncio
async def test_ptc_turn1_nudge_retry_recovers_script() -> None:
    docker_ok, _ = is_docker_available()
    if not docker_ok or not is_sandbox_image_present():
        pytest.fail("Docker sandbox required for nudge retry test.")

    turn = 0

    async def llm_call(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn
        turn += 1
        if turn == 1:
            # First turn ignores PTC and outputs plain prose
            return _mock_chat_msg("I can look up the docs and pricing for you right away.")
        if turn == 2:
            # Verify nudge message was sent
            assert "Output ONLY a ```python code block" in payload["messages"][-1]["content"]
            return _mock_chat_msg(
                "```\nres = search_docs(query='kv-cache')\nprint(res['results'][0]['id'])\n```"
            )
        return _mock_chat_msg("Top doc is doc-kv-01.")

    res = await run_ptc_request(
        {
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Find top doc id."}],
            "tools": MOCK_TOOL_SCHEMAS,
        },
        llm_call=llm_call,
        raw_executor=_raw_tool_exec,
        mode="ptc",
    )

    assert res.mode_used == "ptc"
    assert res.llm_turns == 3  # turn 1 prose + nudge retry + final answer
    assert res.tool_calls_count == 1
    assert res.sandbox_stdout == "doc-kv-01"
    assert res.turn1_raw_output == "I can look up the docs and pricing for you right away."
    assert any(t["kind"] == "ptc_nudge_retry" for t in res.turn_timeline)


@pytest.mark.asyncio
async def test_default_upstream_chat_retries_429_with_header_and_backoff(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import httpx

    from api.ptc.orchestrator import default_upstream_chat

    sleeps: list[float] = []
    attempts = 0

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            req = httpx.Request("POST", url)
            if attempts == 1:
                return httpx.Response(429, headers={"Retry-After": "3"}, request=req)
            if attempts == 2:
                return httpx.Response(429, request=req)
            if attempts == 3:
                return httpx.Response(429, request=req)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
                request=req,
            )

    monkeypatch.setattr("api.ptc.orchestrator.asyncio.sleep", fake_sleep)
    monkeypatch.setattr("api.ptc.orchestrator.httpx.AsyncClient", FakeClient)

    stats: dict[str, float] = {}
    out = await default_upstream_chat(
        {"model": "test", "messages": [{"role": "user", "content": "hi"}]},
        base_url="https://api.example.com/v1",
        api_key="test-key",
        retry_stats=stats,
    )
    assert out["choices"][0]["message"]["content"] == "ok"
    assert attempts == 4
    # attempt 0 -> Retry-After: 3, attempt 1 -> backoff 10s, attempt 2 -> backoff 20s
    assert sleeps == [3.0, 10.0, 20.0]
    assert stats["retries"] == 3
    assert stats["sleep_sec"] == 33.0
    printed = capsys.readouterr().out
    assert "[429 rate-limit, retrying in 3s...]" in printed
    assert "[429 rate-limit, retrying in 10s...]" in printed
    assert "[429 rate-limit, retrying in 20s...]" in printed
