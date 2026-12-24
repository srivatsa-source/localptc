"""Integration tests for FastAPI proxy endpoints (/health, /metrics, /v1/responses, /compact)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

import api.main as main_mod
from api.state_store import StateStore


@pytest.mark.asyncio
async def test_responses_chaining_and_compact_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_store = StateStore(
        database_url=f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}", redis_url=None
    )
    await test_store.init()
    monkeypatch.setattr(main_mod, "state_store", test_store)

    call_log: list[dict[str, Any]] = []

    async def fake_upstream(payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        call_log.append(payload)
        idx = len(call_log)
        return {
            "id": f"chatcmpl-{idx}",
            "object": "chat.completion",
            "model": payload.get("model", "mock"),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": f"Reply #{idx} with context length {len(payload['messages'])}",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
        }

    monkeypatch.setattr(main_mod, "default_upstream_chat", fake_upstream)

    transport = ASGITransport(app=main_mod.app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Health & metrics
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        # Turn 1
        r1 = await client.post(
            "/v1/responses",
            json={
                "model": "qwen2.5-coder:7b",
                "instructions": "Be brief.\nCurrent time: 2026-12-24T10:00:00Z",
                "input": "First question: remember code ALPHA-99.",
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["id"].startswith("resp_")
        assert d1["output_text"].startswith("Reply #1")

        # Turn 2 chained via previous_response_id
        r2 = await client.post(
            "/v1/responses",
            json={
                "model": "qwen2.5-coder:7b",
                "instructions": "Be brief.\nCurrent time: 2026-12-24T10:04:12Z",
                "previous_response_id": d1["id"],
                "input": "Second question: repeat the code.",
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["previous_response_id"] == d1["id"]
        # Prefix hash stayed stable despite different timestamps in instructions
        assert d2["localptc"]["prefix_hash"] == d1["localptc"]["prefix_hash"]
        assert d2["localptc"]["prefix_stable"] is True

        # GET /v1/responses/{id}
        g = await client.get(f"/v1/responses/{d2['id']}")
        assert g.status_code == 200
        assert g.json()["chain_length"] == 2

        # POST /v1/responses/compact preserves verbatim user turns
        c = await client.post(
            "/v1/responses/compact",
            json={"model": "qwen2.5-coder:7b", "previous_response_id": d2["id"], "use_llm": False},
        )
        assert c.status_code == 200
        cd = c.json()
        assert cd["object"] == "response.compaction"
        assert cd["preserved_user_turns"] == 2
        assert cd["output"][0]["type"] == "compaction"
        assert "ALPHA-99" in cd["output"][1]["content"]
        assert "repeat the code" in cd["output"][2]["content"]

        # Metrics endpoint
        m = await client.get("/metrics")
        assert m.status_code == 200
        assert m.json()["requests"]["total"] >= 2

    await test_store.close()
