"""LocalPTC FastAPI proxy: /v1/chat/completions, /v1/responses, /compact, /metrics, /ws/traces."""

from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from api.canonicalizer import (
    PrefixStabilityTracker,
    ToolResultCache,
    canonicalize_request,
)
from api.compactor import (
    compact_items,
    count_tokens_items,
    count_tokens_text,
    extract_compaction_threshold,
    is_user_item,
)
from api.config import settings
from api.demo.mock_tools import MOCK_TOOL_SCHEMAS, call_mock_tool
from api.ptc.orchestrator import (
    OrchestratorResult,
    default_upstream_chat,
    run_ptc_request,
    run_standard_loop,
)
from api.ptc.sandbox_runner import (
    is_docker_available,
    is_sandbox_image_present,
    warm_sandbox_pool,
)
from api.state_store import ResponseRecord, StateStore, new_response_id


class TraceHub:
    """In-memory ring buffer + WebSocket fan-out for live observability traces."""

    def __init__(self, max_events: int = 100) -> None:
        self._events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self._clients: set[WebSocket] = set()
        self.total_requests = 0
        self.ptc_requests = 0
        self.standard_requests = 0
        self.fallback_requests = 0
        self.total_tokens_saved_est = 0
        self.latest_benchmark: dict[str, Any] | None = None

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def emit(self, event: dict[str, Any]) -> None:
        self._events.append(event)
        mode = event.get("mode_used")
        if mode in {"ptc", "standard", "ptc_fallback_standard"}:
            self.total_requests += 1
            if mode == "ptc":
                self.ptc_requests += 1
            elif mode == "standard":
                self.standard_requests += 1
            else:
                self.fallback_requests += 1

        dead: list[WebSocket] = []
        payload = json.dumps(event, ensure_ascii=False)
        for ws in list(self._clients):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        return list(self._events)[-limit:]


# Shared runtime components
state_store = StateStore(database_url=settings.DATABASE_URL, redis_url=settings.REDIS_URL)
prefix_tracker = PrefixStabilityTracker(redis_url=settings.REDIS_URL)
tool_cache = ToolResultCache(redis_url=settings.REDIS_URL, ttl_sec=settings.TOOL_CACHE_TTL_SEC)
trace_hub = TraceHub()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await state_store.init()
    warm_sandbox_pool.reset_for_reuse()
    warm_sandbox_pool.schedule_refill()
    yield
    await warm_sandbox_pool.shutdown()
    await state_store.close()
    await prefix_tracker.close()
    await tool_cache.close()


app = FastAPI(
    title="LocalPTC Proxy",
    version="0.1.0",
    description="Programmatic Tool Calling, Stateful /v1/responses & Auto-Compaction Proxy for Local LLMs",
    lifespan=lifespan,
)

cors_origins = [o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def default_tool_executor(name: str, args: dict[str, Any]) -> Any:
    """Route tool invocations either to the in-process mock tools or HTTP mock-tools server."""
    if settings.MOCK_TOOLS_IN_PROCESS:
        return await call_mock_tool(name, args, simulated_latency_ms=40.0)
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(f"{settings.MOCK_TOOLS_URL.rstrip('/')}/tools/{name}", json=args)
        resp.raise_for_status()
        return resp.json()


class ResponsesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(default_factory=lambda: settings.DEFAULT_MODEL)
    input: Any = ""
    instructions: str | None = None
    previous_response_id: str | None = None
    tools: list[dict[str, Any]] | None = None
    context_management: list[dict[str, Any]] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    temperature: float | None = None
    max_output_tokens: int | None = None


class CompactRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(default_factory=lambda: settings.DEFAULT_MODEL)
    input: list[dict[str, Any]] | str | None = None
    previous_response_id: str | None = None
    use_llm: bool = False


class BenchmarkRunRequest(BaseModel):
    mode: str = "mock"  # "mock" | "ollama" | "openai" | "auto"
    scenario: str = "chained"  # "chained" | "parallel"
    model: str | None = None
    num_ctx: int = 8192


def _normalize_input_to_items(raw_input: Any) -> list[dict[str, Any]]:
    if isinstance(raw_input, str):
        return [{"role": "user", "content": raw_input}] if raw_input else []
    if isinstance(raw_input, list):
        items: list[dict[str, Any]] = []
        for entry in raw_input:
            if isinstance(entry, str):
                items.append({"role": "user", "content": entry})
            elif isinstance(entry, dict):
                items.append(entry)
        return items
    if isinstance(raw_input, dict):
        return [raw_input]
    return []


def _items_to_chat_messages(items: list[dict[str, Any]], instructions: str | None = None) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if instructions:
        messages.append({"role": "system", "content": instructions})
    for item in items:
        item_type = item.get("type")
        if item_type == "compaction":
            summary = item.get("summary") or "Prior conversation context was compacted."
            messages.append(
                {
                    "role": "system",
                    "content": f"[Compacted prior context]\n{summary}",
                }
            )
            continue
        if item_type == "function_call_output":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item.get("call_id", "call_0"),
                    "name": item.get("name", "tool"),
                    "content": str(item.get("output", "")),
                }
            )
            continue
        if "role" in item:
            messages.append({"role": item["role"], "content": item.get("content", "")})
    return messages


def _extract_assistant_text(chat_resp: dict[str, Any]) -> str:
    choices = chat_resp.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "")


@app.get("/health")
async def health() -> dict[str, Any]:
    docker_ok, docker_info = is_docker_available()
    image_ok = is_sandbox_image_present() if docker_ok else False
    return {
        "status": "ok",
        "version": "0.1.0",
        "backends": state_store.backend_info,
        "cache_backend": tool_cache.backend,
        "prefix_backend": prefix_tracker.backend,
        "sandbox": {
            "docker_available": docker_ok,
            "docker_info": docker_info,
            "image": settings.SANDBOX_IMAGE,
            "image_present": image_ok,
        },
        "upstream_base_url": settings.UPSTREAM_BASE_URL,
        "default_model": settings.DEFAULT_MODEL,
    }


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    x_localptc_mode: str | None = Header(default=None),
    x_localptc_session: str | None = Header(default="default"),
) -> dict[str, Any]:
    body: dict[str, Any] = await request.json()
    mode = (x_localptc_mode or body.pop("localptc_mode", None) or settings.PTC_DEFAULT_MODE).lower()
    session_id = x_localptc_session or body.pop("localptc_session", None) or "default"

    if mode not in {"auto", "ptc", "standard"}:
        raise HTTPException(status_code=400, detail=f"Invalid LocalPTC mode: {mode}")

    try:
        if mode == "standard":
            result: OrchestratorResult = await run_standard_loop(
                body,
                llm_call=default_upstream_chat,
                raw_executor=default_tool_executor,
                tool_cache=tool_cache,
                tracker=prefix_tracker,
                session_id=session_id,
                trace_cb=trace_hub.emit,
            )
        else:
            result = await run_ptc_request(
                body,
                llm_call=default_upstream_chat,
                raw_executor=default_tool_executor,
                tool_cache=tool_cache,
                tracker=prefix_tracker,
                session_id=session_id,
                mode=mode,
                trace_cb=trace_hub.emit,
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Upstream LLM error: {exc}") from exc

    response = dict(result.response)
    response["localptc"] = {
        "trace_id": result.trace_id,
        "mode_used": result.mode_used,
        "llm_turns": result.llm_turns,
        "duration_ms": result.duration_ms,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "total_tokens": result.total_tokens,
        "prefix_hash": result.prefix_hash,
        "prefix_stable": result.prefix_stable,
        "relocated_items": result.relocated_items,
        "tool_calls_count": result.tool_calls_count,
        "tool_cache_hits": result.tool_cache_hits,
        "self_healed": result.self_healed,
        "fallback_reason": result.fallback_reason,
    }
    return response


@app.post("/v1/responses")
async def create_response(
    req: ResponsesRequest,
    x_localptc_mode: str | None = Header(default=None),
) -> dict[str, Any]:
    await state_store.init()
    session_id = req.metadata.get("session_id") or req.previous_response_id or "responses-default"
    mode = (x_localptc_mode or settings.PTC_DEFAULT_MODE).lower()

    history_items: list[dict[str, Any]] = []
    if req.previous_response_id:
        prev = await state_store.get_response(req.previous_response_id)
        if prev is None:
            raise HTTPException(
                status_code=404,
                detail=f"previous_response_id `{req.previous_response_id}` not found",
            )
        history_items = await state_store.build_context_items(req.previous_response_id)

    new_items = _normalize_input_to_items(req.input)
    combined_items = [*history_items, *new_items]

    # Auto-compaction if context_management specifies compact_threshold
    compaction_applied: dict[str, Any] | None = None
    threshold = extract_compaction_threshold(req.context_management)
    current_tokens = count_tokens_items(combined_items)
    if threshold is not None and current_tokens >= threshold:
        comp_res = await compact_items(
            combined_items,
            model=req.model,
            upstream_base_url=settings.UPSTREAM_BASE_URL,
            upstream_api_key=settings.UPSTREAM_API_KEY,
            use_llm=settings.ENABLE_LLM_COMPACTION,
        )
        combined_items = comp_res.output_items
        compaction_applied = comp_res.compaction_item

    chat_messages = _items_to_chat_messages(combined_items, instructions=req.instructions)
    canon = await canonicalize_request(
        messages=chat_messages,
        tools=req.tools or [],
        instructions=req.instructions,
        session_id=session_id,
        tracker=prefix_tracker,
    )

    chat_body: dict[str, Any] = {
        "model": req.model,
        "messages": canon.messages,
    }
    if req.tools:
        chat_body["tools"] = canon.tools
    if req.temperature is not None:
        chat_body["temperature"] = req.temperature
    if req.max_output_tokens is not None:
        chat_body["max_tokens"] = req.max_output_tokens

    try:
        orch = await run_ptc_request(
            chat_body,
            llm_call=default_upstream_chat,
            raw_executor=default_tool_executor,
            tool_cache=tool_cache,
            tracker=None,  # Already tracked above
            session_id=session_id,
            mode=mode,
            trace_cb=trace_hub.emit,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Upstream LLM error: {exc}") from exc

    assistant_text = _extract_assistant_text(orch.response)
    output_items: list[dict[str, Any]] = [
        {
            "id": new_response_id("msg"),
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": assistant_text}],
        }
    ]
    # Also persist canonical text form for clean replay
    stored_output = [{"role": "assistant", "content": assistant_text}]

    usage = {
        "input_tokens": orch.input_tokens or count_tokens_items(chat_messages),
        "output_tokens": orch.output_tokens or count_tokens_text(assistant_text),
        "total_tokens": (orch.input_tokens or 0) + (orch.output_tokens or 0),
    }

    record = ResponseRecord(
        id=new_response_id("resp"),
        model=req.model,
        created_at=int(time.time()),
        previous_response_id=req.previous_response_id,
        instructions=canon.instructions,
        input_items=new_items,
        output_items=stored_output,
        compaction_items=[compaction_applied] if compaction_applied else [],
        usage=usage,
        metadata={
            **req.metadata,
            "mode_used": orch.mode_used,
            "prefix_hash": canon.prefix_hash,
            "prefix_stable": canon.stable,
            "auto_compacted": compaction_applied is not None,
        },
        status="completed",
    )
    await state_store.save_response(record)

    return {
        "id": record.id,
        "object": "response",
        "created_at": record.created_at,
        "status": "completed",
        "model": record.model,
        "previous_response_id": record.previous_response_id,
        "output_text": assistant_text,
        "output": output_items,
        "usage": usage,
        "compaction": compaction_applied,
        "metadata": record.metadata,
        "localptc": {
            "trace_id": orch.trace_id,
            "mode_used": orch.mode_used,
            "llm_turns": orch.llm_turns,
            "duration_ms": orch.duration_ms,
            "prefix_hash": canon.prefix_hash,
            "prefix_stable": canon.stable,
            "auto_compacted": compaction_applied is not None,
        },
    }


@app.post("/v1/responses/compact")
async def compact_response(req: CompactRequest) -> dict[str, Any]:
    await state_store.init()
    items: list[dict[str, Any]] = []
    if req.previous_response_id:
        prev = await state_store.get_response(req.previous_response_id)
        if prev is None:
            raise HTTPException(
                status_code=404,
                detail=f"previous_response_id `{req.previous_response_id}` not found",
            )
        items.extend(await state_store.build_context_items(req.previous_response_id))

    if req.input is not None:
        items.extend(_normalize_input_to_items(req.input))

    result = await compact_items(
        items,
        model=req.model,
        upstream_base_url=settings.UPSTREAM_BASE_URL,
        upstream_api_key=settings.UPSTREAM_API_KEY,
        use_llm=req.use_llm,
    )

    checkpoint = await state_store.save_compaction_checkpoint(
        model=req.model,
        previous_response_id=req.previous_response_id,
        compaction_item=result.compaction_item,
        preserved_user_items=result.preserved_user_items,
        usage={
            "original_tokens": result.original_tokens,
            "compacted_tokens": result.compacted_tokens,
            "tokens_saved": max(0, result.original_tokens - result.compacted_tokens),
        },
        metadata={
            "compacted": True,
            "method": result.method,
            "preserved_user_turns": sum(1 for i in result.preserved_user_items if is_user_item(i)),
        },
    )

    return {
        "id": checkpoint.id,
        "object": "response.compaction",
        "created_at": checkpoint.created_at,
        "previous_response_id": req.previous_response_id,
        "output": result.output_items,
        "compaction_item": result.compaction_item,
        "method": result.method,
        "original_tokens": result.original_tokens,
        "compacted_tokens": result.compacted_tokens,
        "tokens_saved": max(0, result.original_tokens - result.compacted_tokens),
        "dropped_items": result.dropped_items,
        "preserved_user_turns": len(result.preserved_user_items),
    }


@app.get("/v1/responses/{response_id}")
async def get_response_by_id(response_id: str) -> dict[str, Any]:
    await state_store.init()
    record = await state_store.get_response(response_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Response `{response_id}` not found")
    chain = await state_store.get_chain(response_id)
    data = record.to_dict()
    data["chain_length"] = len(chain)
    data["chain_ids"] = [r.id for r in chain]
    return data


@app.delete("/v1/responses/{response_id}")
async def delete_response_by_id(response_id: str) -> dict[str, Any]:
    await state_store.init()
    deleted = await state_store.delete_response(response_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Response `{response_id}` not found")
    return {"id": response_id, "deleted": True}


@app.get("/metrics")
async def metrics() -> dict[str, Any]:
    docker_ok, _ = is_docker_available()
    return {
        "requests": {
            "total": trace_hub.total_requests,
            "ptc": trace_hub.ptc_requests,
            "standard": trace_hub.standard_requests,
            "fallback": trace_hub.fallback_requests,
        },
        "prefix_stability": {
            "checks": prefix_tracker.checks,
            "stable_hits": prefix_tracker.stable_hits,
            "rate": prefix_tracker.stability_rate,
            "backend": prefix_tracker.backend,
        },
        "tool_cache": {
            "hits": tool_cache.hits,
            "misses": tool_cache.misses,
            "hit_rate": tool_cache.hit_rate,
            "backend": tool_cache.backend,
        },
        "backends": state_store.backend_info,
        "sandbox_available": docker_ok,
        "tools_registered": len(MOCK_TOOL_SCHEMAS),
        "latest_benchmark": trace_hub.latest_benchmark,
        "recent_traces": trace_hub.recent(20),
    }


@app.get("/traces")
async def list_traces(limit: int = 30) -> dict[str, Any]:
    return {"traces": trace_hub.recent(limit)}


@app.post("/api/benchmark/run")
async def trigger_benchmark(req: BenchmarkRunRequest) -> dict[str, Any]:
    """Run the side-by-side benchmark and broadcast real-time progress events over WebSocket."""
    import uuid
    from pathlib import Path

    from tests.benchmark import run_benchmark

    run_id = f"run_{uuid.uuid4().hex[:8]}"
    # Inside Docker, ensure localhost Ollama routes via host.docker.internal
    orig_base = settings.UPSTREAM_BASE_URL
    if (
        req.mode == "ollama"
        and Path("/.dockerenv").exists()
        and ("localhost:11434" in orig_base or "127.0.0.1:11434" in orig_base)
    ):
        settings.UPSTREAM_BASE_URL = "http://host.docker.internal:11434/v1"

    try:
        report = await run_benchmark(
            mode=req.mode,
            model=req.model or settings.DEFAULT_MODEL,
            scenario=req.scenario,
            num_ctx=req.num_ctx,
            trace_cb=trace_hub.emit,
            event_cb=trace_hub.emit,
            run_id=run_id,
        )
    except httpx.TimeoutException as exc:
        msg = f"Upstream LLM timed out ({settings.UPSTREAM_BASE_URL}): {exc}"
        await trace_hub.emit(
            {"event_type": "bench_error", "arm": "system", "run_id": run_id, "error": msg, "timestamp": time.time()}
        )
        raise HTTPException(status_code=504, detail=msg) from exc
    except httpx.HTTPError as exc:
        msg = f"Upstream LLM connection error ({settings.UPSTREAM_BASE_URL}): {exc}"
        await trace_hub.emit(
            {"event_type": "bench_error", "arm": "system", "run_id": run_id, "error": msg, "timestamp": time.time()}
        )
        raise HTTPException(status_code=502, detail=msg) from exc
    except Exception as exc:
        msg = str(exc)
        await trace_hub.emit(
            {"event_type": "bench_error", "arm": "system", "run_id": run_id, "error": msg, "timestamp": time.time()}
        )
        raise HTTPException(status_code=500, detail=msg) from exc
    finally:
        settings.UPSTREAM_BASE_URL = orig_base

    trace_hub.latest_benchmark = report
    await trace_hub.emit(
        {"event_type": "bench_complete", "arm": "system", "run_id": run_id, "timestamp": time.time(), **report}
    )
    return report


@app.websocket("/ws/traces")
async def websocket_traces(ws: WebSocket) -> None:
    await trace_hub.connect(ws)
    try:
        # Send recent history snapshot on connect
        await ws.send_text(
            json.dumps(
                {
                    "event_type": "snapshot",
                    "traces": trace_hub.recent(25),
                    "latest_benchmark": trace_hub.latest_benchmark,
                },
                ensure_ascii=False,
            )
        )
        while True:
            try:
                await asyncio.wait_for(ws.receive_text(), timeout=25.0)
            except asyncio.TimeoutError:
                await ws.send_text(json.dumps({"event_type": "ping", "timestamp": time.time()}))
    except WebSocketDisconnect:
        pass
    finally:
        trace_hub.disconnect(ws)
