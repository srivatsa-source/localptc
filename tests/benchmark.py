"""Benchmark comparing Standard Sequential Tool Loop vs. LocalPTC on noisy-JSON tasks.

Usage:
    python tests/benchmark.py                                      # Auto: live upstream if reachable, else mock
    python tests/benchmark.py --mode mock --scenario parallel    # 5-tool parallel incident briefing
    python tests/benchmark.py --mode mock --scenario chained     # list_repos -> filter -> per-repo issue+metrics
    python tests/benchmark.py --mode ollama --model qwen2.5:3b --scenario chained --num-ctx 8192
    python tests/benchmark.py --mode openai --model llama-3.3-70b-versatile --scenario chained
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.canonicalizer import PrefixStabilityTracker, ToolResultCache  # noqa: E402
from api.compactor import count_tokens_items, count_tokens_text  # noqa: E402
from api.config import settings  # noqa: E402
from api.demo.mock_tools import MOCK_TOOL_SCHEMAS, call_mock_tool  # noqa: E402
from api.ptc.orchestrator import (  # noqa: E402
    default_upstream_chat,
    run_ptc_request,
    run_standard_loop,
)
from api.ptc.sandbox_runner import (  # noqa: E402
    is_docker_available,
    is_sandbox_image_present,
    warm_sandbox_pool,
)

BENCHMARK_SYSTEM = (
    "You are an SRE engineering assistant. Use the registered tools to gather facts "
    "and answer concisely with exact verbatim values.\n"
    "Current time: 2026-12-24T17:39:06+05:30\n"
    "Request ID: bench-run-0001"
)

SCENARIOS: dict[str, dict[str, Any]] = {
    "parallel": {
        "user_prompt": (
            "Produce a brief incident briefing for org 'acme' repo 'acme/localptc' issue #42 "
            "service 'localptc-api' metric 'latency_p99' window '24h' and pricing for 'gpu-inference' "
            "in 'us-east-1'. Include: (1) top doc id matching 'kv-cache', (2) issue severity, "
            "(3) estimated monthly USD cost, (4) p99 latency ms, and (5) active repo count."
        ),
        "sequential_calls": [
            ("search_docs", {"query": "kv-cache", "limit": 3}),
            ("fetch_issue", {"repo": "acme/localptc", "issue_id": 42}),
            ("get_pricing", {"service": "gpu-inference", "region": "us-east-1"}),
            ("query_metrics", {"service": "localptc-api", "metric": "latency_p99", "window": "24h"}),
            ("list_repos", {"org": "acme", "include_archived": False}),
        ],
        "ptc_script": """```python
docs = search_docs(query="kv-cache", limit=3)
issue = fetch_issue(repo="acme/localptc", issue_id=42)
pricing = get_pricing(service="gpu-inference", region="us-east-1")
metrics = query_metrics(service="localptc-api", metric="latency_p99", window="24h")
repos = list_repos(org="acme", include_archived=False)
print(f"top_doc={docs['results'][0]['id']}")
print(f"issue_severity={issue['severity']}")
print(f"monthly_usd={pricing['estimated_monthly_usd']}")
print(f"p99_ms={metrics['summary']['p99']}")
print(f"active_repos={repos['total_repos']}")
```""",
        "mock_final_text": (
            "Incident briefing for acme/localptc#42:\n"
            "- Top doc: doc-kv-01\n"
            "- Severity: P1\n"
            "- GPU inference monthly cost (us-east-1): $1058.50\n"
            "- localptc-api p99 latency (24h): 486.75 ms\n"
            "- Active repos: 3"
        ),
        "ground_truth": [
            ("doc-kv-01", r"doc-kv-01"),
            ("P1", r"\bP1\b"),
            ("1058.5", r"1,?058\.50?"),
            ("486.75", r"486\.75"),
            ("3", r"(?i)(?:active[\s_-]*repos?[^\d]{0,12}\b3\b|\b3\b\s+active\s+repos?|\(5\)[^\d]{0,12}\b3\b)"),
        ],
    },
    "chained": {
        "user_prompt": (
            "First call list_repos for org 'acme' (include_archived=False). "
            "Then for EACH active repository returned, fetch issue #42 (fetch_issue) and "
            "query its 24h 'latency_p99' metrics (query_metrics, using the repo short name after '/'). "
            "Report: (1) each active repo name, (2) total open issues summed across active repos, "
            "(3) issue severity, and (4) p99 latency ms."
        ),
        "sequential_calls": [
            ("list_repos", {"org": "acme", "include_archived": False}),
            ("fetch_issue", {"repo": "acme/localptc-core", "issue_id": 42}),
            ("query_metrics", {"service": "localptc-core", "metric": "latency_p99", "window": "24h"}),
            ("fetch_issue", {"repo": "acme/sandbox-runner", "issue_id": 42}),
            ("query_metrics", {"service": "sandbox-runner", "metric": "latency_p99", "window": "24h"}),
            ("fetch_issue", {"repo": "acme/localptc-ui", "issue_id": 42}),
            ("query_metrics", {"service": "localptc-ui", "metric": "latency_p99", "window": "24h"}),
        ],
        "ptc_script": """```python
repos_resp = list_repos(org="acme", include_archived=False)
active = [r for r in repos_resp["repositories"] if not r["archived"]]
total_open = sum(r["open_issues"] for r in active)
print(f"active_count={len(active)}")
print(f"total_open_issues={total_open}")
for r in active:
    iss = fetch_issue(repo=r["name"], issue_id=42)
    met = query_metrics(service=r["name"].split("/")[1], metric="latency_p99", window="24h")
    print(f"{r['name']}: open={r['open_issues']} severity={iss['severity']} p99_ms={met['summary']['p99']}")
```""",
        "mock_final_text": (
            "Chained audit for active repos in org 'acme' (3 active):\n"
            "- acme/localptc-core: severity P1, p99 latency 486.75 ms\n"
            "- acme/sandbox-runner: severity P1, p99 latency 486.75 ms\n"
            "- acme/localptc-ui: severity P1, p99 latency 486.75 ms\n"
            "- Total open issues across active repos: 25"
        ),
        "ground_truth": [
            ("localptc-core", r"localptc-core"),
            ("sandbox-runner", r"sandbox-runner"),
            ("localptc-ui", r"localptc-ui"),
            ("25", r"\b25\b"),
            ("486.75", r"486\.75"),
        ],
    },
}


def evaluate_accuracy(response_text: str, scenario: str) -> dict[str, Any]:
    """Verify ground-truth values appear verbatim and flag any N/A masking."""
    checks = SCENARIOS[scenario]["ground_truth"]
    matched: list[str] = []
    missing: list[str] = []
    for label, pattern in checks:
        if re.search(pattern, response_text):
            matched.append(label)
        else:
            missing.append(label)

    has_na = bool(re.search(r"\bN/A\b", response_text, re.IGNORECASE))
    score = len(matched)
    total = len(checks)
    return {
        "score": score,
        "total": total,
        "label": f"{score}/{total}" + (" (contains N/A)" if has_na else ""),
        "passed": score == total and not has_na,
        "matched": matched,
        "missing": missing,
        "has_na": has_na,
    }


def _extract_response_text(resp: dict[str, Any]) -> str:
    choices = resp.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "")


def _is_local_ollama_url(base_url: str) -> bool:
    """Return True when UPSTREAM_BASE_URL points to a local host (Ollama-style options.num_ctx)."""
    host = (urlparse(base_url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


async def probe_upstream(
    base_url: str,
    api_key: str | None = None,
) -> tuple[bool, list[str]]:
    """Probe any OpenAI-compatible server via GET {UPSTREAM_BASE_URL}/models."""
    models_url = base_url.rstrip("/") + "/models"
    key = settings.UPSTREAM_API_KEY if api_key is None else api_key
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    timeout_sec = 2.0 if _is_local_ollama_url(base_url) else 5.0
    try:
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            resp = await client.get(models_url, headers=headers)
            if resp.status_code != 200:
                return False, []
            data = resp.json()
            if isinstance(data.get("data"), list):
                models = [str(m["id"]) for m in data["data"] if isinstance(m, dict) and m.get("id")]
            elif isinstance(data.get("models"), list):
                models = [str(m["name"]) for m in data["models"] if isinstance(m, dict) and m.get("name")]
            else:
                models = []
            return True, models
    except Exception:
        return False, []


async def probe_ollama(base_url: str) -> tuple[bool, list[str]]:
    """Backwards-compatible alias for probe_upstream."""
    return await probe_upstream(base_url, settings.UPSTREAM_API_KEY)


async def warmup_upstream(
    model: str,
    *,
    base_url: str,
    api_key: str | None = None,
    timeout_sec: float = 30.0,
) -> bool:
    """Best-effort standard OpenAI 1-token chat/completions warmup (never fails the run)."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "temperature": 0.0,
    }
    try:
        await default_upstream_chat(
            payload,
            base_url=base_url,
            api_key=api_key,
            timeout_sec=timeout_sec,
        )
        return True
    except Exception:
        return False


def _make_mock_llm_pair(scenario: str) -> tuple[
    Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
]:
    """Build realistic latency-simulated mock LLM handlers (prefill + decode scaling)."""
    cfg = SCENARIOS[scenario]
    seq_calls = cfg["sequential_calls"]
    ptc_script = cfg["ptc_script"]
    final_text = cfg["mock_final_text"]

    def _simulate_latency_sec(in_tokens: int, out_tokens: int) -> float:
        # ~180ms TTFT + 0.08ms/prompt_tok + 14ms/generated_tok
        return 0.18 + (in_tokens * 0.00008) + (out_tokens * 0.014)

    std_step = 0

    async def std_llm(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal std_step
        in_tokens = count_tokens_items(payload.get("messages", []))
        if payload.get("tools"):
            in_tokens += count_tokens_text(json.dumps(payload["tools"]))

        if std_step < len(seq_calls):
            t_name, t_args = seq_calls[std_step]
            std_step += 1
            call_obj = {
                "id": f"call_{std_step}",
                "type": "function",
                "function": {"name": t_name, "arguments": json.dumps(t_args)},
            }
            out_tokens = count_tokens_text(json.dumps(call_obj))
            await asyncio.sleep(_simulate_latency_sec(in_tokens, out_tokens))
            return {
                "id": f"chatcmpl-std-{std_step}",
                "object": "chat.completion",
                "model": "mock-simulated-7b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "", "tool_calls": [call_obj]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": in_tokens,
                    "completion_tokens": out_tokens,
                    "total_tokens": in_tokens + out_tokens,
                },
            }

        out_tokens = count_tokens_text(final_text)
        await asyncio.sleep(_simulate_latency_sec(in_tokens, out_tokens))
        return {
            "id": "chatcmpl-std-final",
            "object": "chat.completion",
            "model": "mock-simulated-7b",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": final_text}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": in_tokens,
                "completion_tokens": out_tokens,
                "total_tokens": in_tokens + out_tokens,
            },
        }

    ptc_step = 0

    async def ptc_llm(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal ptc_step
        ptc_step += 1
        in_tokens = count_tokens_items(payload.get("messages", []))
        content = ptc_script if ptc_step == 1 else final_text
        out_tokens = count_tokens_text(content)
        await asyncio.sleep(_simulate_latency_sec(in_tokens, out_tokens))
        return {
            "id": f"chatcmpl-ptc-{ptc_step}",
            "object": "chat.completion",
            "model": "mock-simulated-7b",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": in_tokens,
                "completion_tokens": out_tokens,
                "total_tokens": in_tokens + out_tokens,
            },
        }

    return std_llm, ptc_llm


async def run_benchmark(
    *,
    mode: str = "auto",
    model: str | None = None,
    scenario: str = "parallel",
    num_ctx: int = 8192,
    trace_cb: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    event_cb: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run identical task via Standard Sequential Loop vs. LocalPTC."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario `{scenario}`. Expected one of: {sorted(SCENARIOS)}")

    import uuid as _uuid

    active_run_id = run_id or f"run_{_uuid.uuid4().hex[:8]}"

    async def _emit(evt: dict[str, Any]) -> None:
        if event_cb is not None:
            await event_cb({"run_id": active_run_id, "timestamp": time.time(), **evt})

    base_url = settings.UPSTREAM_BASE_URL
    api_key = settings.UPSTREAM_API_KEY
    is_local = _is_local_ollama_url(base_url)

    if mode == "mock":
        upstream_ok, available_models = False, []
        use_live_upstream = False
    else:
        upstream_ok, available_models = await probe_upstream(base_url, api_key)
        if mode in {"ollama", "openai"}:
            if not upstream_ok:
                raise RuntimeError(f"Upstream not reachable at {base_url.rstrip('/')}/models")
            use_live_upstream = True
        else:
            use_live_upstream = upstream_ok

    target_model = model or settings.DEFAULT_MODEL
    if (
        use_live_upstream
        and model is None
        and available_models
        and target_model not in available_models
    ):
        target_model = available_models[0]

    docker_ok, docker_info = is_docker_available()
    image_ok = is_sandbox_image_present() if docker_ok else False

    warm_ready = False
    if docker_ok and image_ok:
        warm_sandbox_pool.reset_for_reuse()
        warm_ready = (await warm_sandbox_pool.warm()) is not None

    std_retry_stats: dict[str, float] = {"retries": 0.0, "sleep_sec": 0.0}
    ptc_retry_stats: dict[str, float] = {"retries": 0.0, "sleep_sec": 0.0}

    if use_live_upstream:
        host = urlparse(base_url).hostname or base_url
        if is_local:
            upstream_source = f"LIVE_OLLAMA ({target_model}, num_ctx={num_ctx})"
        else:
            upstream_source = f"LIVE_OPENAI ({target_model} @ {host})"

        # Best-effort standard 1-token warmup (non-fatal on remote/non-Ollama endpoints)
        await warmup_upstream(target_model, base_url=base_url, api_key=api_key)

        def _build_live_payload(payload: dict[str, Any]) -> dict[str, Any]:
            req: dict[str, Any] = {**payload, "model": target_model, "temperature": 0.0}
            if is_local:
                req["options"] = {"num_ctx": num_ctx}
            return req

        async def std_llm(payload: dict[str, Any]) -> dict[str, Any]:
            return await default_upstream_chat(
                _build_live_payload(payload),
                base_url=base_url,
                api_key=api_key,
                retry_stats=std_retry_stats,
            )

        async def ptc_llm(payload: dict[str, Any]) -> dict[str, Any]:
            return await default_upstream_chat(
                _build_live_payload(payload),
                base_url=base_url,
                api_key=api_key,
                retry_stats=ptc_retry_stats,
            )
    else:
        upstream_source = "SIMULATED_MOCK_UPSTREAM (7B-class latency model)"
        std_llm, ptc_llm = _make_mock_llm_pair(scenario)
        target_model = "mock-simulated-7b"

    async def raw_exec(name: str, args: dict[str, Any]) -> Any:
        return await call_mock_tool(name, args, simulated_latency_ms=40.0)

    std_tracker = PrefixStabilityTracker(redis_url=None)
    std_cache = ToolResultCache(redis_url=None)
    ptc_tracker = PrefixStabilityTracker(redis_url=None)
    ptc_cache = ToolResultCache(redis_url=None)

    base_request = {
        "model": target_model,
        "messages": [
            {"role": "system", "content": BENCHMARK_SYSTEM},
            {"role": "user", "content": SCENARIOS[scenario]["user_prompt"]},
        ],
        "tools": MOCK_TOOL_SCHEMAS,
    }

    await _emit(
        {
            "event_type": "bench_start",
            "arm": "system",
            "mode": mode,
            "scenario": scenario,
            "model": target_model,
            "upstream_source": upstream_source,
            "expected_std_tools": len(SCENARIOS[scenario]["sequential_calls"]),
        }
    )

    std_res = None
    std_error: str | None = None
    std_error_status: int | None = None
    std_t0 = time.perf_counter()
    try:
        std_res = await run_standard_loop(
            base_request,
            llm_call=std_llm,
            raw_executor=raw_exec,
            tool_cache=std_cache,
            tracker=std_tracker,
            session_id=f"bench-{scenario}-std",
            trace_cb=trace_cb,
            event_cb=_emit if event_cb is not None else None,
        )
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        reason = (exc.response.reason_phrase or "").strip()
        std_error_status = code
        std_error = f"FAILED (HTTP {code} {reason})" if reason else f"FAILED (HTTP {code})"
        print(
            f"[Standard Loop {std_error}; continuing to LocalPTC...]",
            flush=True,
        )
    std_elapsed_ms = round((time.perf_counter() - std_t0) * 1000, 2)

    if std_res is not None:
        _std_text_tmp = _extract_response_text(std_res.response)
        await _emit(
            {
                "event_type": "arm_complete",
                "arm": "standard",
                "wall_clock_sec": round(std_res.duration_ms / 1000.0, 3),
                "llm_turns": std_res.llm_turns,
                "total_tokens": std_res.total_tokens,
                "tool_calls_count": std_res.tool_calls_count,
                "raw_tool_bytes": std_res.raw_tool_bytes,
                "accuracy": evaluate_accuracy(_std_text_tmp, scenario),
            }
        )
    else:
        await _emit(
            {
                "event_type": "arm_complete",
                "arm": "standard",
                "error": std_error,
                "wall_clock_sec": round(std_elapsed_ms / 1000.0, 3),
                "llm_turns": 0,
                "total_tokens": 0,
                "tool_calls_count": 0,
                "accuracy": {
                    "score": 0,
                    "total": len(SCENARIOS[scenario]["ground_truth"]),
                    "label": f"0/{len(SCENARIOS[scenario]['ground_truth'])} (HTTP {std_error_status})",
                    "passed": False,
                },
            }
        )

    try:
        ptc_res = await run_ptc_request(
            base_request,
            llm_call=ptc_llm,
            raw_executor=raw_exec,
            tool_cache=ptc_cache,
            tracker=ptc_tracker,
            session_id=f"bench-{scenario}-ptc",
            mode="ptc",
            trace_cb=trace_cb,
            event_cb=_emit if event_cb is not None else None,
        )
    finally:
        if warm_ready:
            await warm_sandbox_pool.shutdown()

    ptc_text = _extract_response_text(ptc_res.response)
    ptc_acc = evaluate_accuracy(ptc_text, scenario)
    ptc_sec = max(ptc_res.duration_ms / 1000.0, 0.001)
    await _emit(
        {
            "event_type": "arm_complete",
            "arm": "ptc",
            "mode_used": ptc_res.mode_used,
            "wall_clock_sec": round(ptc_sec, 3),
            "llm_turns": ptc_res.llm_turns,
            "total_tokens": ptc_res.total_tokens,
            "tool_calls_count": ptc_res.tool_calls_count,
            "sandbox_duration_ms": ptc_res.sandbox_duration_ms,
            "sandbox_stdout": ptc_res.sandbox_stdout,
            "generated_code": ptc_res.generated_code,
            "accuracy": ptc_acc,
        }
    )

    if std_res is not None:
        std_text = _extract_response_text(std_res.response)
        std_acc = evaluate_accuracy(std_text, scenario)
        std_sec = std_res.duration_ms / 1000.0
        speedup: float | None = round(std_sec / ptc_sec, 2)
        token_reduction_pct: float | None = (
            round(((std_res.total_tokens - ptc_res.total_tokens) / std_res.total_tokens) * 100.0, 1)
            if std_res.total_tokens > 0
            else 0.0
        )
        turns_saved: int | None = std_res.llm_turns - ptc_res.llm_turns
        kill_gate_passed = (
            ptc_res.mode_used == "ptc"
            and ptc_acc["passed"]
            and speedup >= 2.0
            and token_reduction_pct > 50.0
        )
        standard_block: dict[str, Any] = {
            "mode_used": std_res.mode_used,
            "error": None,
            "error_status": None,
            "wall_clock_sec": round(std_sec, 3),
            "duration_ms": std_res.duration_ms,
            "llm_turns": std_res.llm_turns,
            "input_tokens": std_res.input_tokens,
            "output_tokens": std_res.output_tokens,
            "total_tokens": std_res.total_tokens,
            "tool_calls_count": std_res.tool_calls_count,
            "raw_tool_bytes": std_res.raw_tool_bytes,
            "rate_limit_retries": std_res.rate_limit_retries,
            "rate_limit_sleep_sec": std_res.rate_limit_sleep_sec,
            "prefix_hash": std_res.prefix_hash,
            "prefix_stable": std_res.prefix_stable,
            "turn_timeline": std_res.turn_timeline,
            "final_text": std_text,
            "accuracy": std_acc,
        }
    else:
        assert std_error is not None
        total_checks = len(SCENARIOS[scenario]["ground_truth"])
        std_acc = {
            "score": 0,
            "total": total_checks,
            "label": f"0/{total_checks} (HTTP {std_error_status})",
            "passed": False,
            "matched": [],
            "missing": [label for label, _ in SCENARIOS[scenario]["ground_truth"]],
            "has_na": False,
        }
        speedup = None
        token_reduction_pct = None
        turns_saved = None
        kill_gate_passed = False
        standard_block = {
            "mode_used": f"FAILED (HTTP {std_error_status})",
            "error": std_error,
            "error_status": std_error_status,
            "wall_clock_sec": round(std_elapsed_ms / 1000.0, 3),
            "duration_ms": std_elapsed_ms,
            "llm_turns": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "tool_calls_count": 0,
            "raw_tool_bytes": 0,
            "rate_limit_retries": int(std_retry_stats["retries"]),
            "rate_limit_sleep_sec": round(std_retry_stats["sleep_sec"], 2),
            "prefix_hash": "",
            "prefix_stable": False,
            "turn_timeline": [],
            "final_text": "",
            "accuracy": std_acc,
        }

    return {
        "timestamp": time.time(),
        "scenario": scenario,
        "num_ctx": num_ctx,
        "upstream_source": upstream_source,
        "is_live_ollama": use_live_upstream and is_local,
        "is_live_upstream": use_live_upstream,
        "model": target_model,
        "sandbox_docker_available": docker_ok,
        "sandbox_image_present": image_ok,
        "sandbox_warm_pool_ready": warm_ready,
        "sandbox_info": docker_info,
        "standard": standard_block,
        "ptc": {
            "mode_used": ptc_res.mode_used,
            "wall_clock_sec": round(ptc_sec, 3),
            "duration_ms": ptc_res.duration_ms,
            "llm_turns": ptc_res.llm_turns,
            "input_tokens": ptc_res.input_tokens,
            "output_tokens": ptc_res.output_tokens,
            "total_tokens": ptc_res.total_tokens,
            "tool_calls_count": ptc_res.tool_calls_count,
            "raw_tool_bytes": ptc_res.raw_tool_bytes,
            "rate_limit_retries": ptc_res.rate_limit_retries,
            "rate_limit_sleep_sec": ptc_res.rate_limit_sleep_sec,
            "sandbox_duration_ms": ptc_res.sandbox_duration_ms,
            "sandbox_stdout": ptc_res.sandbox_stdout,
            "sandbox_stderr": ptc_res.sandbox_stderr,
            "generated_code": ptc_res.generated_code,
            "turn1_raw_output": ptc_res.turn1_raw_output,
            "self_healed": ptc_res.self_healed,
            "fallback_reason": ptc_res.fallback_reason,
            "prefix_hash": ptc_res.prefix_hash,
            "prefix_stable": ptc_res.prefix_stable,
            "relocated_items": ptc_res.relocated_items,
            "turn_timeline": ptc_res.turn_timeline,
            "final_text": ptc_text,
            "accuracy": ptc_acc,
        },
        "comparison": {
            "speedup_x": speedup,
            "token_reduction_pct": token_reduction_pct,
            "turns_saved": turns_saved,
            "kill_gate_passed": kill_gate_passed,
            "kill_gate_criteria": ">=2.0x speedup AND >50% token reduction AND 100% PTC accuracy (no N/A)",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Standard Loop vs. LocalPTC")
    parser.add_argument("--mode", choices=["auto", "mock", "ollama", "openai"], default="auto")
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="parallel")
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=8192,
        help="Ollama context window (options.num_ctx; sent only for localhost endpoints)",
    )
    parser.add_argument("--json", action="store_true", help="Output raw JSON report")
    args = parser.parse_args()

    report = asyncio.run(
        run_benchmark(
            mode=args.mode,
            model=args.model,
            scenario=args.scenario,
            num_ctx=args.num_ctx,
        )
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    std = report["standard"]
    ptc = report["ptc"]
    cmp_ = report["comparison"]

    print("=" * 76)
    print(f"LocalPTC Benchmark [{report['scenario']}] — {report['upstream_source']}")
    print(
        f"Sandbox Docker available: {report['sandbox_docker_available']} "
        f"(image present: {report['sandbox_image_present']}, warm pool: {report['sandbox_warm_pool_ready']})"
    )
    print("=" * 76)
    print(f"{'Metric':<28} {'Standard Loop':>20} {'LocalPTC':>20}")
    print("-" * 76)
    print(f"{'Mode Used':<28} {std['mode_used']:>20} {ptc['mode_used']:>20}")
    print(f"{'Wall-clock (s)':<28} {std['wall_clock_sec']:>20.3f} {ptc['wall_clock_sec']:>20.3f}")
    print(f"{'LLM Turns':<28} {std['llm_turns']:>20} {ptc['llm_turns']:>20}")
    print(f"{'Input Tokens':<28} {std['input_tokens']:>20} {ptc['input_tokens']:>20}")
    print(f"{'Output Tokens':<28} {std['output_tokens']:>20} {ptc['output_tokens']:>20}")
    print(f"{'Total Tokens':<28} {std['total_tokens']:>20} {ptc['total_tokens']:>20}")
    print(f"{'Tool Calls Executed':<28} {std['tool_calls_count']:>20} {ptc['tool_calls_count']:>20}")
    print(f"{'Sandbox Duration (ms)':<28} {'—':>20} {ptc['sandbox_duration_ms']:>20.1f}")
    print(f"{'Accuracy':<28} {std['accuracy']['label']:>20} {ptc['accuracy']['label']:>20}")
    std_429 = f"{std['rate_limit_retries']} ({std['rate_limit_sleep_sec']:.1f}s)"
    ptc_429 = f"{ptc['rate_limit_retries']} ({ptc['rate_limit_sleep_sec']:.1f}s)"
    print(f"{'429 Retries (sleep)':<28} {std_429:>20} {ptc_429:>20}")
    print(f"{'Prefix Cache Stable':<28} {str(std['prefix_stable']):>20} {str(ptc['prefix_stable']):>20}")
    print("-" * 76)
    if std.get("error"):
        print(f"STD status:       {std['error']}")
        print("Speedup:          N/A (Standard Loop failed)")
        print("Token reduction:  N/A (Standard Loop failed)")
        print("LLM turns saved:  N/A (Standard Loop failed)")
    else:
        print(f"Speedup:          {cmp_['speedup_x']}x")
        print(f"Token reduction:  {cmp_['token_reduction_pct']}%")
        print(f"LLM turns saved:  {cmp_['turns_saved']}")
    print(
        f"Accuracy gate:    STD={'PASS' if std['accuracy']['passed'] else 'FAIL'} "
        f"({std['accuracy']['label']}) | PTC={'PASS' if ptc['accuracy']['passed'] else 'FAIL'} "
        f"({ptc['accuracy']['label']})"
    )
    if std["accuracy"]["missing"] and not std.get("error"):
        print(f"  STD missing:    {', '.join(std['accuracy']['missing'])}")
    if ptc["accuracy"]["missing"]:
        print(f"  PTC missing:    {', '.join(ptc['accuracy']['missing'])}")
    if std.get("error"):
        print(
            f"Kill gate:        N/A (Standard Loop {std['error']}; "
            f"PTC {'PASS' if ptc['accuracy']['passed'] else 'FAIL'} on accuracy)"
        )
    else:
        print(f"Kill gate (>=2x, >50% tok, 100% acc): {'PASS' if cmp_['kill_gate_passed'] else 'FAIL'}")
    if ptc.get("fallback_reason"):
        print(f"Fallback reason:  {ptc['fallback_reason']}")
    if ptc["tool_calls_count"] == 0:
        raw_t1 = (ptc.get("turn1_raw_output") or ptc.get("final_text") or "").strip()
        print("\nTurn 1 raw output (first 400 chars — 0 tool calls executed):")
        print(raw_t1[:400])
    if ptc["accuracy"]["score"] < ptc["accuracy"]["total"]:
        print("\nExecuted Python script (ptc_script — accuracy below 100%):")
        print(ptc.get("generated_code") or "(none)")
        print("\nSandbox distilled stdout:")
        print(ptc.get("sandbox_stdout") or "(empty)")
    elif ptc.get("sandbox_stdout"):
        print("\nSandbox distilled stdout:")
        print(ptc["sandbox_stdout"])
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
