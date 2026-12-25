"""PTC Orchestrator: intercepts tool-heavy turns, runs sandboxed Python, returns distilled stdout.

Supports:
- Automatic detection of tool-heavy turns (>= PTC_MIN_TOOLS).
- Injecting canonicalized typed async Python stubs.
- Extracting Python orchestration code from LLM output.
- Executing in Docker sandbox with Redis-backed tool result caching.
- 1-retry syntax/runtime self-heal by feeding traceback back to the model.
- Clean fallback to standard sequential tool-call loop if sandbox is unavailable or retries fail.
- Live TraceEvent emission for /ws/traces and /metrics.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import json
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from api.canonicalizer import PrefixStabilityTracker, ToolResultCache, canonicalize_request
from api.compactor import count_tokens_items, count_tokens_text
from api.config import settings
from api.ptc.sandbox_runner import (
    SandboxUnavailableError,
    execute_with_retry,
)
from api.ptc.stub_generator import build_ptc_system_prompt

_PY_BLOCK_RE = re.compile(
    r"```(?:python3?|py)?[ \t]*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_PY_UNCLOSED_BLOCK_RE = re.compile(
    r"```(?:python3?|py)?[ \t]*\r?\n(.+)\Z",
    re.DOTALL | re.IGNORECASE,
)
_PY_STMT_START_RE = re.compile(
    r"^(?:import\b|from\b|async\s+def\b|def\b|for\b|while\b|if\b|elif\b|else:|"
    r"try:|except\b|finally:|with\b|return\b|print\s*\(|await\b|asyncio\.|"
    r"[A-Za-z_][A-Za-z0-9_,\s\(\)\[\]]*\s*=|[)\]}]|#)"
)

LLMChatCallable = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
RawToolExecutor = Callable[[str, dict[str, Any]], Awaitable[Any]]
TraceCallback = Callable[[dict[str, Any]], Awaitable[None]]


def _looks_like_prose(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if line.startswith((" ", "\t")):
        return False
    if _PY_STMT_START_RE.match(stripped):
        return False
    # Reject obvious English sentences ending in period or colon-free prose
    if re.search(r"[a-z]{3,}\s+[a-z]{3,}", stripped) and "=" not in stripped and "(" not in stripped:
        return True
    return False


def _extract_unfenced_tool_lines(text: str, allowed_tools: list[str] | None) -> str | None:
    names = [n for n in (allowed_tools or []) if n]
    if names:
        escaped = "|".join(re.escape(n) for n in sorted(set(names), key=len, reverse=True))
        call_re = re.compile(rf"\b(?:{escaped})\s*\(")
    else:
        call_re = re.compile(r"\b(?:await\s+[A-Za-z_][A-Za-z0-9_]*|asyncio\.gather)\s*\(")

    if not call_re.search(text):
        return None

    lines = text.splitlines()
    code_indices = [
        idx
        for idx, line in enumerate(lines)
        if line.strip() and not _looks_like_prose(line)
    ]
    if not code_indices:
        return None
    start = code_indices[0]
    end = code_indices[-1] + 1
    candidate = "\n".join(lines[start:end]).strip()
    if call_re.search(candidate):
        return candidate
    return None


def extract_python_code(text: str, allowed_tools: list[str] | None = None) -> str | None:
    """Extract a Python script from markdown fences (python/python3/py/bare) or unfenced tool calls."""
    if not text:
        return None

    names = [n for n in (allowed_tools or []) if n]
    tool_call_re = (
        re.compile(
            r"\b(?:" + "|".join(re.escape(n) for n in sorted(set(names), key=len, reverse=True)) + r")\s*\("
        )
        if names
        else None
    )

    matches = [m.strip() for m in _PY_BLOCK_RE.findall(text) if m.strip()]
    if matches:
        # Prefer blocks that actually call a registered tool (or print); break ties by length
        def _score(blk: str) -> tuple[int, int]:
            has_tool = 1 if (
                (tool_call_re is not None and tool_call_re.search(blk))
                or "print(" in blk
                or "await " in blk
            ) else 0
            return (has_tool, len(blk))

        return max(matches, key=_score)

    # Handle truncated/unclosed trailing fence when it contains runnable Python
    unclosed = _PY_UNCLOSED_BLOCK_RE.search(text)
    if unclosed:
        candidate = unclosed.group(1).strip()
        if candidate and (
            (tool_call_re is not None and tool_call_re.search(candidate))
            or "print(" in candidate
            or "await " in candidate
        ):
            return candidate

    # Fallback: unfenced response calling a registered tool function directly
    unfenced = _extract_unfenced_tool_lines(text, allowed_tools)
    if unfenced:
        return unfenced

    stripped = text.strip()
    if stripped.startswith(("import ", "from ", "def ", "async def ", "res = ", "results = ")):
        return stripped
    return None


@dataclass
class OrchestratorResult:
    """Final result + rich telemetry produced by a single orchestrated request."""

    response: dict[str, Any]
    mode_used: str  # "ptc" | "standard" | "ptc_fallback_standard"
    llm_turns: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    duration_ms: float
    prefix_hash: str
    prefix_stable: bool
    relocated_items: list[str] = field(default_factory=list)
    generated_code: str | None = None
    turn1_raw_output: str | None = None
    sandbox_stdout: str | None = None
    sandbox_stderr: str | None = None
    sandbox_duration_ms: float = 0.0
    sandbox_attempts: int = 0
    tool_calls_count: int = 0
    tool_cache_hits: int = 0
    raw_tool_bytes: int = 0
    rate_limit_retries: int = 0
    rate_limit_sleep_sec: float = 0.0
    fallback_reason: str | None = None
    self_healed: bool = False
    trace_id: str = field(default_factory=lambda: f"trc_{uuid.uuid4().hex[:12]}")
    turn_timeline: list[dict[str, Any]] = field(default_factory=list)

    def to_trace_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("response", None)
        data["timestamp"] = time.time()
        return data


def _build_cached_dispatcher(
    raw_executor: RawToolExecutor,
    tool_cache: ToolResultCache | None,
) -> Callable[[str, dict[str, Any]], Awaitable[tuple[Any, bool]]]:
    async def _dispatch(name: str, args: dict[str, Any]) -> tuple[Any, bool]:
        if tool_cache is not None:
            hit, cached = await tool_cache.get(name, args)
            if hit:
                return cached, True
        result = await raw_executor(name, args)
        if tool_cache is not None:
            await tool_cache.set(name, args, result)
        return result, False

    return _dispatch


_ACTIVE_RETRY_STATS: contextvars.ContextVar[dict[str, float] | None] = contextvars.ContextVar(
    "_localptc_retry_stats", default=None
)


def _parse_retry_after(header_value: str | None, attempt: int) -> float:
    """Parse numeric Retry-After seconds, else exponential backoff (5s, 10s, 20s)."""
    if header_value:
        try:
            parsed = float(header_value.strip())
            if parsed >= 0:
                return parsed
        except ValueError:
            pass
    return float(5 * (2 ** attempt))


async def default_upstream_chat(
    payload: dict[str, Any],
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_sec: float | None = None,
    max_429_retries: int = 3,
    retry_stats: dict[str, float] | None = None,
) -> dict[str, Any]:
    url = f"{(base_url or settings.UPSTREAM_BASE_URL).rstrip('/')}/chat/completions"
    key = settings.UPSTREAM_API_KEY if api_key is None else api_key
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with httpx.AsyncClient(timeout=timeout_sec or settings.UPSTREAM_TIMEOUT_SEC) as client:
        for attempt in range(max_429_retries + 1):
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code == 429 and attempt < max_429_retries:
                wait_sec = _parse_retry_after(resp.headers.get("Retry-After"), attempt)
                print(
                    f"[429 rate-limit, retrying in {wait_sec:g}s...]",
                    flush=True,
                )
                for bucket in (retry_stats, _ACTIVE_RETRY_STATS.get()):
                    if bucket is not None:
                        bucket["retries"] = bucket.get("retries", 0) + 1
                        bucket["sleep_sec"] = bucket.get("sleep_sec", 0.0) + wait_sec
                await asyncio.sleep(wait_sec)
                continue
            resp.raise_for_status()
            return resp.json()
    raise RuntimeError("Exceeded retry loop unexpectedly")


def _extract_usage(resp: dict[str, Any], req_messages: list[dict[str, Any]]) -> tuple[int, int]:
    usage = resp.get("usage")
    if isinstance(usage, dict) and (usage.get("prompt_tokens") or usage.get("completion_tokens")):
        return int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
    in_tok = count_tokens_items(req_messages)
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    out_tok = count_tokens_text(str(msg.get("content") or ""))
    if msg.get("tool_calls"):
        out_tok += count_tokens_text(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return in_tok, out_tok


def _get_message_content(resp: dict[str, Any]) -> str:
    choices = resp.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "")


def _get_tool_calls(resp: dict[str, Any]) -> list[dict[str, Any]]:
    choices = resp.get("choices") or []
    if not choices:
        return []
    msg = choices[0].get("message") or {}
    return list(msg.get("tool_calls") or [])


def _strip_tool_extensions(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove PTC-only schema extension fields (output_schema/returns) before upstream tool calls."""
    cleaned: list[dict[str, Any]] = []
    ext_keys = {"output_schema", "outputSchema", "returns"}
    for tool in tools:
        item = {k: v for k, v in tool.items() if k not in ext_keys}
        if isinstance(item.get("function"), dict):
            item["function"] = {k: v for k, v in item["function"].items() if k not in ext_keys}
        cleaned.append(item)
    return cleaned


async def _call_llm_tracked(
    llm_call: LLMChatCallable,
    payload: dict[str, Any],
    retry_stats: dict[str, float],
) -> dict[str, Any]:
    token = _ACTIVE_RETRY_STATS.set(retry_stats)
    try:
        return await llm_call(payload)
    finally:
        _ACTIVE_RETRY_STATS.reset(token)


async def run_standard_loop(
    request_body: dict[str, Any],
    *,
    llm_call: LLMChatCallable,
    raw_executor: RawToolExecutor,
    tool_cache: ToolResultCache | None = None,
    tracker: PrefixStabilityTracker | None = None,
    session_id: str = "default",
    max_turns: int = 12,
    trace_cb: TraceCallback | None = None,
    event_cb: TraceCallback | None = None,
    mode_label: str = "standard",
    fallback_reason: str | None = None,
) -> OrchestratorResult:
    """Execute the baseline Standard Sequential Tool-Call Loop."""
    t0 = time.perf_counter()
    trace_id = f"trc_{uuid.uuid4().hex[:12]}"
    canon = await canonicalize_request(
        messages=request_body.get("messages", []),
        tools=request_body.get("tools", []),
        session_id=session_id,
        tracker=tracker,
    )

    messages = copy.deepcopy(canon.messages)
    tools = _strip_tool_extensions(canon.tools)
    dispatcher = _build_cached_dispatcher(raw_executor, tool_cache)

    total_in = 0
    total_out = 0
    llm_turns = 0
    tool_calls_count = 0
    cache_hits = 0
    raw_tool_bytes = 0
    retry_stats: dict[str, float] = {"retries": 0.0, "sleep_sec": 0.0}
    timeline: list[dict[str, Any]] = []
    last_resp: dict[str, Any] = {}

    while llm_turns < max_turns:
        llm_turns += 1
        turn_start = time.perf_counter()
        payload = {
            **{k: v for k, v in request_body.items() if k not in {"messages", "tools"}},
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools

        resp = await _call_llm_tracked(llm_call, payload, retry_stats)
        last_resp = resp
        in_tok, out_tok = _extract_usage(resp, messages)
        total_in += in_tok
        total_out += out_tok

        calls = _get_tool_calls(resp)
        turn_ms = round((time.perf_counter() - turn_start) * 1000, 2)
        tool_names = [str((c.get("function") or {}).get("name", "")) for c in calls]
        timeline.append(
            {
                "turn": llm_turns,
                "kind": "tool_request" if calls else "final_answer",
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "duration_ms": turn_ms,
                "tools_called": tool_names,
            }
        )
        if event_cb is not None:
            await event_cb(
                {
                    "event_type": "turn_progress",
                    "arm": "standard",
                    "turn": llm_turns,
                    "kind": "tool_request" if calls else "final_answer",
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "running_tokens": total_in + total_out,
                    "duration_ms": turn_ms,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "tools_called": tool_names,
                }
            )

        if not calls:
            break

        assistant_msg = copy.deepcopy(resp["choices"][0]["message"])
        messages.append(assistant_msg)

        for call in calls:
            fn = call.get("function") or {}
            t_name = str(fn.get("name", ""))
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            except json.JSONDecodeError:
                args = {}

            tool_calls_count += 1
            hit = False
            call_bytes = 0
            try:
                result, hit = await dispatcher(t_name, args)
                if hit:
                    cache_hits += 1
                serialized = json.dumps(result, ensure_ascii=False)
                call_bytes = len(serialized.encode("utf-8"))
                raw_tool_bytes += call_bytes
            except Exception as exc:
                serialized = json.dumps({"error": str(exc)})
                call_bytes = len(serialized.encode("utf-8"))

            if event_cb is not None:
                await event_cb(
                    {
                        "event_type": "tool_call",
                        "arm": "standard",
                        "tool_name": t_name,
                        "raw_bytes": call_bytes,
                        "raw_kb": round(call_bytes / 1024, 1),
                        "call_index": tool_calls_count,
                        "cache_hit": hit,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
                    }
                )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", f"call_{tool_calls_count}"),
                    "name": t_name,
                    "content": serialized,
                }
            )

    res = OrchestratorResult(
        response=last_resp,
        mode_used=mode_label,
        llm_turns=llm_turns,
        input_tokens=total_in,
        output_tokens=total_out,
        total_tokens=total_in + total_out,
        duration_ms=round((time.perf_counter() - t0) * 1000, 2),
        prefix_hash=canon.prefix_hash,
        prefix_stable=canon.stable,
        relocated_items=canon.relocated_items,
        tool_calls_count=tool_calls_count,
        tool_cache_hits=cache_hits,
        raw_tool_bytes=raw_tool_bytes,
        rate_limit_retries=int(retry_stats["retries"]),
        rate_limit_sleep_sec=round(retry_stats["sleep_sec"], 2),
        fallback_reason=fallback_reason,
        trace_id=trace_id,
        turn_timeline=timeline,
    )
    if trace_cb is not None:
        await trace_cb(res.to_trace_dict())
    return res


async def run_ptc_request(
    request_body: dict[str, Any],
    *,
    llm_call: LLMChatCallable,
    raw_executor: RawToolExecutor,
    tool_cache: ToolResultCache | None = None,
    tracker: PrefixStabilityTracker | None = None,
    session_id: str = "default",
    mode: str = "auto",
    max_retries: int | None = None,
    sandbox_timeout_sec: float | None = None,
    trace_cb: TraceCallback | None = None,
    event_cb: TraceCallback | None = None,
) -> OrchestratorResult:
    """Orchestrate a request using Programmatic Tool Calling with 1-retry heal & fallback."""
    tools = request_body.get("tools") or []
    use_ptc = (mode == "ptc" and len(tools) >= 1) or (
        mode == "auto" and len(tools) >= settings.PTC_MIN_TOOLS
    )
    if not use_ptc:
        return await run_standard_loop(
            request_body,
            llm_call=llm_call,
            raw_executor=raw_executor,
            tool_cache=tool_cache,
            tracker=tracker,
            session_id=session_id,
            trace_cb=trace_cb,
            mode_label="standard",
        )

    t0 = time.perf_counter()
    trace_id = f"trc_{uuid.uuid4().hex[:12]}"
    eff_retries = settings.PTC_MAX_RETRIES if max_retries is None else max_retries

    canon = await canonicalize_request(
        messages=request_body.get("messages", []),
        tools=tools,
        session_id=session_id,
        tracker=tracker,
    )

    ptc_instructions, name_map = build_ptc_system_prompt(canon.tools)
    allowed_tools = sorted(set(name_map.values()))
    messages = copy.deepcopy(canon.messages)

    # Inject PTC instructions into system prefix (deterministically ordered)
    if messages and messages[0].get("role") == "system" and isinstance(messages[0].get("content"), str):
        messages[0]["content"] = messages[0]["content"].rstrip() + "\n\n" + ptc_instructions
    else:
        messages.insert(0, {"role": "system", "content": ptc_instructions})

    total_in = 0
    total_out = 0
    llm_turns = 0
    retry_stats: dict[str, float] = {"retries": 0.0, "sleep_sec": 0.0}
    timeline: list[dict[str, Any]] = []

    base_payload = {
        k: v for k, v in request_body.items() if k not in {"messages", "tools", "tool_choice"}
    }

    # Turn 1: ask model for a single Python orchestration script
    llm_turns += 1
    turn_start = time.perf_counter()
    first_payload = {**base_payload, "messages": messages}
    first_resp = await _call_llm_tracked(llm_call, first_payload, retry_stats)
    in_tok, out_tok = _extract_usage(first_resp, messages)
    total_in += in_tok
    total_out += out_tok
    timeline.append(
        {
            "turn": llm_turns,
            "kind": "ptc_script_gen",
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "duration_ms": round((time.perf_counter() - turn_start) * 1000, 2),
        }
    )

    first_text = _get_message_content(first_resp)
    extractor_tools = list(dict.fromkeys([*name_map.keys(), *allowed_tools]))
    code = extract_python_code(first_text, allowed_tools=extractor_tools)
    if event_cb is not None:
        await event_cb(
            {
                "event_type": "turn_progress",
                "arm": "ptc",
                "turn": llm_turns,
                "kind": "ptc_script_gen",
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "running_tokens": total_in + total_out,
                "duration_ms": timeline[-1]["duration_ms"],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
                "generated_code": code,
            }
        )

    # If the model ignored PTC (no script, no native tool calls), trigger 1 explicit nudge retry
    latest_resp = first_resp
    if not code and not _get_tool_calls(first_resp):
        nudge_messages = copy.deepcopy(messages)
        nudge_messages.append({"role": "assistant", "content": first_text})
        nudge_messages.append(
            {
                "role": "user",
                "content": (
                    "Output ONLY a ```python code block calling the stub functions directly "
                    "(plain synchronous Python, no async/await)."
                ),
            }
        )
        llm_turns += 1
        t_nudge = time.perf_counter()
        latest_resp = await _call_llm_tracked(
            llm_call, {**base_payload, "messages": nudge_messages}, retry_stats
        )
        n_in, n_out = _extract_usage(latest_resp, nudge_messages)
        total_in += n_in
        total_out += n_out
        timeline.append(
            {
                "turn": llm_turns,
                "kind": "ptc_nudge_retry",
                "input_tokens": n_in,
                "output_tokens": n_out,
                "duration_ms": round((time.perf_counter() - t_nudge) * 1000, 2),
            }
        )
        nudge_text = _get_message_content(latest_resp)
        code = extract_python_code(nudge_text, allowed_tools=extractor_tools)

    # If the model still answered directly (no script, no tool calls), return it directly
    if not code and not _get_tool_calls(latest_resp):
        res = OrchestratorResult(
            response=latest_resp,
            mode_used="ptc",
            llm_turns=llm_turns,
            input_tokens=total_in,
            output_tokens=total_out,
            total_tokens=total_in + total_out,
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            prefix_hash=canon.prefix_hash,
            prefix_stable=canon.stable,
            relocated_items=canon.relocated_items,
            turn1_raw_output=first_text,
            rate_limit_retries=int(retry_stats["retries"]),
            rate_limit_sleep_sec=round(retry_stats["sleep_sec"], 2),
            trace_id=trace_id,
            turn_timeline=timeline,
        )
        if trace_cb is not None:
            await trace_cb(res.to_trace_dict())
        return res

    # If model refused PTC and emitted native tool_calls, fall back cleanly
    if not code:
        return await run_standard_loop(
            request_body,
            llm_call=llm_call,
            raw_executor=raw_executor,
            tool_cache=tool_cache,
            tracker=tracker,
            session_id=session_id,
            trace_cb=trace_cb,
            mode_label="ptc_fallback_standard",
            fallback_reason="Model emitted native tool calls instead of Python script",
        )

    base_dispatcher = _build_cached_dispatcher(raw_executor, tool_cache)
    ptc_call_idx = 0

    async def dispatcher(name: str, args: dict[str, Any]) -> tuple[Any, bool]:
        nonlocal ptc_call_idx
        result, hit = await base_dispatcher(name, args)
        ptc_call_idx += 1
        if event_cb is not None:
            raw_bytes = len(json.dumps(result, ensure_ascii=False).encode("utf-8"))
            await event_cb(
                {
                    "event_type": "tool_call",
                    "arm": "ptc",
                    "tool_name": name,
                    "raw_bytes": raw_bytes,
                    "raw_kb": round(raw_bytes / 1024, 1),
                    "call_index": ptc_call_idx,
                    "cache_hit": hit,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
                }
            )
        return result, hit

    repair_messages = copy.deepcopy(messages)

    async def _repair_callback(bad_code: str, error_text: str) -> str | None:
        nonlocal llm_turns, total_in, total_out
        llm_turns += 1
        repair_messages.append({"role": "assistant", "content": f"```python\n{bad_code}\n```"})
        repair_messages.append(
            {
                "role": "user",
                "content": (
                    "The Python script failed inside the isolated sandbox with the error below. "
                    "Fix the script using the exact keys from each stub's `Returns:` hint (do NOT "
                    "mask missing keys with 'N/A' or `.get(..., 'N/A')`). Return ONLY a corrected "
                    "```python``` block.\n\n"
                    f"Error:\n{error_text[:1200]}"
                ),
            }
        )
        t_rep = time.perf_counter()
        rep_resp = await _call_llm_tracked(
            llm_call, {**base_payload, "messages": repair_messages}, retry_stats
        )
        r_in, r_out = _extract_usage(rep_resp, repair_messages)
        total_in += r_in
        total_out += r_out
        timeline.append(
            {
                "turn": llm_turns,
                "kind": "ptc_self_heal",
                "input_tokens": r_in,
                "output_tokens": r_out,
                "duration_ms": round((time.perf_counter() - t_rep) * 1000, 2),
            }
        )
        return extract_python_code(_get_message_content(rep_resp), allowed_tools=extractor_tools)

    if event_cb is not None:
        await event_cb(
            {
                "event_type": "sandbox_start",
                "arm": "ptc",
                "code": code,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        )
    try:
        sbx_result, final_code = await execute_with_retry(
            code,
            allowed_tools=allowed_tools,
            tool_map=name_map,
            tool_dispatcher=dispatcher,
            repair_callback=_repair_callback,
            max_retries=eff_retries,
            timeout_sec=sandbox_timeout_sec,
        )
    except SandboxUnavailableError as exc:
        return await run_standard_loop(
            request_body,
            llm_call=llm_call,
            raw_executor=raw_executor,
            tool_cache=tool_cache,
            tracker=tracker,
            session_id=session_id,
            trace_cb=trace_cb,
            mode_label="ptc_fallback_standard",
            fallback_reason=str(exc),
        )

    if event_cb is not None:
        await event_cb(
            {
                "event_type": "sandbox_done",
                "arm": "ptc",
                "ok": sbx_result.ok,
                "duration_ms": sbx_result.duration_ms,
                "tool_calls_count": len(sbx_result.tool_calls),
                "stdout": sbx_result.stdout,
                "stderr": sbx_result.stderr,
                "code": final_code,
                "self_healed": sbx_result.attempts > 1,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        )
    if not sbx_result.ok:
        # Exhausted retry budget -> clean fallback to standard loop
        fallback = await run_standard_loop(
            request_body,
            llm_call=llm_call,
            raw_executor=raw_executor,
            tool_cache=tool_cache,
            tracker=tracker,
            session_id=session_id,
            trace_cb=None,
            mode_label="ptc_fallback_standard",
            fallback_reason=(
                f"PTC sandbox failed ({sbx_result.error_type or 'error'}) after "
                f"{sbx_result.attempts} attempt(s): {sbx_result.stderr[:240]}"
            ),
        )
        # Preserve PTC telemetry in the fallback record so engineers see what happened
        fallback.llm_turns += llm_turns
        fallback.input_tokens += total_in
        fallback.output_tokens += total_out
        fallback.total_tokens = fallback.input_tokens + fallback.output_tokens
        fallback.generated_code = final_code
        fallback.sandbox_stderr = sbx_result.stderr
        fallback.sandbox_duration_ms = sbx_result.duration_ms
        fallback.sandbox_attempts = sbx_result.attempts
        fallback.rate_limit_retries += int(retry_stats["retries"])
        fallback.rate_limit_sleep_sec = round(
            fallback.rate_limit_sleep_sec + retry_stats["sleep_sec"], 2
        )
        fallback.turn_timeline = timeline + fallback.turn_timeline
        fallback.duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        if trace_cb is not None:
            await trace_cb(fallback.to_trace_dict())
        return fallback

    # Turn 2: feed ONLY concise distilled stdout back to the model for the final response
    final_messages = copy.deepcopy(canon.messages)
    final_messages.append(
        {
            "role": "assistant",
            "content": f"Executed programmatic tool script ({len(sbx_result.tool_calls)} tool calls).",
        }
    )
    final_messages.append(
        {
            "role": "user",
            "content": (
                "Here is the concise stdout returned by the sandboxed tool script:\n"
                f"```\n{sbx_result.stdout}\n```\n"
                "Using only these exact verified values, provide a concise final answer to the "
                "original request. Copy numbers and IDs verbatim; do NOT substitute 'N/A' or guess."
            ),
        }
    )

    llm_turns += 1
    t_fin = time.perf_counter()
    final_resp = await _call_llm_tracked(
        llm_call, {**base_payload, "messages": final_messages}, retry_stats
    )
    f_in, f_out = _extract_usage(final_resp, final_messages)
    total_in += f_in
    total_out += f_out
    timeline.append(
        {
            "turn": llm_turns,
            "kind": "ptc_final_answer",
            "input_tokens": f_in,
            "output_tokens": f_out,
            "duration_ms": round((time.perf_counter() - t_fin) * 1000, 2),
        }
    )
    if event_cb is not None:
        await event_cb(
            {
                "event_type": "turn_progress",
                "arm": "ptc",
                "turn": llm_turns,
                "kind": "ptc_final_answer",
                "input_tokens": f_in,
                "output_tokens": f_out,
                "running_tokens": total_in + total_out,
                "duration_ms": timeline[-1]["duration_ms"],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        )

    res = OrchestratorResult(
        response=final_resp,
        mode_used="ptc",
        llm_turns=llm_turns,
        input_tokens=total_in,
        output_tokens=total_out,
        total_tokens=total_in + total_out,
        duration_ms=round((time.perf_counter() - t0) * 1000, 2),
        prefix_hash=canon.prefix_hash,
        prefix_stable=canon.stable,
        relocated_items=canon.relocated_items,
        generated_code=final_code,
        turn1_raw_output=first_text,
        sandbox_stdout=sbx_result.stdout,
        sandbox_stderr=sbx_result.stderr,
        sandbox_duration_ms=sbx_result.duration_ms,
        sandbox_attempts=sbx_result.attempts,
        tool_calls_count=len(sbx_result.tool_calls),
        tool_cache_hits=sbx_result.tool_cache_hits,
        raw_tool_bytes=sbx_result.total_raw_tool_bytes,
        rate_limit_retries=int(retry_stats["retries"]),
        rate_limit_sleep_sec=round(retry_stats["sleep_sec"], 2),
        self_healed=(sbx_result.attempts > 1),
        trace_id=trace_id,
        turn_timeline=timeline,
    )
    if trace_cb is not None:
        await trace_cb(res.to_trace_dict())
    return res
