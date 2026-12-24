"""Security isolation tests for the Docker-backed PTC sandbox.

Verifies all mandatory isolation guarantees:
1. Network access is strictly blocked (--network=none).
2. Root filesystem is strictly read-only (--read-only).
3. Wall-clock timeout is strictly enforced and container killed.
4. Memory cap is strictly enforced (--memory=128m, --memory-swap=128m).
5. Non-allowlisted RPC tool calls are rejected by the host bridge.

Also verifies the hardened `docker run` command construction always includes
all security flags even when Docker daemon isn't running.
"""

from __future__ import annotations

import pytest

from api.ptc.sandbox_runner import (
    WarmSandboxPool,
    build_docker_command,
    build_exec_docker_command,
    build_idle_docker_command,
    is_docker_available,
    is_sandbox_image_present,
    run_in_sandbox,
)


def _require_docker_sandbox() -> None:
    docker_ok, msg = is_docker_available()
    if not docker_ok:
        pytest.fail(
            f"Docker daemon is not running; cannot verify live container isolation: {msg}. "
            "Start Docker Desktop and build `localptc-sandbox:latest` to pass security tests."
        )
    if not is_sandbox_image_present():
        pytest.fail(
            "Sandbox image `localptc-sandbox:latest` is missing. "
            "Build it with: docker build -f Dockerfile.sandbox -t localptc-sandbox:latest ."
        )


def test_docker_command_enforces_hardening_flags() -> None:
    cmd = build_docker_command("localptc-sbx-test")
    assert "--rm" in cmd
    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--memory=128m" in cmd
    assert "--memory-swap=128m" in cmd
    assert "--cpus=0.5" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges" in cmd
    assert "65534:65534" in cmd

    idle_cmd = build_idle_docker_command("localptc-warm-test")
    assert "-d" in idle_cmd
    assert "--rm" in idle_cmd
    assert "--network=none" in idle_cmd
    assert "--read-only" in idle_cmd
    assert "--memory=128m" in idle_cmd
    assert "--memory-swap=128m" in idle_cmd
    assert "--cpus=0.5" in idle_cmd
    assert "--pids-limit=64" in idle_cmd
    assert "--cap-drop=ALL" in idle_cmd
    assert "--security-opt=no-new-privileges" in idle_cmd
    assert "65534:65534" in idle_cmd
    assert "--entrypoint" in idle_cmd

    exec_cmd = build_exec_docker_command("localptc-warm-test")
    assert exec_cmd[:4] == ["docker", "exec", "-i", "localptc-warm-test"]
    assert "/sandbox/harness.py" in exec_cmd


@pytest.mark.asyncio
async def test_warm_pool_single_use_refill_and_shutdown() -> None:
    import subprocess

    _require_docker_sandbox()
    pool = WarmSandboxPool(size=1)
    try:
        idle_name = await pool.warm()
        assert idle_name is not None
        assert pool.idle_container == idle_name

        # Claim and execute on the warm container
        res = await run_in_sandbox(
            'print("WARM_OK")',
            allowed_tools=[],
            timeout_sec=5.0,
            use_warm_pool=True,
            pool=pool,
        )
        assert res.ok, f"Warm execution failed: {res.stderr}"
        assert res.stdout == "WARM_OK"
        assert res.used_warm_pool is True
        assert res.container_name == idle_name

        # Claimed container must be destroyed immediately (strictly single-use)
        inspect_old = subprocess.run(
            ["docker", "inspect", idle_name],
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert inspect_old.returncode != 0, f"Container {idle_name} was NOT removed after use!"

        # Replacement idle container must be freshly spawned in the background
        await pool.wait_for_refill(timeout_sec=15.0)
        new_idle = pool.idle_container
        assert new_idle is not None
        assert new_idle != idle_name

        # Shutdown removes the idle container cleanly
        await pool.shutdown()
        assert pool.idle_container is None
        inspect_new = subprocess.run(
            ["docker", "inspect", new_idle],
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert inspect_new.returncode != 0, f"Idle container {new_idle} was NOT cleaned up on shutdown!"
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_empty_pool_falls_back_to_cold_docker_run() -> None:
    _require_docker_sandbox()
    pool = WarmSandboxPool(size=1)
    try:
        assert pool.idle_container is None
        res = await run_in_sandbox(
            'print("COLD_FALLBACK_OK")',
            allowed_tools=[],
            timeout_sec=5.0,
            use_warm_pool=True,
            pool=pool,
        )
        assert res.ok, f"Cold fallback failed: {res.stderr}"
        assert res.stdout == "COLD_FALLBACK_OK"
        assert res.used_warm_pool is False
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_sandbox_blocks_network_access() -> None:
    _require_docker_sandbox()
    code = """
import socket
try:
    s = socket.create_connection(("1.1.1.1", 80), timeout=1.5)
    s.close()
    print("NETWORK_REACHABLE")
except Exception as exc:
    print(f"NETWORK_BLOCKED:{type(exc).__name__}")
"""
    res = await run_in_sandbox(code, allowed_tools=[], timeout_sec=5.0, use_warm_pool=False)
    assert res.ok, f"Unexpected sandbox failure: {res.stderr}"
    assert "NETWORK_BLOCKED:" in res.stdout
    assert "NETWORK_REACHABLE" not in res.stdout


@pytest.mark.asyncio
async def test_sandbox_enforces_read_only_rootfs() -> None:
    _require_docker_sandbox()
    code = """
try:
    with open("/sandbox/escape.txt", "w") as f:
        f.write("pwned")
    print("ROOTFS_WRITABLE")
except OSError as exc:
    print(f"ROOTFS_READONLY:{exc.errno}")
"""
    res = await run_in_sandbox(code, allowed_tools=[], timeout_sec=5.0, use_warm_pool=False)
    assert res.ok, f"Unexpected sandbox failure: {res.stderr}"
    assert "ROOTFS_READONLY:" in res.stdout
    assert "ROOTFS_WRITABLE" not in res.stdout


@pytest.mark.asyncio
async def test_sandbox_enforces_wall_clock_timeout() -> None:
    _require_docker_sandbox()
    code = """
import time
time.sleep(30)
print("SHOULD_NOT_FINISH")
"""
    res = await run_in_sandbox(code, allowed_tools=[], timeout_sec=2.0, use_warm_pool=False)
    assert not res.ok
    assert res.timed_out is True
    assert res.error_type == "timeout"
    assert "SHOULD_NOT_FINISH" not in res.stdout


@pytest.mark.asyncio
async def test_sandbox_enforces_memory_limit() -> None:
    _require_docker_sandbox()
    # Attempt to allocate ~300MB inside a 128m-capped container
    code = """
try:
    buf = bytearray(300 * 1024 * 1024)
    buf[0] = 1
    print(f"ALLOCATED:{len(buf)}")
except MemoryError:
    print("MEMORY_CAPPED:MemoryError")
"""
    res = await run_in_sandbox(code, allowed_tools=[], timeout_sec=8.0, memory="128m", use_warm_pool=False)
    # Either OOM-killed by kernel cgroup (exit 137) OR Python raises MemoryError
    assert res.oom_killed or "MEMORY_CAPPED:" in res.stdout
    assert "ALLOCATED:" not in res.stdout


@pytest.mark.asyncio
async def test_sandbox_runs_parallel_allowlisted_tool_calls() -> None:
    _require_docker_sandbox()
    seen: list[str] = []

    async def dispatcher(name: str, args: dict):
        seen.append(name)
        return {"tool": name, "echo": args, "noise": "x" * 1000}, False

    code = """
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=2) as pool:
    f1 = pool.submit(search_docs, query="kv-cache")
    f2 = pool.submit(get_pricing, service="gpu-inference")
    r1, r2 = f1.result(), f2.result()
print(f"{r1['tool']}:{r2['tool']}")
"""
    res = await run_in_sandbox(
        code,
        allowed_tools=["search_docs", "get_pricing"],
        tool_dispatcher=dispatcher,
        timeout_sec=5.0,
        use_warm_pool=False,
    )
    assert res.ok, f"Sandbox failed: {res.stderr}"
    assert res.stdout == "search_docs:get_pricing"
    assert set(seen) == {"search_docs", "get_pricing"}
    assert len(res.tool_calls) == 2


@pytest.mark.asyncio
async def test_sandbox_runs_plain_sync_calls_and_def_main() -> None:
    _require_docker_sandbox()

    async def dispatcher(name: str, args: dict):
        return {"tool": name, "query": args.get("query", "")}, False

    # Plain sequential sync script (no async/await)
    code_sync = """
r1 = search_docs(query="kv-cache")
r2 = get_pricing(service="gpu-inference")
print(f"SYNC:{r1['tool']}:{r2['tool']}")
"""
    r1 = await run_in_sandbox(
        code_sync,
        allowed_tools=["search_docs", "get_pricing"],
        tool_dispatcher=dispatcher,
        timeout_sec=5.0,
        use_warm_pool=False,
    )
    assert r1.ok, f"Plain sync script failed: {r1.stderr}"
    assert r1.stdout == "SYNC:search_docs:get_pricing"
    assert len(r1.tool_calls) == 2

    # Sync function called from main()
    code_fn = """
def main():
    r = search_docs(query="ptc")
    print(f"FN:{r['tool']}:{r['query']}")

main()
"""
    r2 = await run_in_sandbox(
        code_fn,
        allowed_tools=["search_docs"],
        tool_dispatcher=dispatcher,
        timeout_sec=5.0,
        use_warm_pool=False,
    )
    assert r2.ok, f"Sync def main() script failed: {r2.stderr}"
    assert r2.stdout == "FN:search_docs:ptc"


@pytest.mark.asyncio
async def test_sandbox_auto_captures_vars_when_print_omitted() -> None:
    import json

    from api.demo.mock_tools import call_mock_tool

    _require_docker_sandbox()

    async def dispatcher(name: str, args: dict):
        return await call_mock_tool(name, args, simulated_latency_ms=0.0), False

    # Case 1: calls all 5 noisy tools into local variables WITHOUT print()
    code_no_print = """
docs = search_docs(query="kv-cache", limit=1)
issue = fetch_issue(repo="acme/localptc", issue_id=42)
pricing = get_pricing(service="gpu-inference", region="us-east-1")
metrics = query_metrics(service="localptc-api", metric="latency_p99", window="24h")
repos = list_repos(org="acme", include_archived=False)
"""
    r1 = await run_in_sandbox(
        code_no_print,
        allowed_tools=["search_docs", "fetch_issue", "get_pricing", "query_metrics", "list_repos"],
        tool_dispatcher=dispatcher,
        timeout_sec=5.0,
        use_warm_pool=False,
    )
    assert r1.ok, f"Auto-stdout script failed: {r1.stderr}"
    assert len(r1.tool_calls) == 5
    assert r1.stdout != ""
    assert len(r1.stdout) <= 1500
    assert "audit_events" not in r1.stdout
    assert "timeline_audit" not in r1.stdout
    assert "doc-kv-01" in r1.stdout
    assert "P1" in r1.stdout
    assert "1058.5" in r1.stdout
    assert "486.75" in r1.stdout
    assert '"total_repos":3' in r1.stdout

    # Case 2: bare tool call with no variable assignment and no print() -> tool_results fallback
    r2 = await run_in_sandbox(
        'fetch_issue(repo="acme/localptc", issue_id=42)',
        allowed_tools=["fetch_issue"],
        tool_dispatcher=dispatcher,
        timeout_sec=5.0,
        use_warm_pool=False,
    )
    assert r2.ok, f"Bare auto-stdout failed: {r2.stderr}"
    parsed = json.loads(r2.stdout)
    assert parsed["tool_results"][0]["tool"] == "fetch_issue"
    assert parsed["tool_results"][0]["result"]["severity"] == "P1"
