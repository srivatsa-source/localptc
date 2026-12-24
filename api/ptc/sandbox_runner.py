"""Docker-isolated Python sandbox runner with allowlisted stdin/stdout RPC tool-bridge.

Security guarantees:
- NEVER executes untrusted code with raw `exec()` on the host OS.
- Always launches an ephemeral container with:
    --rm --network=none --read-only --memory=128m --cpus=0.5
    --pids-limit=64 --cap-drop=ALL --security-opt=no-new-privileges
    --user 65534:65534 --tmpfs /tmp:rw,noexec,nosuid,size=16m
- Enforces strict wall-clock timeout and forcibly removes timed-out containers.
- Validates every RPC tool call against an explicit allowlist and per-run call cap.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import shutil
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from api.config import settings

ToolDispatcher = Callable[[str, dict[str, Any]], Awaitable[tuple[Any, bool]]]
# Returns (result_payload, cache_hit)


class SandboxUnavailableError(RuntimeError):
    """Raised when Docker daemon or sandbox image is unavailable."""


@dataclass
class ToolCallRecord:
    """Audit record for a single tool invocation routed through the host bridge."""

    id: str
    name: str
    args: dict[str, Any]
    ok: bool
    cache_hit: bool = False
    duration_ms: float = 0.0
    error: str | None = None
    raw_bytes: int = 0


@dataclass
class SandboxResult:
    """Structured result from a single isolated sandbox execution."""

    ok: bool
    stdout: str
    stderr: str
    exit_code: int
    duration_ms: float
    timed_out: bool = False
    oom_killed: bool = False
    truncated: bool = False
    error_type: str | None = None  # "syntax" | "runtime" | "timeout" | "oom" | "unavailable"
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    tool_cache_hits: int = 0
    total_raw_tool_bytes: int = 0
    container_name: str = ""
    attempts: int = 1
    used_warm_pool: bool = False
    startup_ms: float = 0.0


def is_docker_available(docker_bin: str | None = None) -> tuple[bool, str]:
    """Quick check whether Docker CLI exists and daemon responds."""
    import subprocess

    bin_path = docker_bin or settings.SANDBOX_DOCKER_BIN
    if shutil.which(bin_path) is None:
        return False, f"Docker binary `{bin_path}` not found on PATH"
    try:
        proc = subprocess.run(
            [bin_path, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "Docker daemon unreachable").strip()
            return False, err
        return True, proc.stdout.strip()
    except Exception as exc:
        return False, str(exc)


def is_sandbox_image_present(image: str | None = None, docker_bin: str | None = None) -> bool:
    import subprocess

    bin_path = docker_bin or settings.SANDBOX_DOCKER_BIN
    target_image = image or settings.SANDBOX_IMAGE
    try:
        proc = subprocess.run(
            [bin_path, "image", "inspect", target_image],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0
    except Exception:
        return False


def build_docker_command(
    container_name: str,
    *,
    image: str | None = None,
    memory: str | None = None,
    cpus: str | None = None,
    pids_limit: int | None = None,
    docker_bin: str | None = None,
) -> list[str]:
    """Construct the hardened `docker run` command list."""
    return [
        docker_bin or settings.SANDBOX_DOCKER_BIN,
        "run",
        "--rm",
        "-i",
        "--name",
        container_name,
        "--network=none",
        "--read-only",
        f"--memory={memory or settings.SANDBOX_MEMORY}",
        f"--memory-swap={memory or settings.SANDBOX_MEMORY}",
        f"--cpus={cpus or settings.SANDBOX_CPUS}",
        f"--pids-limit={pids_limit or settings.SANDBOX_PIDS_LIMIT}",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        "65534:65534",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=16m",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "--env",
        "PYTHONUNBUFFERED=1",
        image or settings.SANDBOX_IMAGE,
        "python",
        "-u",
        "/sandbox/harness.py",
    ]


def build_idle_docker_command(
    container_name: str,
    *,
    image: str | None = None,
    memory: str | None = None,
    cpus: str | None = None,
    pids_limit: int | None = None,
    docker_bin: str | None = None,
) -> list[str]:
    """Construct the hardened detached `docker run` command for an idle warm container."""
    return [
        docker_bin or settings.SANDBOX_DOCKER_BIN,
        "run",
        "-d",
        "--rm",
        "--name",
        container_name,
        "--network=none",
        "--read-only",
        f"--memory={memory or settings.SANDBOX_MEMORY}",
        f"--memory-swap={memory or settings.SANDBOX_MEMORY}",
        f"--cpus={cpus or settings.SANDBOX_CPUS}",
        f"--pids-limit={pids_limit or settings.SANDBOX_PIDS_LIMIT}",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        "65534:65534",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=16m",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "--env",
        "PYTHONUNBUFFERED=1",
        "--entrypoint",
        "python",
        image or settings.SANDBOX_IMAGE,
        "-c",
        "import signal; signal.pause()",
    ]


def build_exec_docker_command(
    container_name: str,
    *,
    docker_bin: str | None = None,
) -> list[str]:
    """Construct the `docker exec -i` command to execute harness.py inside a claimed warm container."""
    return [
        docker_bin or settings.SANDBOX_DOCKER_BIN,
        "exec",
        "-i",
        container_name,
        "python",
        "-u",
        "/sandbox/harness.py",
    ]


async def _force_remove_container(container_name: str, docker_bin: str) -> None:
    try:
        proc = await asyncio.create_subprocess_exec(
            docker_bin,
            "rm",
            "-f",
            container_name,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except Exception:
        pass


class WarmSandboxPool:
    """Maintains 1 pre-warmed, hardened, single-use Docker container for low-latency PTC calls.

    Every claimed container is executed via `docker exec -i` and immediately destroyed with
    `docker rm -f` after the call so no state ever persists between scripts. A replacement
    container is spawned asynchronously in the background.
    """

    def __init__(self, size: int = 1) -> None:
        self._size = max(1, size)
        self._lock = threading.Lock()
        self._idle_container: str | None = None
        self._idle_spec: tuple[str, str, str, int, str] | None = None
        self._warm_task: asyncio.Task[None] | None = None
        self._warm_loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._background_tasks: set[asyncio.Task[None]] = set()

    @staticmethod
    def _default_spec() -> tuple[str, str, str, int, str]:
        return (
            settings.SANDBOX_IMAGE,
            settings.SANDBOX_MEMORY,
            settings.SANDBOX_CPUS,
            settings.SANDBOX_PIDS_LIMIT,
            settings.SANDBOX_DOCKER_BIN,
        )

    @property
    def idle_container(self) -> str | None:
        with self._lock:
            return self._idle_container

    def claim(
        self,
        *,
        image: str,
        memory: str,
        cpus: str,
        pids_limit: int,
        docker_bin: str,
    ) -> str | None:
        """Atomically claim the warm container if it matches the requested hardening spec."""
        requested = (image, memory, cpus, pids_limit, docker_bin)
        with self._lock:
            if self._closed or self._idle_container is None:
                return None
            if self._idle_spec != requested:
                return None
            name = self._idle_container
            self._idle_container = None
            self._idle_spec = None
            return name

    async def _spawn_idle(self, spec: tuple[str, str, str, int, str] | None = None) -> str | None:
        target_spec = spec or self._default_spec()
        image, memory, cpus, pids_limit, docker_bin = target_spec
        try:
            _check_sandbox_ready_cached(image, docker_bin)
        except SandboxUnavailableError:
            return None

        container_name = f"localptc-warm-{uuid.uuid4().hex[:12]}"
        cmd = build_idle_docker_command(
            container_name,
            image=image,
            memory=memory,
            cpus=cpus,
            pids_limit=pids_limit,
            docker_bin=docker_bin,
        )
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            await asyncio.wait_for(proc.wait(), timeout=15.0)
            if proc.returncode != 0:
                return None
        except asyncio.CancelledError:
            await _force_remove_container(container_name, docker_bin)
            raise
        except Exception:
            await _force_remove_container(container_name, docker_bin)
            return None

        stale_to_remove: str | None = None
        with self._lock:
            if self._closed or self._idle_container is not None:
                stale_to_remove = container_name
            else:
                self._idle_container = container_name
                self._idle_spec = target_spec

        if stale_to_remove is not None:
            await _force_remove_container(stale_to_remove, docker_bin)
            return None
        return container_name

    async def warm(self) -> str | None:
        """Ensure 1 idle warm container is running (safe to call concurrently)."""
        with self._lock:
            if self._closed:
                return None
            if self._idle_container is not None:
                return self._idle_container
        return await self._spawn_idle()

    def schedule_refill(self) -> None:
        """Asynchronously spin up a fresh replacement container in the background."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        with self._lock:
            if self._closed or self._idle_container is not None:
                return
            if (
                self._warm_task is not None
                and self._warm_loop is loop
                and not self._warm_task.done()
            ):
                return
            task = loop.create_task(self._spawn_idle())
            self._warm_task = task
            self._warm_loop = loop
            self._background_tasks.add(task)

        def _cleanup_ref(t: asyncio.Task[None]) -> None:
            with self._lock:
                self._background_tasks.discard(t)
                if self._warm_task is t:
                    self._warm_task = None
                    self._warm_loop = None

        task.add_done_callback(_cleanup_ref)

    async def wait_for_refill(self, timeout_sec: float = 15.0) -> None:
        """Wait for any in-flight refill task on the current loop (useful for tests/benchmarks)."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        with self._lock:
            task = self._warm_task if self._warm_loop is loop else None
        if task is not None and not task.done():
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout_sec)

    async def shutdown(self) -> None:
        """Cancel any in-flight refill and destroy the idle container cleanly."""
        with self._lock:
            self._closed = True
            idle_name = self._idle_container
            idle_bin = self._idle_spec[4] if self._idle_spec else settings.SANDBOX_DOCKER_BIN
            self._idle_container = None
            self._idle_spec = None
            try:
                cur_loop = asyncio.get_running_loop()
            except RuntimeError:
                cur_loop = None
            tasks = [
                t
                for t in list(self._background_tasks)
                if cur_loop is not None and t.get_loop() is cur_loop
            ]
            self._background_tasks.clear()
            if self._warm_loop is cur_loop:
                self._warm_task = None
                self._warm_loop = None

        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        # Capture any container that finished registering just before cancellation
        with self._lock:
            extra_name = self._idle_container
            extra_bin = self._idle_spec[4] if self._idle_spec else settings.SANDBOX_DOCKER_BIN
            self._idle_container = None
            self._idle_spec = None

        if idle_name:
            await _force_remove_container(idle_name, idle_bin)
        if extra_name and extra_name != idle_name:
            await _force_remove_container(extra_name, extra_bin)

    def reset_for_reuse(self) -> None:
        """Re-open pool after shutdown (used by tests or server restarts)."""
        with self._lock:
            self._closed = False


warm_sandbox_pool = WarmSandboxPool(size=1)


_PREFLIGHT_CACHE: dict[tuple[str, str], tuple[float, bool, str]] = {}
_PREFLIGHT_TTL_SEC = 60.0


def clear_preflight_cache() -> None:
    """Clear cached Docker availability/image inspection results."""
    _PREFLIGHT_CACHE.clear()


def _check_sandbox_ready_cached(target_image: str, bin_path: str) -> None:
    """Verify Docker daemon and sandbox image with a short TTL cache to avoid 600ms+ CLI overhead per call."""
    now = time.monotonic()
    key = (bin_path, target_image)
    cached = _PREFLIGHT_CACHE.get(key)
    if cached is not None:
        expires_at, ok, msg = cached
        if now < expires_at:
            if not ok:
                raise SandboxUnavailableError(msg)
            return

    docker_ok, docker_msg = is_docker_available(bin_path)
    if not docker_ok:
        err = f"Docker sandbox unavailable: {docker_msg}"
        _PREFLIGHT_CACHE[key] = (now + 5.0, False, err)
        raise SandboxUnavailableError(err)

    if not is_sandbox_image_present(target_image, bin_path):
        err = (
            f"Sandbox image `{target_image}` not found. Build it with: "
            f"docker build -f Dockerfile.sandbox -t {target_image} ."
        )
        _PREFLIGHT_CACHE[key] = (now + 10.0, False, err)
        raise SandboxUnavailableError(err)

    _PREFLIGHT_CACHE[key] = (now + _PREFLIGHT_TTL_SEC, True, "")


async def run_in_sandbox(
    code: str,
    *,
    allowed_tools: list[str],
    tool_map: dict[str, str] | None = None,
    tool_dispatcher: ToolDispatcher | None = None,
    timeout_sec: float | None = None,
    memory: str | None = None,
    cpus: str | None = None,
    max_stdout_bytes: int | None = None,
    max_tool_calls: int | None = None,
    image: str | None = None,
    docker_bin: str | None = None,
    use_warm_pool: bool = True,
    pool: WarmSandboxPool | None = None,
) -> SandboxResult:
    """Execute Python code inside an isolated Docker container with tool RPC bridge.

    When `use_warm_pool=True`, claims a pre-warmed single-use container, runs `harness.py`
    via `docker exec -i`, immediately destroys the container with `docker rm -f`, and
    asynchronously spawns a replacement container. Falls back to cold `docker run` if
    the pool is empty or unavailable.
    """
    t0 = time.perf_counter()
    bin_path = docker_bin or settings.SANDBOX_DOCKER_BIN
    target_image = image or settings.SANDBOX_IMAGE
    eff_memory = memory or settings.SANDBOX_MEMORY
    eff_cpus = cpus or settings.SANDBOX_CPUS
    eff_pids = settings.SANDBOX_PIDS_LIMIT
    eff_timeout = timeout_sec if timeout_sec is not None else settings.SANDBOX_TIMEOUT_SEC
    eff_max_stdout = max_stdout_bytes if max_stdout_bytes is not None else settings.SANDBOX_MAX_STDOUT_BYTES
    eff_max_calls = max_tool_calls if max_tool_calls is not None else settings.SANDBOX_MAX_TOOL_CALLS
    active_pool = pool if pool is not None else warm_sandbox_pool

    _check_sandbox_ready_cached(target_image, bin_path)

    claimed_name: str | None = None
    if use_warm_pool:
        claimed_name = active_pool.claim(
            image=target_image,
            memory=eff_memory,
            cpus=eff_cpus,
            pids_limit=eff_pids,
            docker_bin=bin_path,
        )

    used_warm_pool = claimed_name is not None
    if claimed_name is not None:
        container_name = claimed_name
        cmd = build_exec_docker_command(container_name, docker_bin=bin_path)
    else:
        container_name = f"localptc-sbx-{uuid.uuid4().hex[:12]}"
        cmd = build_docker_command(
            container_name,
            image=target_image,
            memory=eff_memory,
            cpus=eff_cpus,
            pids_limit=eff_pids,
            docker_bin=bin_path,
        )

    nonce = secrets.token_hex(16)
    rpc_prefix = f"__PTC_RPC_{nonce}__:"
    allowlist = set(allowed_tools)
    effective_map = tool_map if tool_map is not None else {t: t for t in allowed_tools}

    init_payload = {
        "nonce": nonce,
        "code": code,
        "tools": sorted(allowlist),
        "tool_map": effective_map,
        "max_calls": eff_max_calls,
    }

    t_spawn = time.perf_counter()
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    startup_ms = round((time.perf_counter() - t_spawn) * 1000, 2)

    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    stdout_chunks: list[str] = []
    stdout_bytes = 0
    truncated = False
    stderr_chunks: list[str] = []
    tool_records: list[ToolCallRecord] = []
    cache_hits = 0
    raw_tool_bytes = 0
    stdin_lock = asyncio.Lock()
    active_tool_tasks: set[asyncio.Task[None]] = set()
    timed_out = False

    async def _send_tool_result(payload: dict[str, Any]) -> None:
        if proc.stdin is None or proc.stdin.is_closing():
            return
        data = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        async with stdin_lock:
            try:
                proc.stdin.write(data)
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    async def _dispatch_rpc(msg: dict[str, Any]) -> None:
        nonlocal cache_hits, raw_tool_bytes
        call_id = str(msg.get("id", ""))
        tool_name = str(msg.get("name", ""))
        args = msg.get("args")
        if not isinstance(args, dict):
            args = {}

        t_call = time.perf_counter()
        if len(tool_records) >= eff_max_calls:
            await _send_tool_result(
                {"type": "tool_result", "id": call_id, "ok": False, "error": "Max tool calls exceeded"}
            )
            return

        if tool_name not in allowlist:
            rec = ToolCallRecord(
                id=call_id,
                name=tool_name,
                args=args,
                ok=False,
                error=f"Tool `{tool_name}` is not allowlisted",
            )
            tool_records.append(rec)
            await _send_tool_result(
                {
                    "type": "tool_result",
                    "id": call_id,
                    "ok": False,
                    "error": rec.error,
                }
            )
            return

        if tool_dispatcher is None:
            rec = ToolCallRecord(
                id=call_id,
                name=tool_name,
                args=args,
                ok=False,
                error="No tool dispatcher registered",
            )
            tool_records.append(rec)
            await _send_tool_result(
                {"type": "tool_result", "id": call_id, "ok": False, "error": rec.error}
            )
            return

        try:
            result, hit = await tool_dispatcher(tool_name, args)
            size_bytes = len(json.dumps(result, ensure_ascii=False).encode("utf-8"))
            if hit:
                cache_hits += 1
            raw_tool_bytes += size_bytes
            tool_records.append(
                ToolCallRecord(
                    id=call_id,
                    name=tool_name,
                    args=args,
                    ok=True,
                    cache_hit=hit,
                    duration_ms=round((time.perf_counter() - t_call) * 1000, 2),
                    raw_bytes=size_bytes,
                )
            )
            await _send_tool_result({"type": "tool_result", "id": call_id, "ok": True, "result": result})
        except Exception as exc:
            err_text = str(exc)
            tool_records.append(
                ToolCallRecord(
                    id=call_id,
                    name=tool_name,
                    args=args,
                    ok=False,
                    duration_ms=round((time.perf_counter() - t_call) * 1000, 2),
                    error=err_text,
                )
            )
            await _send_tool_result(
                {"type": "tool_result", "id": call_id, "ok": False, "error": err_text}
            )

    async def _read_stdout() -> None:
        nonlocal stdout_bytes, truncated
        assert proc.stdout is not None
        while True:
            raw_line = await proc.stdout.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace")
            if line.startswith(rpc_prefix):
                body = line[len(rpc_prefix):].strip()
                try:
                    msg = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if msg.get("type") == "tool_call":
                    task = asyncio.create_task(_dispatch_rpc(msg))
                    active_tool_tasks.add(task)
                    task.add_done_callback(active_tool_tasks.discard)
                continue

            line_bytes = len(line.encode("utf-8"))
            if stdout_bytes + line_bytes <= eff_max_stdout:
                stdout_chunks.append(line)
                stdout_bytes += line_bytes
            else:
                remaining = eff_max_stdout - stdout_bytes
                if remaining > 0:
                    stdout_chunks.append(line[:remaining])
                    stdout_bytes = eff_max_stdout
                truncated = True

    async def _read_stderr() -> None:
        assert proc.stderr is not None
        total = 0
        while True:
            chunk = await proc.stderr.read(4096)
            if not chunk:
                break
            if total < 8192:
                stderr_chunks.append(chunk.decode("utf-8", errors="replace"))
                total += len(chunk)

    # Send init payload immediately
    init_bytes = (json.dumps(init_payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    async with stdin_lock:
        proc.stdin.write(init_bytes)
        await proc.stdin.drain()

    stdout_task = asyncio.create_task(_read_stdout())
    stderr_task = asyncio.create_task(_read_stderr())

    try:
        exit_code = await asyncio.wait_for(proc.wait(), timeout=eff_timeout)
    except asyncio.TimeoutError:
        timed_out = True
        exit_code = -1
        await _force_remove_container(container_name, bin_path)
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except Exception:
            pass

    for task in list(active_tool_tasks):
        task.cancel()
    await asyncio.gather(*active_tool_tasks, return_exceptions=True)

    try:
        await asyncio.wait_for(asyncio.gather(stdout_task, stderr_task), timeout=2.0)
    except Exception:
        stdout_task.cancel()
        stderr_task.cancel()

    # Always destroy claimed warm container immediately (strictly single-use) and refill async
    if used_warm_pool:
        if not timed_out:
            await _force_remove_container(container_name, bin_path)
        active_pool.schedule_refill()
    elif use_warm_pool:
        # Pool was empty during this call -> kick off a background warm container for the next call
        active_pool.schedule_refill()

    duration_ms = round((time.perf_counter() - t0) * 1000, 2)
    stdout_text = "".join(stdout_chunks)
    if truncated:
        stdout_text += "\n... [stdout truncated at max limit]"
    stderr_text = "".join(stderr_chunks)

    # If a claimed warm container vanished before executing user code, fall back cleanly to cold run
    if (
        used_warm_pool
        and exit_code in {125, 126, 127}
        and not timed_out
        and not tool_records
    ):
        return await run_in_sandbox(
            code,
            allowed_tools=allowed_tools,
            tool_map=tool_map,
            tool_dispatcher=tool_dispatcher,
            timeout_sec=eff_timeout,
            memory=eff_memory,
            cpus=eff_cpus,
            max_stdout_bytes=eff_max_stdout,
            max_tool_calls=eff_max_calls,
            image=target_image,
            docker_bin=bin_path,
            use_warm_pool=False,
            pool=active_pool,
        )

    # Docker exits with 137 on OOM kill (or SIGKILL), 125 on docker daemon/image errors
    if exit_code == 125 and not timed_out:
        _PREFLIGHT_CACHE.pop((bin_path, target_image), None)
        raise SandboxUnavailableError(
            f"Docker sandbox failed to launch container: {stderr_text.strip() or 'exit code 125'}"
        )
    oom_killed = (exit_code == 137 and not timed_out)

    error_type: str | None = None
    ok = exit_code == 0 and not timed_out
    if timed_out:
        error_type = "timeout"
        stderr_text = (stderr_text + f"\nSandbox timed out after {eff_timeout:.1f}s").strip()
    elif oom_killed:
        error_type = "oom"
        stderr_text = (stderr_text + f"\nSandbox terminated by OOM/memory limit ({eff_memory})").strip()
    elif exit_code == 3:
        error_type = "syntax"
    elif exit_code != 0:
        error_type = "runtime"

    return SandboxResult(
        ok=ok,
        stdout=stdout_text.strip(),
        stderr=stderr_text.strip(),
        exit_code=exit_code,
        duration_ms=duration_ms,
        timed_out=timed_out,
        oom_killed=oom_killed,
        truncated=truncated,
        error_type=error_type,
        tool_calls=tool_records,
        tool_cache_hits=cache_hits,
        total_raw_tool_bytes=raw_tool_bytes,
        container_name=container_name,
        attempts=1,
        used_warm_pool=used_warm_pool,
        startup_ms=startup_ms,
    )


async def execute_with_retry(
    initial_code: str,
    *,
    allowed_tools: list[str],
    tool_map: dict[str, str] | None = None,
    tool_dispatcher: ToolDispatcher | None = None,
    repair_callback: Callable[[str, str], Awaitable[str | None]] | None = None,
    max_retries: int = 1,
    timeout_sec: float | None = None,
) -> tuple[SandboxResult, str]:
    """Execute PTC script with up to `max_retries` self-heal retries on syntax/runtime errors.

    Returns (final_sandbox_result, final_code_executed).
    """
    code = initial_code
    attempts = 0
    last_result: SandboxResult | None = None

    while attempts <= max_retries:
        attempts += 1
        result = await run_in_sandbox(
            code,
            allowed_tools=allowed_tools,
            tool_map=tool_map,
            tool_dispatcher=tool_dispatcher,
            timeout_sec=timeout_sec,
        )
        result.attempts = attempts
        last_result = result

        if result.ok:
            return result, code

        # Never retry timeouts or OOM kills as self-heal syntax fixes
        if result.error_type not in {"syntax", "runtime"} or attempts > max_retries:
            return result, code

        if repair_callback is None:
            return result, code

        repaired = await repair_callback(code, result.stderr or f"Exit code {result.exit_code}")
        if not repaired or repaired.strip() == code.strip():
            return result, code
        code = repaired

    assert last_result is not None
    return last_result, code
