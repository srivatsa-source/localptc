"""Minimal, zero-dependency synchronous execution harness running INSIDE the Docker sandbox.

Injects plain synchronous Python tool stubs backed by a nonce-authenticated JSON-lines
RPC bridge on stdin/stdout. Runs as non-root with --network=none and --read-only rootfs.
Thread-safe so callers can invoke tools sequentially OR via ThreadPoolExecutor.
If a script calls >=1 tool and exits 0 with empty stdout, emits a compact <=1500-char
JSON summary of assigned user variables (or tool results) so Turn 2 always gets the facts.
"""

from __future__ import annotations

import json
import sys
import threading
import traceback
import types
from typing import Any

_MAX_AUTO_STDOUT_CHARS = 1500
_NOISY_KEYS = frozenset(
    {
        "body",
        "logs",
        "raw",
        "audit_events",
        "timeline_audit",
        "debug_diagnostics",
        "scrape_diagnostics",
        "billing_footnotes",
        "html_excerpt",
        "ci_matrix_cache",
        "comments",
        "series",
        "metadata",
        "trace",
        "pagination",
        "promql",
    }
)


def _compact_value(
    value: Any,
    *,
    depth: int = 0,
    max_str: int = 120,
    max_list: int = 5,
    max_depth: int = 4,
    keep_nested_lists: bool = True,
) -> Any:
    """Recursively drop noisy payload fields and trim bulky lists/strings for Turn 2."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= max_str else value[: max_str - 3] + "..."
    if depth >= max_depth:
        return str(value)[:max_str]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key = str(k)
            if key.lower() in _NOISY_KEYS:
                continue
            if not keep_nested_lists and isinstance(v, (list, tuple)):
                if v and isinstance(v[0], dict):
                    # Keep compact first element (e.g., top search result id/title)
                    out[key] = [
                        _compact_value(
                            v[0],
                            depth=depth + 1,
                            max_str=max_str,
                            max_list=1,
                            max_depth=max_depth,
                            keep_nested_lists=False,
                        )
                    ]
                continue
            out[key] = _compact_value(
                v,
                depth=depth + 1,
                max_str=max_str,
                max_list=max_list,
                max_depth=max_depth,
                keep_nested_lists=keep_nested_lists,
            )
        return out
    if isinstance(value, (list, tuple)):
        return [
            _compact_value(
                item,
                depth=depth + 1,
                max_str=max_str,
                max_list=max_list,
                max_depth=max_depth,
                keep_nested_lists=keep_nested_lists,
            )
            for item in value[:max_list]
        ]
    return str(value)[:max_str]


def _build_auto_stdout(
    exec_globals: dict[str, Any],
    reserved_keys: set[str],
    tool_results: list[tuple[str, Any]],
) -> str:
    """Build a compact JSON summary (<=1500 chars) giving every variable fair budget."""
    raw_vars: dict[str, Any] = {}
    for key, val in exec_globals.items():
        if key in reserved_keys or key.startswith("_"):
            continue
        if isinstance(val, (types.ModuleType, types.FunctionType, type)):
            continue
        if callable(val):
            continue
        raw_vars[key] = val

    if not raw_vars:
        source: dict[str, Any] = {
            "tool_results": [{"tool": n, "result": r} for n, r in tool_results]
        }
    else:
        source = raw_vars

    # Pass 1: standard compaction
    payload = {k: _compact_value(v) for k, v in source.items()}
    rendered = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(rendered) <= _MAX_AUTO_STDOUT_CHARS:
        return rendered

    # Pass 2: tighter compaction per key so ALL variables fit inside the 1,500-char cap
    # (keeps scalar fields, nested scalar dicts like `summary`, and only the top element of lists)
    tight: dict[str, Any] = {}
    for k, v in source.items():
        tight[k] = _compact_value(
            v,
            max_str=48,
            max_list=2,
            max_depth=3,
            keep_nested_lists=False,
        )
    rendered = json.dumps(tight, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(rendered) <= _MAX_AUTO_STDOUT_CHARS:
        return rendered

    # Pass 3: strict per-variable character budget so no trailing variable is starved
    n_keys = max(len(tight), 1)
    per_budget = max(40, (_MAX_AUTO_STDOUT_CHARS - 20 - n_keys * 12) // n_keys)
    bounded: dict[str, Any] = {}
    for k, v in tight.items():
        piece = json.dumps(v, ensure_ascii=False, separators=(",", ":"), default=str)
        if len(piece) <= per_budget:
            bounded[k] = v
        else:
            # Prefer scalars-only dict before slicing string
            if isinstance(v, dict):
                scalars = {
                    sk: sv
                    for sk, sv in v.items()
                    if isinstance(sv, (bool, int, float, str)) or (
                        isinstance(sv, dict) and all(isinstance(xv, (bool, int, float, str)) for xv in sv.values())
                    )
                }
                s_piece = json.dumps(scalars, ensure_ascii=False, separators=(",", ":"), default=str)
                bounded[k] = scalars if len(s_piece) <= per_budget else s_piece[: per_budget - 3] + "..."
            else:
                bounded[k] = piece[: per_budget - 3] + "..."

    rendered = json.dumps(bounded, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(rendered) > _MAX_AUTO_STDOUT_CHARS:
        rendered = rendered[: _MAX_AUTO_STDOUT_CHARS - 3] + "..."
    return rendered


class _TeeCaptureStdout:
    """Forwards user stdout live to real_stdout while recording whether any non-whitespace printed."""

    def __init__(self, target: Any) -> None:
        self._target = target
        self._lock = threading.Lock()
        self.has_output = False

    def write(self, data: str) -> int:
        if not data:
            return 0
        with self._lock:
            if data.strip():
                self.has_output = True
            return self._target.write(data)

    def flush(self) -> None:
        with self._lock:
            self._target.flush()


def _run_harness() -> int:
    real_stdout = sys.stdout
    real_stdin = sys.stdin

    init_line = real_stdin.readline()
    if not init_line:
        sys.stderr.write("Missing sandbox init payload\n")
        return 2

    try:
        init = json.loads(init_line)
    except json.JSONDecodeError as exc:
        sys.stderr.write(f"Invalid sandbox init JSON: {exc}\n")
        return 2

    nonce: str = str(init["nonce"])
    code: str = str(init["code"])
    tools: list[str] = list(init.get("tools", []))
    tool_map: dict[str, str] = dict(init.get("tool_map", {t: t for t in tools}))
    max_calls: int = int(init.get("max_calls", 50))
    rpc_prefix = f"__PTC_RPC_{nonce}__:"

    write_lock = threading.Lock()
    pending_lock = threading.Lock()
    # Maps call_id -> (done_event, [ok_bool, payload_or_error])
    pending: dict[str, tuple[threading.Event, list[Any]]] = {}
    call_counter = 0
    call_counter_lock = threading.Lock()
    results_lock = threading.Lock()
    tool_results: list[tuple[str, Any]] = []
    closed = threading.Event()

    def _emit_rpc(payload: dict[str, Any]) -> None:
        line = rpc_prefix + json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"
        with write_lock:
            real_stdout.write(line)
            real_stdout.flush()

    def _stdin_reader() -> None:
        while not closed.is_set():
            line = real_stdin.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("type") == "tool_result":
                call_id = str(msg.get("id", ""))
                with pending_lock:
                    slot = pending.pop(call_id, None)
                if slot is not None:
                    evt, box = slot
                    if msg.get("ok"):
                        box.extend([True, msg.get("result")])
                    else:
                        box.extend([False, str(msg.get("error", "Tool call failed"))])
                    evt.set()
        # Wake any blocked calls if stdin closes unexpectedly
        with pending_lock:
            remaining = list(pending.values())
            pending.clear()
        for evt, box in remaining:
            if not box:
                box.extend([False, "Tool bridge disconnected"])
            evt.set()

    reader = threading.Thread(target=_stdin_reader, daemon=True)
    reader.start()

    def _make_tool_stub(py_name: str, wire_name: str):
        def _stub(*args: Any, **kwargs: Any) -> Any:
            nonlocal call_counter
            with call_counter_lock:
                call_counter += 1
                idx = call_counter
                if idx > max_calls:
                    raise RuntimeError(f"Exceeded max tool call limit ({max_calls})")
            call_id = f"c{idx}"
            if args and not kwargs:
                call_args: dict[str, Any] = {"__positional_args__": list(args)}
            elif args and kwargs:
                call_args = dict(kwargs)
                call_args["__positional_args__"] = list(args)
            else:
                call_args = dict(kwargs)

            evt = threading.Event()
            box: list[Any] = []
            with pending_lock:
                pending[call_id] = (evt, box)
            _emit_rpc(
                {
                    "type": "tool_call",
                    "id": call_id,
                    "name": wire_name,
                    "args": call_args,
                }
            )
            evt.wait()
            ok, payload = box[0], box[1]
            if not ok:
                raise RuntimeError(payload)
            with results_lock:
                tool_results.append((wire_name, payload))
            return payload

        _stub.__name__ = py_name
        _stub.__qualname__ = py_name
        return _stub

    exec_globals: dict[str, Any] = {
        "__name__": "__main__",
        "json": json,
    }
    for py_name, wire_name in tool_map.items():
        exec_globals[py_name] = _make_tool_stub(py_name, wire_name)
    reserved_keys = set(exec_globals.keys())

    capture = _TeeCaptureStdout(real_stdout)
    sys.stdout = capture  # type: ignore[assignment]
    try:
        compiled = compile(code, "<ptc_script>", "exec")
        exec(compiled, exec_globals, exec_globals)
        with results_lock:
            has_tool_calls = len(tool_results) > 0
            results_snapshot = list(tool_results)
        if has_tool_calls and not capture.has_output:
            summary = _build_auto_stdout(exec_globals, reserved_keys, results_snapshot)
            with write_lock:
                real_stdout.write(summary + "\n")
                real_stdout.flush()
        return 0
    except SyntaxError as exc:
        sys.stderr.write(f"SyntaxError: {exc.msg} (line {exc.lineno})\n")
        return 3
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        sys.stdout = real_stdout
        closed.set()
        try:
            real_stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(_run_harness())
