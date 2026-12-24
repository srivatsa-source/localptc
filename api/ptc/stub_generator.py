"""Convert OpenAI and MCP JSON-Schema tool definitions into typed async Python stubs."""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class NormalizedTool:
    """Normalized representation of a tool across OpenAI Chat, Responses, and MCP formats."""

    wire_name: str
    python_name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    returns: dict[str, Any] | str | None = None


def _sanitize_identifier(name: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z_]", "_", name.strip())
    if not cleaned:
        cleaned = "tool"
    if cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    if keyword.iskeyword(cleaned):
        cleaned = f"{cleaned}_"
    return cleaned


def normalize_tool(raw_tool: dict[str, Any]) -> NormalizedTool:
    """Normalize an OpenAI Chat, OpenAI Responses, or MCP tool schema."""
    if isinstance(raw_tool.get("function"), dict):
        fn = raw_tool["function"]
        wire_name = str(fn.get("name", ""))
        description = str(fn.get("description", "") or "")
        parameters = fn.get("parameters") or {"type": "object", "properties": {}}
        returns = (
            fn.get("output_schema")
            or fn.get("outputSchema")
            or fn.get("returns")
            or raw_tool.get("output_schema")
            or raw_tool.get("outputSchema")
            or raw_tool.get("returns")
        )
    elif "inputSchema" in raw_tool:
        # MCP format
        wire_name = str(raw_tool.get("name", ""))
        description = str(raw_tool.get("description", "") or "")
        parameters = raw_tool.get("inputSchema") or {"type": "object", "properties": {}}
        returns = (
            raw_tool.get("outputSchema")
            or raw_tool.get("output_schema")
            or raw_tool.get("returns")
        )
    else:
        # OpenAI Responses format
        wire_name = str(raw_tool.get("name", ""))
        description = str(raw_tool.get("description", "") or "")
        parameters = raw_tool.get("parameters") or {"type": "object", "properties": {}}
        returns = (
            raw_tool.get("output_schema")
            or raw_tool.get("outputSchema")
            or raw_tool.get("returns")
        )

    if not isinstance(parameters, dict):
        parameters = {"type": "object", "properties": {}}

    return NormalizedTool(
        wire_name=wire_name,
        python_name=_sanitize_identifier(wire_name),
        description=description.strip(),
        parameters=parameters,
        returns=returns,
    )


def json_schema_to_py_type(schema: dict[str, Any] | None) -> str:
    """Map a JSON Schema fragment to a concise Python type annotation."""
    if not schema or not isinstance(schema, dict):
        return "Any"

    if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
        literals = ", ".join(repr(v) for v in schema["enum"][:8])
        return f"Literal[{literals}]"

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        parts = [json_schema_to_py_type(s) for s in schema["anyOf"]]
        dedup = list(dict.fromkeys(parts))
        return " | ".join(dedup) if dedup else "Any"

    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        parts = [json_schema_to_py_type({"type": t}) for t in schema_type]
        return " | ".join(dict.fromkeys(parts)) if parts else "Any"

    if schema_type == "string":
        return "str"
    if schema_type == "integer":
        return "int"
    if schema_type == "number":
        return "float"
    if schema_type == "boolean":
        return "bool"
    if schema_type == "null":
        return "None"
    if schema_type == "array":
        item_schema = schema.get("items")
        inner = json_schema_to_py_type(item_schema) if isinstance(item_schema, dict) else "Any"
        return f"list[{inner}]"
    if schema_type == "object":
        addl = schema.get("additionalProperties")
        if isinstance(addl, dict):
            return f"dict[str, {json_schema_to_py_type(addl)}]"
        return "dict[str, Any]"
    return "Any"


def _format_return_hint(returns: dict[str, Any] | str | None, *, depth: int = 0) -> str | None:
    """Render a compact single-line return shape hint from JSON Schema or string metadata."""
    if returns is None:
        return None
    if isinstance(returns, str):
        cleaned = " ".join(returns.split()).strip()
        return cleaned or None
    if not isinstance(returns, dict) or depth > 3:
        return "Any"

    schema_type = returns.get("type")
    if schema_type == "object" or "properties" in returns:
        props = returns.get("properties") or {}
        if isinstance(props, dict) and props:
            parts: list[str] = []
            for key in props:
                child = props[key]
                if isinstance(child, dict):
                    child_hint = _format_return_hint(child, depth=depth + 1) or "Any"
                else:
                    child_hint = "Any"
                parts.append(f"{key}: {child_hint}")
            return "{" + ", ".join(parts) + "}"
        return "dict[str, Any]"
    if schema_type == "array":
        items = returns.get("items")
        if isinstance(items, dict):
            inner = _format_return_hint(items, depth=depth + 1) or "Any"
            return f"list[{inner}]"
        return "list[Any]"
    return json_schema_to_py_type(returns)


def generate_single_stub(tool: NormalizedTool) -> str:
    """Render a single typed synchronous Python function stub with docstring."""
    props = tool.parameters.get("properties") or {}
    required = set(tool.parameters.get("required") or [])

    req_args: list[str] = []
    opt_args: list[str] = []
    arg_docs: list[str] = []

    for param_name in sorted(props.keys()):
        param_schema = props[param_name] if isinstance(props[param_name], dict) else {}
        safe_param = _sanitize_identifier(param_name)
        py_type = json_schema_to_py_type(param_schema)
        p_desc = str(param_schema.get("description", "") or "").strip()

        if param_name in required:
            req_args.append(f"{safe_param}: {py_type}")
        else:
            default_val = param_schema.get("default", None)
            if default_val is None and "None" not in py_type and py_type != "Any":
                py_type = f"{py_type} | None"
            opt_args.append(f"{safe_param}: {py_type} = {repr(default_val)}")

        if p_desc:
            arg_docs.append(f"        {safe_param}: {p_desc}")

    signature = ", ".join(req_args + opt_args)
    doc_lines: list[str] = []
    if tool.description:
        doc_lines.append(f"    {tool.description}")
    if arg_docs:
        if doc_lines:
            doc_lines.append("")
        doc_lines.append("    Args:")
        doc_lines.extend(arg_docs)
    return_hint = _format_return_hint(tool.returns)
    if return_hint:
        if doc_lines:
            doc_lines.append("")
        doc_lines.append(f"    Returns: {return_hint}")
    if doc_lines:
        doc_block = '    """' + "\n".join(doc_lines).lstrip() + '\n    """'
    else:
        doc_block = f'    """Invoke `{tool.wire_name}` tool."""'

    return (
        f"def {tool.python_name}({signature}) -> dict[str, Any]:\n"
        f"{doc_block}\n"
        f"    ..."
    )


def generate_stubs(raw_tools: list[dict[str, Any]]) -> tuple[str, dict[str, str]]:
    """Generate complete typed synchronous Python stubs and python_name -> wire_name mapping.

    Returns (stubs_source, name_map).
    """
    normalized = [normalize_tool(t) for t in raw_tools]
    normalized.sort(key=lambda t: t.wire_name)

    name_map: dict[str, str] = {}
    used_names: set[str] = set()
    stubs: list[str] = [
        "from typing import Any, Literal",
        "import json",
        "",
    ]

    for tool in normalized:
        py_name = tool.python_name
        suffix = 2
        while py_name in used_names:
            py_name = f"{tool.python_name}_{suffix}"
            suffix += 1
        used_names.add(py_name)
        tool.python_name = py_name
        name_map[py_name] = tool.wire_name
        stubs.append(generate_single_stub(tool))
        stubs.append("")

    return "\n".join(stubs).rstrip(), name_map


def build_ptc_system_prompt(raw_tools: list[dict[str, Any]]) -> tuple[str, dict[str, str]]:
    """Build deterministic PTC instructions and plain synchronous stubs to inject into the system prompt."""
    stubs_source, name_map = generate_stubs(raw_tools)
    prompt = (
        "## Programmatic Tool Calling (PTC) Mode\n"
        "You have access to the following pre-imported **synchronous** Python tool functions inside "
        "an isolated sandbox (no network, read-only filesystem, short timeout). "
        "Instead of calling tools one-by-one across multiple turns, respond with EXACTLY ONE "
        "short, plain synchronous ```python``` code block that calls the functions directly "
        "(NO `async`, NO `await`, NO `asyncio`), extracts only the requested fields using the "
        "exact keys in each stub's `Returns:` hint, and prints concise `key=value` lines.\n\n"
        "Rules:\n"
        "- Call tool functions directly as normal synchronous Python (e.g. `docs = search_docs(query='kv-cache')`).\n"
        "- Do NOT use `async def`, `await`, `asyncio.gather`, or `asyncio.run`.\n"
        "- Follow the exact JSON keys shown in each stub's `Returns:` line. Do NOT guess keys.\n"
        "- NEVER mask missing keys with `.get(..., 'N/A')`, `'unknown'`, or try/except fallbacks — "
        "index directly (e.g. `docs['results'][0]['id']`) so any mistake surfaces cleanly for auto-repair.\n"
        "- Keep the script minimal and clean on turn 1 so no retry is needed.\n"
        "- Do NOT dump raw JSON payloads with `print(res)`. Print only the exact facts requested.\n"
        "- Only standard library modules are available (`json`, `math`, `re`, `statistics`, `datetime`, `collections`, `itertools`).\n"
        "- Output ONLY the ```python``` block and nothing else when gathering data.\n\n"
        "Available Python tool stubs:\n"
        f"```python\n{stubs_source}\n```"
    )
    return prompt, name_map
