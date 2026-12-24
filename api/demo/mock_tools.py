"""5 realistic mock tools returning noisy 3-5KB JSON payloads.

Usable both:
1. In-process via `call_mock_tool(name, args)` and `MOCK_TOOL_SCHEMAS`.
2. As a standalone FastAPI microservice (`uvicorn api.demo.mock_tools:app --port 8001`).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import FastAPI, HTTPException

MOCK_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search internal engineering documentation and return matching articles with snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query string."},
                    "limit": {"type": "integer", "description": "Maximum results to return.", "default": 5},
                },
                "required": ["query"],
            },
            "output_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "total_hits": {"type": "integer"},
                    "results": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "title": {"type": "string"},
                                "score": {"type": "number"},
                            },
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_issue",
            "description": "Fetch details, labels, comments, and audit events for a GitHub issue.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "Repository in org/name format."},
                    "issue_id": {"type": "integer", "description": "Numeric issue ID."},
                },
                "required": ["repo", "issue_id"],
            },
            "output_schema": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "issue_id": {"type": "integer"},
                    "title": {"type": "string"},
                    "state": {"type": "string"},
                    "severity": {"type": "string"},
                    "assignee": {"type": "string"},
                    "labels": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_pricing",
            "description": "Retrieve cloud service pricing tiers, SKU metadata, and regional surcharges.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Service name (e.g. gpu-inference, redis, storage)."},
                    "region": {"type": "string", "description": "Cloud region.", "default": "us-east-1"},
                },
                "required": ["service"],
            },
            "output_schema": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "region": {"type": "string"},
                    "currency": {"type": "string"},
                    "on_demand_hourly_usd": {"type": "number"},
                    "estimated_monthly_usd": {"type": "number"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_metrics",
            "description": "Query time-series latency, error-rate, and throughput metrics for a service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Target microservice name."},
                    "metric": {"type": "string", "description": "Metric name (latency_p99, error_rate, rps)."},
                    "window": {"type": "string", "description": "Lookback window.", "default": "24h"},
                },
                "required": ["service", "metric"],
            },
            "output_schema": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "metric": {"type": "string"},
                    "window": {"type": "string"},
                    "unit": {"type": "string"},
                    "summary": {
                        "type": "object",
                        "properties": {
                            "min": {"type": "number"},
                            "max": {"type": "number"},
                            "avg": {"type": "number"},
                            "p99": {"type": "number"},
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_repos",
            "description": "List repositories in an organization with CI metadata, owners, and star counts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "org": {"type": "string", "description": "Organization slug."},
                    "include_archived": {"type": "boolean", "description": "Include archived repos.", "default": False},
                },
                "required": ["org"],
            },
            "output_schema": {
                "type": "object",
                "properties": {
                    "org": {"type": "string"},
                    "total_repos": {"type": "integer"},
                    "repositories": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "stars": {"type": "integer"},
                                "language": {"type": "string"},
                                "archived": {"type": "boolean"},
                                "open_issues": {"type": "integer"},
                            },
                        },
                    },
                },
            },
        },
    },
]


def _noise_audit_events(prefix: str, count: int = 10) -> list[dict[str, Any]]:
    return [
        {
            "event_id": f"{prefix}-evt-{i:04d}",
            "actor": f"bot-pipeline-{i % 3}@internal.example",
            "action": "index.refresh" if i % 2 == 0 else "cache.revalidate",
            "node": f"us-east-1a-worker-{i % 5}",
            "latency_ms": 14 + (i * 7) % 41,
            "trace": f"00-4bf92f3577b34da6a3ce929d0e0e{i:04d}-00f067aa0ba902b7-01",
            "tags": ["telemetry", "verbose", "internal", f"shard-{i % 4}"],
        }
        for i in range(count)
    ]


def _search_docs(query: str, limit: int = 5) -> dict[str, Any]:
    docs = [
        {
            "id": "doc-kv-01",
            "title": "KV-Cache Prefix Stability Guide",
            "url": "https://docs.internal.local/kv-cache-prefix",
            "score": 0.96,
            "summary": "Keep system prompts byte-identical and sort tool schemas to prevent silent KV-cache busts.",
            "owner": "platform-infra",
            "html_excerpt": "<div class='article'><h1>KV-Cache</h1><p>Deterministic sorting preserves prefix hits across Ollama and vLLM slots.</p></div>",
            "tags": ["kv-cache", "vllm", "ollama", "canonicalizer", "latency"],
        },
        {
            "id": "doc-ptc-02",
            "title": "Programmatic Tool Calling Spec",
            "url": "https://docs.internal.local/ptc-spec",
            "score": 0.91,
            "summary": "Batch N tool invocations into one sandboxed Python script using asyncio.gather to cut round-trips.",
            "owner": "agent-runtime",
            "html_excerpt": "<div class='article'><h1>PTC</h1><p>Return concise stdout instead of raw 5KB JSON payloads.</p></div>",
            "tags": ["ptc", "sandbox", "docker", "asyncio", "tokens"],
        },
        {
            "id": "doc-cmp-03",
            "title": "Context Compaction Policy",
            "url": "https://docs.internal.local/compaction",
            "score": 0.84,
            "summary": "Preserve user messages verbatim while summarizing bulky assistant and tool outputs.",
            "owner": "context-team",
            "html_excerpt": "<div class='article'><h1>Compaction</h1><p>Triggered when token count exceeds compact_threshold.</p></div>",
            "tags": ["compaction", "responses-api", "redis", "sqlite"],
        },
    ]
    return {
        "query": query,
        "limit": limit,
        "total_hits": 42,
        "engine": "hybrid-bm25-vector-v3",
        "pagination": {"cursor": "eyJvZmZzZXQiOjUsInNvcnQiOiJzY29yZSJ9", "has_more": True, "shards_queried": 16},
        "results": docs[: max(1, min(limit, len(docs)))],
        "debug_diagnostics": {
            "query_plan": "index_scan(docs_v4) -> rerank_cross_encoder(top=50) -> snippet_highlight",
            "raw_weights": [0.9621, 0.9104, 0.8432, 0.7123, 0.6544, 0.5912],
            "audit_events": _noise_audit_events("search", 9),
        },
    }


def _fetch_issue(repo: str, issue_id: int) -> dict[str, Any]:
    return {
        "repo": repo,
        "issue_id": issue_id,
        "title": "High p99 latency under 5-tool sequential agent loop",
        "state": "open",
        "severity": "P1",
        "assignee": "srinath",
        "labels": ["performance", "kv-cache", "tool-calling", "needs-ptc"],
        "body": (
            "When agents execute 5 sequential tool calls against local Ollama, each turn "
            "re-sends 3-5KB of noisy JSON payloads causing total context bloat (>6000 tokens) "
            "and 10-18s wall-clock latency. Recommended fix: enable PTC sandbox batching."
        ),
        "comments": [
            {
                "id": f"cmt-{i}",
                "author": f"eng-{i}@internal.example",
                "body": f"Confirmed reproduction on shard {i}; noisy telemetry fields dominate 78% of payload bytes.",
                "created_at": f"2026-12-0{i + 1}T10:00:00Z",
                "reactions": {"+1": i + 2, "eyes": 1},
            }
            for i in range(6)
        ],
        "timeline_audit": _noise_audit_events(f"issue-{issue_id}", 9),
        "metadata": {
            "webhook_deliveries": [f"wh-{i:05d}" for i in range(12)],
            "linked_prs": [f"{repo}#10{i}" for i in range(4)],
        },
    }


def _get_pricing(service: str, region: str = "us-east-1") -> dict[str, Any]:
    hourly_usd = 1.45 if "gpu" in service.lower() else 0.18
    return {
        "service": service,
        "region": region,
        "currency": "USD",
        "on_demand_hourly_usd": hourly_usd,
        "reserved_1yr_hourly_usd": round(hourly_usd * 0.62, 4),
        "estimated_monthly_usd": round(hourly_usd * 730, 2),
        "tiers": [
            {
                "sku": f"{service}-{region}-t{i}",
                "tier_name": tier,
                "unit_price": round(hourly_usd * mult, 4),
                "included_egress_gb": 100 * (i + 1),
                "sla_uptime": "99.95%" if i > 0 else "99.9%",
                "notes": "Standard enterprise regional pricing schedule with automatic volume discounts.",
            }
            for i, (tier, mult) in enumerate(
                [("starter", 0.5), ("standard", 1.0), ("performance", 1.8), ("enterprise", 3.1)]
            )
        ],
        "billing_footnotes": [
            f"Footnote {i}: Regional tax, cross-AZ transfer, and NAT gateway fees apply per catalog v2026.12."
            for i in range(10)
        ],
        "audit_events": _noise_audit_events("pricing", 7),
    }


def _query_metrics(service: str, metric: str, window: str = "24h") -> dict[str, Any]:
    base_val = 412.5 if "latency" in metric else 0.018
    samples = [
        {
            "ts": f"2026-12-24T{h:02d}:00:00Z",
            "value": round(base_val * (0.88 + (h % 7) * 0.05), 3),
            "sample_count": 1200 + h * 17,
            "host": f"{service}-pod-{h % 3}",
        }
        for h in range(24)
    ]
    values = [s["value"] for s in samples]
    return {
        "service": service,
        "metric": metric,
        "window": window,
        "unit": "ms" if "latency" in metric else "ratio",
        "summary": {
            "min": min(values),
            "max": max(values),
            "avg": round(sum(values) / len(values), 3),
            "p99": round(sorted(values)[-1], 3),
        },
        "series": samples,
        "promql": f"histogram_quantile(0.99, sum(rate({service}_{metric}_bucket[{window}])) by (le))",
        "scrape_diagnostics": _noise_audit_events("metrics", 5),
    }


def _list_repos(org: str, include_archived: bool = False) -> dict[str, Any]:
    repos = [
        {
            "name": f"{org}/localptc-core",
            "stars": 1284,
            "language": "Python",
            "archived": False,
            "default_branch": "main",
            "owner": "infra",
            "open_issues": 14,
            "description": "KV-cache-safe PTC proxy and stateful /v1/responses server.",
        },
        {
            "name": f"{org}/sandbox-runner",
            "stars": 642,
            "language": "Python",
            "archived": False,
            "default_branch": "main",
            "owner": "security",
            "open_issues": 4,
            "description": "Hardened non-root Docker execution harness with RPC tool bridge.",
        },
        {
            "name": f"{org}/localptc-ui",
            "stars": 391,
            "language": "TypeScript",
            "archived": False,
            "default_branch": "main",
            "owner": "dx",
            "open_issues": 7,
            "description": "Split-screen benchmark and live WebSocket trace dashboard.",
        },
        {
            "name": f"{org}/legacy-tool-loop",
            "stars": 112,
            "language": "JavaScript",
            "archived": True,
            "default_branch": "master",
            "owner": "archive",
            "open_issues": 0,
            "description": "Deprecated sequential JSON tool-calling loop.",
        },
    ]
    filtered = repos if include_archived else [r for r in repos if not r["archived"]]
    return {
        "org": org,
        "include_archived": include_archived,
        "total_repos": len(filtered),
        "repositories": filtered,
        "ci_matrix_cache": [
            {
                "repo": r["name"],
                "last_run_id": f"run-{idx + 8000}",
                "status": "passing",
                "duration_sec": 34 + idx * 12,
                "artifacts": [f"dist-{k}.tar.gz" for k in range(5)],
            }
            for idx, r in enumerate(repos)
        ],
        "audit_events": _noise_audit_events("repos", 8),
    }


async def call_mock_tool(name: str, args: dict[str, Any], *, simulated_latency_ms: float = 40.0) -> dict[str, Any]:
    """Async in-process dispatcher for all 5 realistic mock tools."""
    if simulated_latency_ms > 0:
        await asyncio.sleep(simulated_latency_ms / 1000.0)

    if name == "search_docs":
        return _search_docs(str(args.get("query", "")), int(args.get("limit", 5)))
    if name == "fetch_issue":
        return _fetch_issue(str(args.get("repo", "acme/localptc")), int(args.get("issue_id", 42)))
    if name == "get_pricing":
        return _get_pricing(str(args.get("service", "gpu-inference")), str(args.get("region", "us-east-1")))
    if name == "query_metrics":
        return _query_metrics(
            str(args.get("service", "localptc-api")),
            str(args.get("metric", "latency_p99")),
            str(args.get("window", "24h")),
        )
    if name == "list_repos":
        return _list_repos(str(args.get("org", "acme")), bool(args.get("include_archived", False)))

    raise ValueError(f"Unknown mock tool: {name}")


def get_payload_sizes() -> dict[str, int]:
    """Inspect byte sizes of all 5 mock tools (target: 3-5KB each)."""
    sample = {
        "search_docs": _search_docs("kv-cache"),
        "fetch_issue": _fetch_issue("acme/localptc", 42),
        "get_pricing": _get_pricing("gpu-inference"),
        "query_metrics": _query_metrics("localptc-api", "latency_p99"),
        "list_repos": _list_repos("acme"),
    }
    return {k: len(json.dumps(v).encode("utf-8")) for k, v in sample.items()}


# Standalone FastAPI server for docker-compose `mock-tools` service
app = FastAPI(title="LocalPTC Mock Tools Server", version="0.1.0")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "tools": [t["function"]["name"] for t in MOCK_TOOL_SCHEMAS]}


@app.get("/tools")
async def list_tools() -> dict[str, Any]:
    return {"tools": MOCK_TOOL_SCHEMAS, "payload_sizes_bytes": get_payload_sizes()}


@app.post("/tools/{tool_name}")
async def invoke_tool(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    try:
        return await call_mock_tool(tool_name, args, simulated_latency_ms=40.0)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
