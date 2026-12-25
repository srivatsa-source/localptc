# LocalPTC

Drop-in FastAPI proxy bringing Python Programmatic Tool Calling (PTC), stateful `/v1/responses` + `/v1/responses/compact`, and KV-cache-safe prompt canonicalization to local LLMs (Ollama, vLLM, llama.cpp).

![LocalPTC live benchmark demo on 4 GB GTX 1650 with Ollama qwen2.5-coder:3b: Standard tool loop fails 0/5 vs. LocalPTC sandboxed Python 5/5 PASS](docs/assets/demo.gif)
*Live 1× real-time run on a 4 GB GTX 1650 (`Ollama qwen2.5-coder:3b`): Standard tool loop fails `0/5` vs. LocalPTC sandboxed Python `5/5 PASS`.*

> **Proof on live `openai/gpt-oss-20b` (Groq):** On both `parallel` (5 noisy tools) and `chained` (7 dependent tools), Standard Loop hit HTTP `429` rate limits and **crashed with `HTTP 413 Payload Too Large` (`0/5` accuracy)**. LocalPTC completed both in **`2` LLM turns, `0` retries, `~2.7k` tokens, `3.1–3.6 s`, and `5/5` accuracy** inside a hardened single-use Docker sandbox.

![LocalPTC vs. Standard Loop on Groq openai/gpt-oss-20b: Standard Loop hits 429 rate limits and HTTP 413 Payload Too Large while LocalPTC finishes in 3.613s with 5/5 accuracy](docs/assets/groq-gpt-oss-20b-parallel.png)

## Architecture

```mermaid
flowchart LR
    C["Client (OpenAI SDK / curl)"] --> A["FastAPI Proxy (/v1/chat/completions, /v1/responses)"]
    A --> K["Canonicalizer + Prefix Hasher & Redis Tool Cache"]
    K --> S["State Store (Redis + SQLite/Postgres) & Compactor"]
    S --> G["Sync PTC Stub Generator (Returns: schema hints)"]
    G --> L["Local LLM (Ollama / vLLM / llama.cpp)"]
    L --> E["Code Extractor & Turn-1 Nudge Retry"]
    E --> D["Hardened Docker Sandbox (Warm Single-Use Pool)"]
    D -->|"--network=none --read-only --cap-drop=ALL"| H["harness.py + 3-Pass Stdout Compactor"]
    H -->|"Nonce-prefixed RPC bridge"| T["Allowlisted Tools / Mock Tools"]
    H -->|"Distilled stdout (<=1500 chars)"| F["Self-Heal (1 retry) / Standard Fallback"]
    F --> U["Live Next.js Trace UI (/ws/traces)"]
```

Every generated script runs inside an ephemeral non-root container (`--network=none`, `--read-only`, `--memory=128m`, `--memory-swap=128m`, `--cpus=0.5`, `--pids-limit=64`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--user 65534:65534`, `--tmpfs /tmp:rw,noexec,nosuid,size=16m`). **Never runs raw `exec()` on the host OS.**

## Verified Benchmarks

### Live OpenAI-Compatible API (`openai/gpt-oss-20b @ api.groq.com`, warm Docker sandbox pool)

| Scenario | Run | Wall-Clock | LLM Turns | Total Tokens | Tool Calls | 429 Retries (Sleep) | Sandbox | Accuracy | Prefix Stable | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `parallel` (5 noisy tools, 3.8–4.7 KB JSON each) | Standard Loop | `77.124 s` | `0` | `0` *(failed)* | `0` | `2 (73.0s)` | — | `0/5` | `False` | **FAILED (`HTTP 413 Payload Too Large`)** |
| `parallel` (5 noisy tools, 3.8–4.7 KB JSON each) | **LocalPTC** | **`3.613 s`** | **`2`** | **`2,736`** *(1,439 in / 1,297 out)* | **`5`** | **`0 (0.0s)`** | `1,122.6 ms` | **`5/5`** | `True` | Completed cleanly in 2 turns |
| `chained` (7 dependent tools: `list_repos` → filter active → `fetch_issue` + `query_metrics` per repo) | Standard Loop | `38.230 s` | `0` | `0` *(failed)* | `0` | `1 (35.0s)` | — | `0/5` | `False` | **FAILED (`HTTP 413 Payload Too Large`)** |
| `chained` (7 dependent tools: `list_repos` → filter active → `fetch_issue` + `query_metrics` per repo) | **LocalPTC** | **`3.071 s`** | **`2`** | **`2,642`** *(1,470 in / 1,172 out)* | **`7`** | **`0 (0.0s)`** | `841.1 ms` | **`5/5`** | `True` | Completed cleanly in 2 turns |

Distilled sandbox `stdout` from the `parallel` run:
```text
doc_id=doc-kv-01
severity=P1
estimated_monthly_usd=1058.5
p99_latency_ms=486.75
active_repo_count=3
```

### Live Local GPU (`GTX 1650 4 GB VRAM`, `num_ctx=8192`, live Docker sandbox)

| Run | Mode / Scenario | Wall-Clock | Total Tokens | Tool Calls | Sandbox | Accuracy | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen2.5:3b` | Standard Loop (`parallel`, 5 tools) | `70.53 s` | `8,969` | `5` | — | `0/5` | Context overflow |
| `qwen2.5-coder:3b` | Standard Loop (`parallel`, 5 tools) | `10.99 s` | `716` | `0` | — | `0/5` | Failed native tool calls |
| `qwen2.5-coder:3b` + **LocalPTC** | PTC (`parallel`, 5 tools) | **`12.39 s`** | **`1,614`** | **`5`** | `765.5 ms` | **`5/5`** | **5.7× faster & 82% fewer tokens** vs. `qwen2.5:3b` Standard Loop |
| `qwen2.5-coder:3b` + **LocalPTC** | PTC (`chained`, 7 tools) | `31.89 s` | `5,198` | fallback | — | `0/5` | Honest limitation: 3B models struggle on 60+ line chained scripts; 7B+ recommended |

### Simulated 7B Mock Baseline *(simulated latency model — NOT live GPU)*

| Scenario | Standard Loop (Warm Pool) | LocalPTC (Warm Pool) | Speedup | Token Reduction | Accuracy |
| --- | --- | --- | ---: | ---: | ---: |
| `chained` (7 tools, 8 vs. 2 turns) | `12.35 s` / `55,256 tok` | `5.26 s` / `1,597 tok` | **`2.35×`** | **`97.1%`** | **`5/5`** |

## Key Engineering Lessons

- **Plain synchronous `def` stubs beat `async`/`await` for small local models:** Live `qwen2.5:3b` runs repeatedly forgot `await` (`RuntimeWarning: coroutine was never awaited`) or triggered nested `asyncio.run()` errors. Switching stubs and `harness.py` to plain synchronous `def` functions backed by a thread-safe `threading.Event` RPC bridge eliminated the entire failure class while staying fast (sub-ms per RPC call).
- **3-pass budget-aware auto-stdout capture rescues forgotten `print()` calls:** When `qwen2.5-coder:3b` called all 5 tools into variables but omitted `print()`, Turn 2 returned 9 tokens (`0/5` accuracy). Adding an empty-stdout fallback in `sandbox_harness.py` (noisy-key stripping, nested-list trimming, and fair per-variable character budgeting capped at 1,500 chars) preserves all 5 ground-truth facts automatically.
- **Hardened single-use warm Docker pool instead of host `exec()`:** Keeping 1 idle hardened container pre-started, executing `harness.py` via `docker exec -i`, immediately running `docker rm -f`, and refilling asynchronously guarantees strict single-use container isolation with no leftover state across requests.

## Quickstart

### 1. Run the Full Stack with Docker Compose
```bash
docker compose up --build
```
- FastAPI proxy: `http://localhost:8000` (Swagger docs at `/docs`)
- Live Next.js trace UI: `http://localhost:3000`
- Mock tools server: `http://localhost:8001`
- Redis: `localhost:6379`

### 2. Local Development, Tests & Benchmarks
```powershell
# Build the hardened sandbox image
docker build -f Dockerfile.sandbox -t localptc-sandbox:latest .

# Lint & test suite
.\.venv\Scripts\ruff.exe check api tests
.\.venv\Scripts\pytest.exe -v

# Live Ollama benchmark (requires Docker Desktop + Ollama)
.\.venv\Scripts\python.exe tests\benchmark.py --mode ollama --model qwen2.5-coder:3b --scenario parallel --num-ctx 8192
.\.venv\Scripts\python.exe tests\benchmark.py --mode ollama --model qwen2.5-coder:3b --scenario chained --num-ctx 8192

# Deterministic simulated mock benchmark
.\.venv\Scripts\python.exe tests\benchmark.py --mode mock --scenario chained
```

Copy `.env.example` to `.env` to override `UPSTREAM_BASE_URL`, `UPSTREAM_API_KEY`, `UPSTREAM_TIMEOUT_SEC`, `REDIS_URL`, `DATABASE_URL`, or `SANDBOX_TIMEOUT_SEC`.

## AWS EC2 Deployment Note

Deploy on **AWS EC2 (Ubuntu)** with Docker Compose—**not ECS Fargate**—because LocalPTC spawns isolated sibling sandbox containers via the mounted Docker socket (`/var/run/docker.sock`), which Fargate does not expose:

```bash
DATABASE_URL="postgresql://user:pass@host:5432/localptc" \
UPSTREAM_BASE_URL="http://your-vllm-or-ollama-host:8000/v1" \
docker compose up -d --build
```

## Test Status

- **Pytest:** `28/28 passed` (canonicalizer, state store & compaction, API integration, live Docker isolation security, warm pool lifecycle, sync PTC E2E, auto-stdout capture, Turn-1 nudge retry, and accuracy gate)
- **Linter:** `ruff check api tests` clean
- **Frontend:** `Next.js 15.5.31` production build clean (`/` route: `5.42 kB`, First Load JS: `108 kB`)

## License

MIT — see [LICENSE](LICENSE).
