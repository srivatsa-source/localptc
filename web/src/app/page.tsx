"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  Play,
  ShieldCheck,
  Sparkles,
  Terminal,
  XCircle,
  Zap,
} from "lucide-react";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const WS_URL = process.env.NEXT_PUBLIC_WS_URL || "ws://localhost:8000/ws/traces";

interface TimelineStep {
  turn: number;
  kind: string;
  input_tokens: number;
  output_tokens: number;
  duration_ms: number;
  tools_called?: string[];
}

interface ArmMetrics {
  mode_used: string;
  wall_clock_sec: number;
  duration_ms: number;
  llm_turns: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  tool_calls_count: number;
  raw_tool_bytes: number;
  prefix_hash: string;
  prefix_stable: boolean;
  turn_timeline: TimelineStep[];
  sandbox_duration_ms?: number;
  sandbox_stdout?: string | null;
  sandbox_stderr?: string | null;
  generated_code?: string | null;
  self_healed?: boolean;
  fallback_reason?: string | null;
  relocated_items?: string[];
}

interface BenchmarkReport {
  timestamp: number;
  upstream_source: string;
  is_live_ollama: boolean;
  model: string;
  sandbox_docker_available: boolean;
  sandbox_image_present: boolean;
  standard: ArmMetrics;
  ptc: ArmMetrics;
  comparison: {
    speedup_x: number;
    token_reduction_pct: number;
    turns_saved: number;
    kill_gate_passed: boolean;
    kill_gate_criteria: string;
  };
}

interface TraceEvent {
  trace_id?: string;
  event_type?: string;
  mode_used?: string;
  llm_turns?: number;
  total_tokens?: number;
  duration_ms?: number;
  prefix_stable?: boolean;
  tool_calls_count?: number;
  tool_cache_hits?: number;
  fallback_reason?: string | null;
  timestamp?: number;
}

interface HealthInfo {
  status: string;
  backends?: { database: string; redis_connected: boolean };
  sandbox?: { docker_available: boolean; image_present: boolean };
  default_model?: string;
}

function MetricBar({
  label,
  stdVal,
  ptcVal,
  unit,
}: {
  label: string;
  stdVal: number;
  ptcVal: number;
  unit: string;
}) {
  const max = Math.max(stdVal, ptcVal, 1);
  const stdPct = (stdVal / max) * 100;
  const ptcPct = (ptcVal / max) * 100;
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-xs text-slate-400">
        <span>{label}</span>
        <span className="font-mono text-slate-300">
          {stdVal}
          {unit} vs <span className="text-emerald-400">{ptcVal}{unit}</span>
        </span>
      </div>
      <div className="space-y-1">
        <div className="h-2.5 w-full overflow-hidden rounded bg-slate-800/80">
          <div
            className="h-full rounded bg-amber-500/80 transition-all duration-500"
            style={{ width: `${Math.max(stdPct, 2)}%` }}
          />
        </div>
        <div className="h-2.5 w-full overflow-hidden rounded bg-slate-800/80">
          <div
            className="h-full rounded bg-emerald-400 transition-all duration-500"
            style={{ width: `${Math.max(ptcPct, 2)}%` }}
          />
        </div>
      </div>
    </div>
  );
}

export default function DashboardPage() {
  const [mode, setMode] = useState<"auto" | "mock" | "ollama">("auto");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [traces, setTraces] = useState<TraceEvent[]>([]);
  const [wsConnected, setWsConnected] = useState(false);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const loadHealth = useCallback(async () => {
    try {
      const res = await fetch(`${API_URL}/health`);
      if (res.ok) setHealth(await res.json());
    } catch {
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    loadHealth();
    let active = true;

    const connect = () => {
      try {
        const ws = new WebSocket(WS_URL);
        wsRef.current = ws;
        ws.onopen = () => active && setWsConnected(true);
        ws.onclose = () => {
          if (!active) return;
          setWsConnected(false);
          setTimeout(connect, 3000);
        };
        ws.onmessage = (evt) => {
          try {
            const msg = JSON.parse(evt.data);
            if (msg.event_type === "snapshot") {
              if (Array.isArray(msg.traces)) setTraces(msg.traces.slice().reverse());
              if (msg.latest_benchmark) setReport(msg.latest_benchmark);
            } else if (msg.event_type === "benchmark_summary") {
              setReport(msg);
            } else {
              setTraces((prev) => [msg, ...prev].slice(0, 25));
            }
          } catch {
            // ignore malformed frame
          }
        };
      } catch {
        setWsConnected(false);
      }
    };

    connect();
    return () => {
      active = false;
      wsRef.current?.close();
    };
  }, [loadHealth]);

  const runBenchmark = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await fetch(`${API_URL}/api/benchmark/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode }),
      });
      if (!res.ok) {
        const txt = await res.text();
        throw new Error(txt || `HTTP ${res.status}`);
      }
      const data: BenchmarkReport = await res.json();
      setReport(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run benchmark");
    } finally {
      setRunning(false);
    }
  };

  return (
    <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
      {/* Header */}
      <header className="mb-8 flex flex-col gap-4 border-b border-slate-800 pb-6 md:flex-row md:items-center md:justify-between">
        <div>
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-500/15 ring-1 ring-emerald-500/40">
              <Zap className="h-5 w-5 text-emerald-400" />
            </div>
            <h1 className="text-2xl font-bold tracking-tight text-white">LocalPTC</h1>
            <span className="rounded-full bg-slate-800 px-2.5 py-0.5 font-mono text-xs text-slate-300">
              v0.1.0
            </span>
          </div>
          <p className="mt-1.5 text-sm text-slate-400">
            Programmatic Tool Calling, Stateful <code className="text-slate-300">/v1/responses</code>{" "}
            & KV-Cache Canonicalizer for Local LLMs
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-1.5 text-xs">
            <span
              className={`h-2 w-2 rounded-full ${wsConnected ? "bg-emerald-400" : "bg-rose-400"}`}
            />
            <span className="text-slate-300">{wsConnected ? "WS Live" : "WS Offline"}</span>
          </div>
          <div className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-1.5 text-xs">
            <ShieldCheck
              className={`h-3.5 w-3.5 ${
                health?.sandbox?.docker_available && health?.sandbox?.image_present
                  ? "text-emerald-400"
                  : "text-amber-400"
              }`}
            />
            <span className="text-slate-300">
              Sandbox:{" "}
              {health?.sandbox?.docker_available && health?.sandbox?.image_present
                ? "Docker Ready"
                : "Unavailable"}
            </span>
          </div>
          <select
            value={mode}
            onChange={(e) => setMode(e.target.value as "auto" | "mock" | "ollama")}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 focus:border-emerald-500 focus:outline-none"
          >
            <option value="auto">Auto (Ollama → Mock)</option>
            <option value="mock">Mock Upstream (Deterministic)</option>
            <option value="ollama">Live Ollama (:11434)</option>
          </select>
          <button
            onClick={runBenchmark}
            disabled={running}
            className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-60"
          >
            <Play className="h-3.5 w-3.5 fill-current" />
            {running ? "Running…" : "Run 5-Tool Benchmark"}
          </button>
        </div>
      </header>

      {error && (
        <div className="mb-6 rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* KPI Strip */}
      {report ? (
        <section className="mb-8 grid grid-cols-2 gap-4 lg:grid-cols-5">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="flex items-center gap-1.5 text-xs text-slate-400">
              <Zap className="h-3.5 w-3.5 text-emerald-400" />
              Speedup
            </div>
            <div className="mt-2 font-mono text-2xl font-bold text-emerald-400">
              {report.comparison.speedup_x}×
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="flex items-center gap-1.5 text-xs text-slate-400">
              <Sparkles className="h-3.5 w-3.5 text-sky-400" />
              Token Reduction
            </div>
            <div className="mt-2 font-mono text-2xl font-bold text-sky-400">
              {report.comparison.token_reduction_pct}%
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="flex items-center gap-1.5 text-xs text-slate-400">
              <Cpu className="h-3.5 w-3.5 text-violet-400" />
              LLM Turns Saved
            </div>
            <div className="mt-2 font-mono text-2xl font-bold text-white">
              {report.comparison.turns_saved}
              <span className="ml-1 text-xs font-normal text-slate-400">
                ({report.standard.llm_turns} → {report.ptc.llm_turns})
              </span>
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="flex items-center gap-1.5 text-xs text-slate-400">
              <Database className="h-3.5 w-3.5 text-amber-400" />
              Source
            </div>
            <div className="mt-2 truncate font-mono text-sm font-semibold text-amber-300">
              {report.is_live_ollama ? `LIVE: ${report.model}` : "SIMULATED MOCK"}
            </div>
            <div className="mt-0.5 text-[11px] text-slate-500">
              Prefix {report.ptc.prefix_stable ? "Stable" : "Drifted"}
            </div>
          </div>
          <div className="col-span-2 rounded-xl border border-slate-800 bg-slate-900/60 p-4 lg:col-span-1">
            <div className="text-xs text-slate-400">Kill Gate (≥2× &amp; &gt;50%)</div>
            <div className="mt-2 flex items-center gap-2">
              {report.comparison.kill_gate_passed ? (
                <>
                  <CheckCircle2 className="h-6 w-6 text-emerald-400" />
                  <span className="font-mono text-xl font-bold text-emerald-400">PASS</span>
                </>
              ) : (
                <>
                  <XCircle className="h-6 w-6 text-rose-400" />
                  <span className="font-mono text-xl font-bold text-rose-400">FAIL</span>
                </>
              )}
            </div>
          </div>
        </section>
      ) : (
        <section className="mb-8 rounded-xl border border-dashed border-slate-700 bg-slate-900/30 p-10 text-center">
          <Activity className="mx-auto mb-3 h-8 w-8 text-slate-500" />
          <h2 className="text-base font-medium text-slate-200">
            Ready to benchmark the 5-tool noisy-JSON workload
          </h2>
          <p className="mx-auto mt-1 max-w-xl text-sm text-slate-400">
            Click <strong className="text-emerald-400">Run 5-Tool Benchmark</strong> to compare
            Standard Sequential Tool Calling against LocalPTC&apos;s sandboxed Python
            orchestration in real time.
          </p>
        </section>
      )}

      {/* Visual Comparison Bars */}
      {report && (
        <section className="mb-8 rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">Head-to-Head Metrics</h2>
            <div className="flex items-center gap-4 text-xs text-slate-400">
              <span className="flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-amber-500" /> Standard Loop
              </span>
              <span className="flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-emerald-400" /> LocalPTC
              </span>
            </div>
          </div>
          <div className="grid gap-5 md:grid-cols-3">
            <MetricBar
              label="Wall-Clock Time"
              stdVal={report.standard.wall_clock_sec}
              ptcVal={report.ptc.wall_clock_sec}
              unit="s"
            />
            <MetricBar
              label="Total Tokens"
              stdVal={report.standard.total_tokens}
              ptcVal={report.ptc.total_tokens}
              unit=""
            />
            <MetricBar
              label="LLM Round-Trips"
              stdVal={report.standard.llm_turns}
              ptcVal={report.ptc.llm_turns}
              unit=" turns"
            />
          </div>
        </section>
      )}

      {/* Split-Screen Panel */}
      {report && (
        <section className="mb-8 grid gap-6 lg:grid-cols-2">
          {/* Left: Standard Loop */}
          <div className="flex flex-col rounded-xl border border-amber-500/25 bg-slate-900/60">
            <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
              <div>
                <h3 className="text-sm font-semibold text-amber-300">
                  Standard Sequential Tool Loop
                </h3>
                <p className="text-xs text-slate-400">
                  {report.standard.llm_turns} LLM turns ·{" "}
                  {(report.standard.raw_tool_bytes / 1024).toFixed(1)} KB noisy JSON sent to model
                </p>
              </div>
              <span className="rounded bg-amber-500/15 px-2 py-1 font-mono text-xs text-amber-300">
                {report.standard.wall_clock_sec}s
              </span>
            </div>
            <div className="flex-1 space-y-2 p-4">
              {report.standard.turn_timeline.map((step) => (
                <div
                  key={step.turn}
                  className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2 text-xs"
                >
                  <div className="flex items-center gap-2.5">
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-slate-300">
                      T{step.turn}
                    </span>
                    <span className="text-slate-200">
                      {step.tools_called && step.tools_called.length > 0
                        ? `call: ${step.tools_called.join(", ")}`
                        : "final answer"}
                    </span>
                  </div>
                  <div className="flex items-center gap-3 font-mono text-[11px] text-slate-400">
                    <span>{step.input_tokens + step.output_tokens} tok</span>
                    <span>{step.duration_ms.toFixed(0)}ms</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Right: LocalPTC */}
          <div className="flex flex-col rounded-xl border border-emerald-500/30 bg-slate-900/60">
            <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
              <div>
                <h3 className="text-sm font-semibold text-emerald-400">
                  LocalPTC ({report.ptc.mode_used})
                </h3>
                <p className="text-xs text-slate-400">
                  {report.ptc.llm_turns} LLM turns ·{" "}
                  {report.ptc.tool_calls_count} sandboxed calls ·{" "}
                  {report.ptc.sandbox_duration_ms?.toFixed(0) ?? 0}ms container
                </p>
              </div>
              <span className="rounded bg-emerald-500/15 px-2 py-1 font-mono text-xs text-emerald-400">
                {report.ptc.wall_clock_sec}s
              </span>
            </div>
            <div className="space-y-4 p-4">
              {report.ptc.fallback_reason && (
                <div className="rounded-lg border border-amber-500/40 bg-amber-950/40 px-3 py-2 text-xs text-amber-200">
                  Fallback triggered: {report.ptc.fallback_reason}
                </div>
              )}
              <div>
                <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-slate-400">
                  <Terminal className="h-3.5 w-3.5 text-emerald-400" />
                  Generated Python Script
                </div>
                <pre className="max-h-56 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs leading-relaxed text-emerald-200">
                  {report.ptc.generated_code || "# No script executed"}
                </pre>
              </div>
              <div>
                <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-slate-400">
                  <Clock className="h-3.5 w-3.5 text-sky-400" />
                  Distilled Sandbox stdout
                </div>
                <pre className="overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs text-sky-200">
                  {report.ptc.sandbox_stdout || "(empty)"}
                </pre>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Live WebSocket Trace Stream */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
        <h2 className="mb-3 text-sm font-semibold text-white">Live Trace Stream (/ws/traces)</h2>
        {traces.length === 0 ? (
          <p className="text-xs text-slate-500">
            Waiting for proxy requests or benchmark runs…
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="pb-2 pr-4 font-medium">Trace ID</th>
                  <th className="pb-2 pr-4 font-medium">Mode</th>
                  <th className="pb-2 pr-4 font-medium">Turns</th>
                  <th className="pb-2 pr-4 font-medium">Tokens</th>
                  <th className="pb-2 pr-4 font-medium">Latency</th>
                  <th className="pb-2 pr-4 font-medium">Cache Hits</th>
                  <th className="pb-2 font-medium">Prefix</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono">
                {traces.map((t, i) => (
                  <tr key={t.trace_id || i} className="text-slate-300">
                    <td className="py-2 pr-4 text-slate-400">{t.trace_id || "—"}</td>
                    <td className="py-2 pr-4">
                      <span
                        className={`rounded px-1.5 py-0.5 text-[11px] ${
                          t.mode_used === "ptc"
                            ? "bg-emerald-500/15 text-emerald-300"
                            : t.mode_used === "standard"
                              ? "bg-amber-500/15 text-amber-300"
                              : "bg-rose-500/15 text-rose-300"
                        }`}
                      >
                        {t.mode_used || t.event_type || "event"}
                      </span>
                    </td>
                    <td className="py-2 pr-4">{t.llm_turns ?? "—"}</td>
                    <td className="py-2 pr-4">{t.total_tokens ?? "—"}</td>
                    <td className="py-2 pr-4">
                      {t.duration_ms ? `${t.duration_ms.toFixed(0)}ms` : "—"}
                    </td>
                    <td className="py-2 pr-4">{t.tool_cache_hits ?? 0}</td>
                    <td className="py-2">
                      {t.prefix_stable === undefined
                        ? "—"
                        : t.prefix_stable
                          ? "STABLE"
                          : "DRIFT"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </main>
  );
}
