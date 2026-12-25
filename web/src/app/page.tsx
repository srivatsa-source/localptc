"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Play,
  ShieldCheck,
  Sparkles,
  Terminal,
  Timer,
  XCircle,
  Zap,
} from "lucide-react";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const WS_URL = process.env.NEXT_PUBLIC_WS_URL || "ws://localhost:8000/ws/traces";

type PresetId = "mock_chained" | "ollama_coder_3b" | "ollama_qwen_3b";

interface PresetConfig {
  id: PresetId;
  label: string;
  mode: "mock" | "ollama";
  scenario: "chained" | "parallel";
  model?: string;
  num_ctx?: number;
}

const PRESETS: PresetConfig[] = [
  {
    id: "mock_chained",
    label: "Mock 7B Chained (Fast Demo)",
    mode: "mock",
    scenario: "chained",
  },
  {
    id: "ollama_coder_3b",
    label: "Ollama: qwen2.5-coder:3b (Parallel)",
    mode: "ollama",
    scenario: "parallel",
    model: "qwen2.5-coder:3b",
    num_ctx: 8192,
  },
  {
    id: "ollama_qwen_3b",
    label: "Ollama: qwen2.5:3b (Parallel)",
    mode: "ollama",
    scenario: "parallel",
    model: "qwen2.5:3b",
    num_ctx: 8192,
  },
];

interface AccuracyInfo {
  score: number;
  total: number;
  label: string;
  passed: boolean;
}

interface ArmMetrics {
  mode_used: string;
  error?: string | null;
  wall_clock_sec: number;
  duration_ms: number;
  llm_turns: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  tool_calls_count: number;
  raw_tool_bytes: number;
  sandbox_duration_ms?: number;
  sandbox_stdout?: string | null;
  generated_code?: string | null;
  accuracy?: AccuracyInfo;
  prefix_stable?: boolean;
}

interface BenchmarkReport {
  timestamp: number;
  scenario?: string;
  upstream_source: string;
  is_live_ollama: boolean;
  model: string;
  standard: ArmMetrics;
  ptc: ArmMetrics;
  comparison: {
    speedup_x: number | null;
    token_reduction_pct: number | null;
    turns_saved: number | null;
    kill_gate_passed: boolean;
  };
}

interface LiveStep {
  id: string;
  label: string;
  badge?: string;
  tokens?: number;
  ms?: number;
  kind: "turn" | "tool" | "error";
}

interface LiveEventLog {
  id: string;
  event_type: string;
  arm: string;
  summary: string;
  ts: string;
}

interface HealthInfo {
  status: string;
  sandbox?: { docker_available: boolean; image_present: boolean };
}

function badgeClass(eventType: string): string {
  switch (eventType) {
    case "bench_start":
      return "bg-sky-500/20 text-sky-200 ring-sky-400/40";
    case "turn_progress":
      return "bg-amber-500/20 text-amber-200 ring-amber-400/40";
    case "tool_call":
      return "bg-violet-500/20 text-violet-200 ring-violet-400/40";
    case "sandbox_start":
      return "bg-cyan-500/20 text-cyan-200 ring-cyan-400/40";
    case "sandbox_done":
      return "bg-emerald-500/20 text-emerald-200 ring-emerald-400/40";
    case "arm_complete":
    case "bench_complete":
      return "bg-emerald-500/25 text-emerald-100 ring-emerald-400/50";
    case "bench_error":
      return "bg-rose-500/25 text-rose-100 ring-rose-400/50";
    default:
      return "bg-slate-700/70 text-slate-200 ring-slate-500/40";
  }
}

export default function DashboardPage() {
  const [presetId, setPresetId] = useState<PresetId>("mock_chained");
  const [running, setRunning] = useState(false);
  const [raceStarted, setRaceStarted] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [report, setReport] = useState<BenchmarkReport | null>(null);

  // Live Standard arm state
  const [stdRunning, setStdRunning] = useState(false);
  const [stdElapsedSec, setStdElapsedSec] = useState(0);
  const [stdTokens, setStdTokens] = useState(0);
  const [stdTurns, setStdTurns] = useState(0);
  const [stdTools, setStdTools] = useState(0);
  const [stdSteps, setStdSteps] = useState<LiveStep[]>([]);
  const [stdError, setStdError] = useState<string | null>(null);

  // Live PTC arm state
  const [ptcRunning, setPtcRunning] = useState(false);
  const [ptcElapsedSec, setPtcElapsedSec] = useState(0);
  const [ptcTokens, setPtcTokens] = useState(0);
  const [ptcTurns, setPtcTurns] = useState(0);
  const [ptcTools, setPtcTools] = useState(0);
  const [ptcCode, setPtcCode] = useState<string>("");
  const [ptcStdout, setPtcStdout] = useState<string>("");
  const [ptcSandboxMs, setPtcSandboxMs] = useState<number>(0);
  const [ptcSandboxState, setPtcSandboxState] = useState<"idle" | "running" | "done" | "error">("idle");
  const [ptcAccuracy, setPtcAccuracy] = useState<AccuracyInfo | null>(null);

  // Compact live event log
  const [eventLogs, setEventLogs] = useState<LiveEventLog[]>([]);
  const logContainerRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const stdStartRef = useRef<number | null>(null);
  const ptcStartRef = useRef<number | null>(null);
  const eventSeqRef = useRef(0);

  const pushLog = useCallback((eventType: string, arm: string, summary: string) => {
    eventSeqRef.current += 1;
    const now = new Date();
    const ts = now.toTimeString().slice(0, 8);
    setEventLogs((prev) =>
      [...prev, { id: `evt-${eventSeqRef.current}`, event_type: eventType, arm, summary, ts }].slice(-60)
    );
  }, []);

  useEffect(() => {
    if (logContainerRef.current) {
      logContainerRef.current.scrollTop = logContainerRef.current.scrollHeight;
    }
  }, [eventLogs]);

  // Smooth 50ms ticking stopwatches for both cards
  useEffect(() => {
    if (!stdRunning && !ptcRunning) return;
    const id = setInterval(() => {
      const now = performance.now();
      if (stdRunning && stdStartRef.current !== null) {
        setStdElapsedSec((now - stdStartRef.current) / 1000);
      }
      if (ptcRunning && ptcStartRef.current !== null) {
        setPtcElapsedSec((now - ptcStartRef.current) / 1000);
      }
    }, 50);
    return () => clearInterval(id);
  }, [stdRunning, ptcRunning]);

  const loadHealth = useCallback(async () => {
    try {
      const res = await fetch(`${API_URL}/health`);
      if (res.ok) setHealth(await res.json());
    } catch {
      setHealth(null);
    }
  }, []);

  const handleWsEvent = useCallback(
    (msg: Record<string, unknown>) => {
      const et = String(msg.event_type || "");
      if (et === "ping") return;

      if (et === "snapshot") {
        if (msg.latest_benchmark) {
          const snap = msg.latest_benchmark as BenchmarkReport;
          setReport(snap);
          setRaceStarted(true);
          setStdElapsedSec(snap.standard.wall_clock_sec);
          setStdTokens(snap.standard.total_tokens);
          setStdTurns(snap.standard.llm_turns);
          setStdTools(snap.standard.tool_calls_count);
          setStdError(snap.standard.error || null);
          setPtcElapsedSec(snap.ptc.wall_clock_sec);
          setPtcTokens(snap.ptc.total_tokens);
          setPtcTurns(snap.ptc.llm_turns);
          setPtcTools(snap.ptc.tool_calls_count);
          setPtcCode(snap.ptc.generated_code || "");
          setPtcStdout(snap.ptc.sandbox_stdout || "");
          setPtcSandboxMs(snap.ptc.sandbox_duration_ms || 0);
          setPtcAccuracy(snap.ptc.accuracy || null);
          setPtcSandboxState(snap.ptc.sandbox_duration_ms ? "done" : "idle");
        }
        return;
      }

      if (et === "bench_start") {
        setRaceStarted(true);
        setStdRunning(true);
        stdStartRef.current = performance.now();
        pushLog(et, "system", `${String(msg.model)} · ${String(msg.scenario)} (${String(msg.upstream_source)})`);
        return;
      }

      if (et === "turn_progress") {
        const arm = String(msg.arm || "");
        const turn = Number(msg.turn || 0);
        const runTok = Number(msg.running_tokens || 0);
        const durMs = Number(msg.duration_ms || 0);
        const kind = String(msg.kind || "turn");
        if (arm === "standard") {
          setStdTurns(turn);
          setStdTokens(runTok);
          const toolsCalled = Array.isArray(msg.tools_called) ? (msg.tools_called as string[]) : [];
          setStdSteps((prev) => [
            ...prev,
            {
              id: `std-t-${turn}-${prev.length}`,
              kind: "turn",
              label: toolsCalled.length ? `Turn ${turn}: call ${toolsCalled.join(", ")}` : `Turn ${turn}: final answer`,
              tokens: runTok,
              ms: durMs,
            },
          ]);
          pushLog(et, "standard", `T${turn} ${kind} · ${runTok.toLocaleString()} tok · ${durMs.toFixed(0)}ms`);
        } else if (arm === "ptc") {
          if (!ptcStartRef.current) {
            ptcStartRef.current = performance.now();
            setPtcRunning(true);
          }
          setPtcTurns(turn);
          setPtcTokens(runTok);
          if (typeof msg.generated_code === "string" && msg.generated_code) {
            setPtcCode(msg.generated_code);
          }
          pushLog(et, "ptc", `T${turn} ${kind} · ${runTok.toLocaleString()} tok · ${durMs.toFixed(0)}ms`);
        }
        return;
      }

      if (et === "tool_call") {
        const arm = String(msg.arm || "");
        const name = String(msg.tool_name || "tool");
        const kb = Number(msg.raw_kb || 0);
        const idx = Number(msg.call_index || 0);
        if (arm === "standard") {
          setStdTools(idx);
          setStdSteps((prev) => [
            ...prev,
            {
              id: `std-tool-${idx}-${prev.length}`,
              kind: "tool",
              label: `← ${name}() returned noisy JSON`,
              badge: `+${kb.toFixed(1)} KB`,
            },
          ]);
        } else if (arm === "ptc") {
          setPtcTools(idx);
        }
        pushLog(et, arm, `${name}() (+${kb.toFixed(1)} KB raw)`);
        return;
      }

      if (et === "sandbox_start") {
        if (!ptcStartRef.current) {
          ptcStartRef.current = performance.now();
          setPtcRunning(true);
        }
        setPtcSandboxState("running");
        if (typeof msg.code === "string" && msg.code) setPtcCode(msg.code);
        pushLog(et, "ptc", "Docker sandbox launched (--network=none --read-only)");
        return;
      }

      if (et === "sandbox_done") {
        const ok = Boolean(msg.ok);
        const durMs = Number(msg.duration_ms || 0);
        const calls = Number(msg.tool_calls_count || 0);
        setPtcSandboxState(ok ? "done" : "error");
        setPtcSandboxMs(durMs);
        setPtcTools(calls);
        if (typeof msg.code === "string" && msg.code) setPtcCode(msg.code);
        if (typeof msg.stdout === "string") setPtcStdout(msg.stdout);
        pushLog(
          et,
          "ptc",
          `${ok ? "OK" : "ERROR"} · ${durMs.toFixed(1)}ms · ${calls} tools${msg.self_healed ? " (self-healed)" : ""}`
        );
        return;
      }

      if (et === "arm_complete") {
        const arm = String(msg.arm || "");
        if (arm === "standard") {
          setStdRunning(false);
          setStdElapsedSec(Number(msg.wall_clock_sec || 0));
          setStdTurns(Number(msg.llm_turns || 0));
          setStdTokens(Number(msg.total_tokens || 0));
          setStdTools(Number(msg.tool_calls_count || 0));
          if (msg.error) {
            setStdError(String(msg.error));
            setStdSteps((prev) => [
              ...prev,
              { id: "std-err", kind: "error", label: String(msg.error) },
            ]);
          }
          // Immediately start PTC stopwatch
          ptcStartRef.current = performance.now();
          setPtcRunning(true);
          pushLog(
            et,
            "standard",
            msg.error
              ? `${String(msg.error)} (${Number(msg.wall_clock_sec || 0).toFixed(2)}s)`
              : `Done in ${Number(msg.wall_clock_sec || 0).toFixed(2)}s · ${Number(msg.total_tokens || 0).toLocaleString()} tok`
          );
        } else if (arm === "ptc") {
          setPtcRunning(false);
          setPtcElapsedSec(Number(msg.wall_clock_sec || 0));
          setPtcTurns(Number(msg.llm_turns || 0));
          setPtcTokens(Number(msg.total_tokens || 0));
          setPtcTools(Number(msg.tool_calls_count || 0));
          if (msg.sandbox_duration_ms) setPtcSandboxMs(Number(msg.sandbox_duration_ms));
          if (typeof msg.sandbox_stdout === "string") setPtcStdout(msg.sandbox_stdout);
          if (typeof msg.generated_code === "string") setPtcCode(msg.generated_code);
          if (msg.accuracy) setPtcAccuracy(msg.accuracy as AccuracyInfo);
          pushLog(
            et,
            "ptc",
            `Done in ${Number(msg.wall_clock_sec || 0).toFixed(2)}s · ${Number(msg.total_tokens || 0).toLocaleString()} tok`
          );
        }
        return;
      }

      if (et === "bench_complete") {
        const rep = msg as unknown as BenchmarkReport;
        setReport(rep);
        setStdRunning(false);
        setPtcRunning(false);
        setRunning(false);
        pushLog(
          et,
          "system",
          rep.comparison.speedup_x
            ? `Complete · ${rep.comparison.speedup_x}x faster · ${rep.comparison.token_reduction_pct}% fewer tokens`
            : "Complete"
        );
        return;
      }

      if (et === "bench_error") {
        const errMsg = String(msg.error || "Benchmark failed");
        setError(errMsg);
        setStdRunning(false);
        setPtcRunning(false);
        setRunning(false);
        pushLog(et, "system", errMsg);
      }
    },
    [pushLog]
  );

  useEffect(() => {
    loadHealth();
    let active = true;

    const connect = () => {
      try {
        const ws = new WebSocket(WS_URL);
        wsRef.current = ws;
        ws.onopen = () => {
          if (active) setWsConnected(true);
        };
        ws.onclose = () => {
          if (!active) return;
          setWsConnected(false);
          setTimeout(connect, 2500);
        };
        ws.onerror = () => {
          if (active) setWsConnected(false);
        };
        ws.onmessage = (evt) => {
          try {
            handleWsEvent(JSON.parse(evt.data));
          } catch {
            // ignore malformed event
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
  }, [handleWsEvent, loadHealth]);

  const runBenchmark = async () => {
    const preset = PRESETS.find((p) => p.id === presetId) || PRESETS[0];
    setError(null);
    setReport(null);
    setRaceStarted(true);
    setRunning(true);

    // Reset both live race cards
    stdStartRef.current = performance.now();
    ptcStartRef.current = null;
    setStdRunning(true);
    setStdElapsedSec(0);
    setStdTokens(0);
    setStdTurns(0);
    setStdTools(0);
    setStdSteps([]);
    setStdError(null);

    setPtcRunning(false);
    setPtcElapsedSec(0);
    setPtcTokens(0);
    setPtcTurns(0);
    setPtcTools(0);
    setPtcCode("");
    setPtcStdout("");
    setPtcSandboxMs(0);
    setPtcSandboxState("idle");
    setPtcAccuracy(null);
    setEventLogs([]);

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 180_000);

    try {
      const res = await fetch(`${API_URL}/api/benchmark/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          mode: preset.mode,
          scenario: preset.scenario,
          model: preset.model,
          num_ctx: preset.num_ctx ?? 8192,
        }),
      });
      if (!res.ok) {
        let detail = `HTTP ${res.status}`;
        try {
          const j = await res.json();
          detail = j.detail || detail;
        } catch {
          const t = await res.text();
          if (t) detail = t;
        }
        throw new Error(detail);
      }
      const data: BenchmarkReport = await res.json();
      setReport(data);
      setStdElapsedSec(data.standard.wall_clock_sec);
      setStdTokens(data.standard.total_tokens);
      setStdTurns(data.standard.llm_turns);
      setStdTools(data.standard.tool_calls_count);
      setStdError(data.standard.error || null);
      setPtcElapsedSec(data.ptc.wall_clock_sec);
      setPtcTokens(data.ptc.total_tokens);
      setPtcTurns(data.ptc.llm_turns);
      setPtcTools(data.ptc.tool_calls_count);
      setPtcCode(data.ptc.generated_code || "");
      setPtcStdout(data.ptc.sandbox_stdout || "");
      setPtcSandboxMs(data.ptc.sandbox_duration_ms || 0);
      setPtcAccuracy(data.ptc.accuracy || null);
      setPtcSandboxState(data.ptc.sandbox_duration_ms ? "done" : "idle");
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.name === "AbortError"
            ? "Benchmark request timed out after 180s"
            : err.message
          : "Failed to run benchmark";
      setError(msg);
      pushLog("bench_error", "system", msg);
    } finally {
      clearTimeout(timer);
      setStdRunning(false);
      setPtcRunning(false);
      setRunning(false);
    }
  };

  const maxTokenBar = Math.max(stdTokens, ptcTokens, 55000);
  const stdTokenPct = stdTokens > 0 ? Math.min(100, (stdTokens / maxTokenBar) * 100) : 0;
  const ptcTokenPct = ptcTokens > 0 ? Math.min(100, Math.max(3, (ptcTokens / maxTokenBar) * 100)) : 0;

  return (
    <main className="mx-auto max-w-7xl px-5 py-7 sm:px-6 lg:px-8">
      {/* Header */}
      <header className="mb-6 flex flex-col gap-4 border-b border-slate-700/80 pb-5 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-500/20 ring-1 ring-emerald-400/50">
              <Zap className="h-5 w-5 text-emerald-300" />
            </div>
            <div>
              <div className="flex items-center gap-2.5">
                <h1 className="text-2xl font-bold tracking-tight text-white">LocalPTC</h1>
                <span className="rounded-full bg-slate-800 px-2.5 py-0.5 font-mono text-xs font-medium text-slate-200 ring-1 ring-slate-700">
                  Live Race
                </span>
              </div>
              <p className="text-sm text-slate-300">
                Standard Sequential Tool Loop vs. Sandboxed Python Programmatic Tool Calling
              </p>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <span className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200">
            <span
              className={`h-2 w-2 rounded-full ${wsConnected ? "bg-emerald-400 animate-pulse" : "bg-rose-400"}`}
            />
            {wsConnected ? "WS Live" : "WS Reconnecting"}
          </span>
          <span className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200">
            <ShieldCheck
              className={`h-4 w-4 ${
                health?.sandbox?.docker_available && health?.sandbox?.image_present
                  ? "text-emerald-400"
                  : "text-amber-400"
              }`}
            />
            {health?.sandbox?.docker_available && health?.sandbox?.image_present
              ? "Docker Ready"
              : "Sandbox Offline"}
          </span>
          <select
            value={presetId}
            onChange={(e) => setPresetId(e.target.value as PresetId)}
            disabled={running}
            className="rounded-lg border border-slate-600 bg-slate-900 px-3 py-2 text-sm font-medium text-white focus:border-emerald-400 focus:outline-none disabled:opacity-60"
          >
            {PRESETS.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>
          <button
            onClick={runBenchmark}
            disabled={running}
            className="inline-flex items-center gap-2 rounded-lg bg-emerald-400 px-5 py-2 text-sm font-bold text-slate-950 shadow-lg shadow-emerald-500/20 transition hover:bg-emerald-300 disabled:cursor-not-allowed disabled:opacity-60"
          >
            <Play className="h-4 w-4 fill-current" />
            {running ? "Racing…" : "Run Benchmark"}
          </button>
        </div>
      </header>

      {/* Visible Error Banner */}
      {error && (
        <div className="mb-6 flex items-start gap-3 rounded-xl border border-rose-500/60 bg-rose-950/70 px-4 py-3.5 text-sm font-medium text-rose-100 shadow-lg">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
          <div className="flex-1">
            <div className="font-semibold text-rose-200">Benchmark Error</div>
            <div className="mt-0.5 font-mono text-xs text-rose-100/90">{error}</div>
          </div>
          <button
            onClick={() => setError(null)}
            className="text-xs font-semibold text-rose-200 underline hover:text-white"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Top 4 KPI Summary Cards */}
      <section className="mb-6 grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-700/80 bg-slate-900/90 p-5">
          <div className="flex items-center gap-1.5 text-sm font-medium text-slate-300">
            <Zap className="h-4 w-4 text-emerald-400" />
            Speedup
          </div>
          <div className="mt-2 font-mono text-3xl font-extrabold text-emerald-300">
            {report
              ? report.comparison.speedup_x !== null
                ? `${report.comparison.speedup_x}×`
                : "HTTP Err"
              : running
                ? "…"
                : "—"}
          </div>
          <div className="mt-1 text-xs text-slate-300">
            {report ? `${report.standard.wall_clock_sec}s → ${report.ptc.wall_clock_sec}s` : "Wall-clock comparison"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-700/80 bg-slate-900/90 p-5">
          <div className="flex items-center gap-1.5 text-sm font-medium text-slate-300">
            <Sparkles className="h-4 w-4 text-sky-400" />
            Token Reduction
          </div>
          <div className="mt-2 font-mono text-3xl font-extrabold text-sky-300">
            {report
              ? report.comparison.token_reduction_pct !== null
                ? `${report.comparison.token_reduction_pct}%`
                : "N/A"
              : running
                ? "…"
                : "—"}
          </div>
          <div className="mt-1 text-xs text-slate-300">
            {report
              ? `${report.standard.total_tokens.toLocaleString()} → ${report.ptc.total_tokens.toLocaleString()} tok`
              : "Context bloat eliminated"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-700/80 bg-slate-900/90 p-5">
          <div className="flex items-center gap-1.5 text-sm font-medium text-slate-300">
            <Cpu className="h-4 w-4 text-violet-400" />
            LLM Turns Saved
          </div>
          <div className="mt-2 font-mono text-3xl font-extrabold text-white">
            {report
              ? report.comparison.turns_saved !== null
                ? report.comparison.turns_saved
                : "—"
              : running
                ? "…"
                : "—"}
          </div>
          <div className="mt-1 text-xs text-slate-300">
            {report ? `${report.standard.llm_turns} → ${report.ptc.llm_turns} round-trips` : "Sequential vs. batched"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-700/80 bg-slate-900/90 p-5">
          <div className="flex items-center gap-1.5 text-sm font-medium text-slate-300">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            PTC Accuracy
          </div>
          <div className="mt-2 flex items-center gap-2">
            {ptcAccuracy ? (
              ptcAccuracy.passed ? (
                <>
                  <CheckCircle2 className="h-7 w-7 text-emerald-400" />
                  <span className="font-mono text-3xl font-extrabold text-emerald-300">
                    {ptcAccuracy.score}/{ptcAccuracy.total}
                  </span>
                </>
              ) : (
                <>
                  <XCircle className="h-7 w-7 text-rose-400" />
                  <span className="font-mono text-3xl font-extrabold text-rose-300">
                    {ptcAccuracy.score}/{ptcAccuracy.total}
                  </span>
                </>
              )
            ) : (
              <span className="font-mono text-3xl font-extrabold text-slate-400">
                {running ? "…" : "—"}
              </span>
            )}
          </div>
          <div className="mt-1 text-xs text-slate-300">
            {ptcAccuracy
              ? ptcAccuracy.passed
                ? "PASS — exact ground truth"
                : "FAIL — missing/N/A value"
              : "Ground-truth verification"}
          </div>
        </div>
      </section>

      {/* Always-Visible Split-Screen Race Layout */}
      <section className="mb-6 grid gap-5 lg:grid-cols-2">
        {/* LEFT CARD: Standard Sequential Tool Loop (Amber/Red Accent) */}
        <div className="flex flex-col rounded-2xl border-2 border-amber-500/40 bg-slate-900/95 shadow-xl">
          <div className="flex items-center justify-between border-b border-amber-500/25 bg-amber-950/25 px-5 py-4">
            <div>
              <h2 className="text-base font-bold text-amber-200">Standard Sequential Loop</h2>
              <p className="text-xs font-medium text-slate-200">
                {stdTurns} turns · {stdTools} raw tool calls · noisy JSON re-sent every turn
              </p>
            </div>
            <div className="flex items-center gap-2 rounded-lg bg-amber-500/20 px-3 py-1.5 font-mono text-base font-bold text-amber-200 ring-1 ring-amber-400/40">
              <Timer className={`h-4 w-4 ${stdRunning ? "animate-spin" : ""}`} />
              {stdElapsedSec.toFixed(2)}s
            </div>
          </div>

          <div className="flex-1 space-y-4 p-5">
            {/* Live Token Bloat Bar */}
            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs font-semibold">
                <span className="text-slate-200">Cumulative Context Bloat</span>
                <span className="font-mono text-amber-200">{stdTokens.toLocaleString()} tokens</span>
              </div>
              <div className="h-4 w-full overflow-hidden rounded-full bg-slate-800 ring-1 ring-slate-700">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-amber-500 via-orange-500 to-rose-500 transition-all duration-300"
                  style={{ width: `${stdTokenPct}%` }}
                />
              </div>
            </div>

            {stdError && (
              <div className="rounded-lg border border-rose-500/50 bg-rose-950/60 px-3.5 py-2.5 font-mono text-xs font-semibold text-rose-200">
                {stdError}
              </div>
            )}

            {/* Live Step Feed */}
            <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
              {stdSteps.length === 0 ? (
                <div className="rounded-xl border border-dashed border-slate-700 bg-slate-950/50 px-4 py-8 text-center text-sm text-slate-300">
                  {raceStarted ? "Waiting for Standard Loop turn 1…" : "Click Run Benchmark to start the race"}
                </div>
              ) : (
                stdSteps.map((step) => (
                  <div
                    key={step.id}
                    className={`flex items-center justify-between rounded-lg border px-3.5 py-2.5 text-sm ${
                      step.kind === "error"
                        ? "border-rose-500/50 bg-rose-950/50 text-rose-100"
                        : step.kind === "tool"
                          ? "border-amber-500/30 bg-amber-950/20 text-amber-100"
                          : "border-slate-700/80 bg-slate-950/70 text-slate-100"
                    }`}
                  >
                    <span className="truncate font-mono text-xs font-medium">{step.label}</span>
                    <div className="ml-3 flex shrink-0 items-center gap-2 font-mono text-xs">
                      {step.badge && (
                        <span className="rounded bg-rose-500/25 px-2 py-0.5 font-bold text-rose-200 ring-1 ring-rose-400/40">
                          {step.badge}
                        </span>
                      )}
                      {step.tokens !== undefined && (
                        <span className="text-amber-200">{step.tokens.toLocaleString()} tok</span>
                      )}
                      {step.ms !== undefined && (
                        <span className="text-slate-300">{step.ms.toFixed(0)}ms</span>
                      )}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>

        {/* RIGHT CARD: LocalPTC (Emerald Accent) */}
        <div className="flex flex-col rounded-2xl border-2 border-emerald-500/45 bg-slate-900/95 shadow-xl">
          <div className="flex items-center justify-between border-b border-emerald-500/25 bg-emerald-950/25 px-5 py-4">
            <div>
              <h2 className="text-base font-bold text-emerald-300">LocalPTC (Sandboxed Python)</h2>
              <p className="text-xs font-medium text-slate-200">
                {ptcTurns} turns · {ptcTokens.toLocaleString()} tokens total · concise stdout only
              </p>
            </div>
            <div className="flex items-center gap-2 rounded-lg bg-emerald-500/20 px-3 py-1.5 font-mono text-base font-bold text-emerald-200 ring-1 ring-emerald-400/40">
              <Timer className={`h-4 w-4 ${ptcRunning ? "animate-spin" : ""}`} />
              {ptcElapsedSec.toFixed(2)}s
            </div>
          </div>

          <div className="flex-1 space-y-4 p-5">
            {/* Hardened Sandbox Badge + Token Bar */}
            <div>
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-xs font-semibold">
                <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/15 px-2.5 py-1 font-mono text-xs text-emerald-200 ring-1 ring-emerald-400/40">
                  <ShieldCheck className="h-3.5 w-3.5" />
                  --network=none · read-only · {ptcSandboxMs > 0 ? `${ptcSandboxMs.toFixed(0)}ms` : ptcSandboxState} · {ptcTools}/{ptcTools || "?"} tools
                </span>
                {ptcAccuracy && (
                  <span
                    className={`rounded-full px-2.5 py-1 font-mono text-xs font-bold ring-1 ${
                      ptcAccuracy.passed
                        ? "bg-emerald-500/25 text-emerald-100 ring-emerald-400/50"
                        : "bg-rose-500/25 text-rose-100 ring-rose-400/50"
                    }`}
                  >
                    Accuracy: {ptcAccuracy.score}/{ptcAccuracy.total}{" "}
                    {ptcAccuracy.passed ? "PASS" : "FAIL"}
                  </span>
                )}
              </div>
              <div className="h-4 w-full overflow-hidden rounded-full bg-slate-800 ring-1 ring-slate-700">
                <div
                  className="h-full rounded-full bg-emerald-400 transition-all duration-300"
                  style={{ width: `${ptcTokenPct}%` }}
                />
              </div>
            </div>

            {/* Generated Python Script */}
            <div>
              <div className="mb-1.5 flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-200">
                <Terminal className="h-4 w-4 text-emerald-400" />
                Generated Python Orchestration Script
              </div>
              <pre className="max-h-44 overflow-auto rounded-xl border border-slate-700 bg-slate-950 p-3.5 font-mono text-xs leading-relaxed text-emerald-200">
                {ptcCode ||
                  (ptcRunning
                    ? "# Waiting for Turn 1 Python script…"
                    : "# Script appears here live on Turn 1")}
              </pre>
            </div>

            {/* Distilled stdout */}
            <div>
              <div className="mb-1.5 flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-200">
                <Activity className="h-4 w-4 text-sky-400" />
                Distilled Sandbox stdout
              </div>
              <pre className="max-h-32 overflow-auto rounded-xl border border-slate-700 bg-slate-950 p-3.5 font-mono text-xs leading-relaxed text-sky-200">
                {ptcStdout ||
                  (ptcSandboxState === "running"
                    ? "Running inside isolated container…"
                    : "(waiting for sandbox output)")}
              </pre>
            </div>
          </div>
        </div>
      </section>

      {/* Compact Auto-Scrolling Live /ws/traces Log */}
      <section className="rounded-xl border border-slate-700/80 bg-slate-900/90 p-4">
        <div className="mb-2.5 flex items-center justify-between">
          <h3 className="text-sm font-bold text-white">Live Event Stream (`/ws/traces`)</h3>
          <span className="font-mono text-xs text-slate-300">{eventLogs.length} events</span>
        </div>
        <div
          ref={logContainerRef}
          className="max-h-44 space-y-1.5 overflow-y-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs"
        >
          {eventLogs.length === 0 ? (
            <div className="text-slate-300">Ready. Live WebSocket events stream here during each run.</div>
          ) : (
            eventLogs.map((evt) => (
              <div key={evt.id} className="flex items-center gap-2.5 text-slate-200">
                <span className="shrink-0 text-slate-400">{evt.ts}</span>
                <span
                  className={`shrink-0 rounded px-2 py-0.5 text-[11px] font-bold ring-1 ${badgeClass(evt.event_type)}`}
                >
                  {evt.event_type}
                </span>
                <span className="shrink-0 text-[11px] uppercase text-slate-300">[{evt.arm}]</span>
                <span className="truncate text-slate-100">{evt.summary}</span>
              </div>
            ))
          )}
        </div>
      </section>
    </main>
  );
}
