"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";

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
  error?: string | null;
  error_status?: number | null;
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
  turn_timeline?: TimelineStep[];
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

interface StdRow {
  id: string;
  turn?: number;
  toolName?: string;
  label: string;
  sizeText?: string;
  tokens?: number;
  ms?: number;
  isError?: boolean;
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

function buildRowsFromArm(arm: ArmMetrics): StdRow[] {
  const timeline = arm.turn_timeline || [];
  if (timeline.length > 0) {
    const avgKb =
      arm.tool_calls_count > 0 && arm.raw_tool_bytes > 0
        ? (arm.raw_tool_bytes / arm.tool_calls_count / 1024).toFixed(1)
        : null;
    const rows: StdRow[] = timeline.map((step, idx) => {
      const tools = step.tools_called || [];
      const isFinal = tools.length === 0;
      const toolText = isFinal ? "final answer" : tools.join(", ");
      const sizeText = !isFinal && avgKb ? `+${avgKb} KB raw JSON` : undefined;
      return {
        id: `syn-${step.turn}-${idx}`,
        turn: step.turn,
        toolName: isFinal ? undefined : tools[0],
        label: `Turn ${step.turn} · ${toolText}`,
        sizeText,
        tokens: step.input_tokens + step.output_tokens,
        ms: step.duration_ms,
      };
    });
    if (arm.error) {
      rows.push({
        id: "syn-err",
        label: arm.error,
        isError: true,
      });
    }
    return rows;
  }

  if (arm.error) {
    return [{ id: "syn-err-only", label: arm.error, isError: true }];
  }

  if (arm.llm_turns > 0 || arm.tool_calls_count > 0) {
    const totalKb = arm.raw_tool_bytes > 0 ? ` · ${(arm.raw_tool_bytes / 1024).toFixed(1)} KB raw JSON` : "";
    return [
      {
        id: "syn-summary",
        label: `${arm.llm_turns} round-trips · ${arm.tool_calls_count} tool calls${totalKb}`,
        tokens: arm.total_tokens,
        ms: arm.duration_ms,
      },
    ];
  }

  return [];
}

function inferPresetLabel(rep: BenchmarkReport): string {
  if (!rep.is_live_ollama && rep.scenario === "chained") {
    return "Mock 7B Chained (Fast Demo)";
  }
  if (rep.is_live_ollama && rep.model) {
    return `Ollama: ${rep.model} (${rep.scenario === "parallel" ? "Parallel" : "Chained"})`;
  }
  return rep.upstream_source || rep.model;
}

function formatStdoutDisplay(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return "";
  if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
    try {
      return JSON.stringify(JSON.parse(trimmed), null, 2);
    } catch {
      return raw;
    }
  }
  return raw;
}

export default function DashboardPage() {
  const [presetId, setPresetId] = useState<PresetId>("mock_chained");
  const [running, setRunning] = useState(false);
  const [raceStarted, setRaceStarted] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [showingLabel, setShowingLabel] = useState<string | null>(null);

  // Standard arm state
  const [stdRunning, setStdRunning] = useState(false);
  const [stdLoadingModel, setStdLoadingModel] = useState(false);
  const [stdElapsedSec, setStdElapsedSec] = useState(0);
  const [stdTokens, setStdTokens] = useState(0);
  const [stdTurns, setStdTurns] = useState(0);
  const [stdTools, setStdTools] = useState(0);
  const [stdRows, setStdRows] = useState<StdRow[]>([]);
  const [stdError, setStdError] = useState<string | null>(null);
  const [stdAccuracy, setStdAccuracy] = useState<AccuracyInfo | null>(null);

  // LocalPTC arm state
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

  // Footer trace drawer
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [eventLogs, setEventLogs] = useState<LiveEventLog[]>([]);
  const drawerScrollRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const stdStartRef = useRef<number | null>(null);
  const ptcStartRef = useRef<number | null>(null);
  const eventSeqRef = useRef(0);
  const stdRowsRef = useRef<StdRow[]>([]);

  useEffect(() => {
    stdRowsRef.current = stdRows;
  }, [stdRows]);

  const clearDisplay = useCallback(() => {
    setError(null);
    setReport(null);
    setRaceStarted(false);
    setShowingLabel(null);
    setStdRunning(false);
    setStdLoadingModel(false);
    setStdElapsedSec(0);
    setStdTokens(0);
    setStdTurns(0);
    setStdTools(0);
    setStdRows([]);
    setStdError(null);
    setStdAccuracy(null);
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
    stdStartRef.current = null;
    ptcStartRef.current = null;
  }, []);

  const hydrateFromReport = useCallback((rep: BenchmarkReport) => {
    setReport(rep);
    setRaceStarted(true);
    setShowingLabel(inferPresetLabel(rep));
    setStdLoadingModel(false);
    setStdElapsedSec(rep.standard.wall_clock_sec);
    setStdTokens(rep.standard.total_tokens);
    setStdTurns(rep.standard.llm_turns);
    setStdTools(rep.standard.tool_calls_count);
    setStdError(rep.standard.error || null);
    setStdAccuracy(rep.standard.accuracy || null);
    setStdRows((prev) => {
      if (prev.length > 0 && !prev.every((r) => r.id.startsWith("syn-"))) {
        return prev;
      }
      return buildRowsFromArm(rep.standard);
    });
    setPtcElapsedSec(rep.ptc.wall_clock_sec);
    setPtcTokens(rep.ptc.total_tokens);
    setPtcTurns(rep.ptc.llm_turns);
    setPtcTools(rep.ptc.tool_calls_count);
    setPtcCode(rep.ptc.generated_code || "");
    setPtcStdout(rep.ptc.sandbox_stdout || "");
    setPtcSandboxMs(rep.ptc.sandbox_duration_ms || 0);
    setPtcAccuracy(rep.ptc.accuracy || null);
    setPtcSandboxState(rep.ptc.sandbox_duration_ms ? "done" : "idle");
  }, []);

  const pushLog = useCallback((eventType: string, arm: string, summary: string) => {
    eventSeqRef.current += 1;
    const ts = new Date().toTimeString().slice(0, 8);
    setEventLogs((prev) =>
      [...prev, { id: `evt-${eventSeqRef.current}`, event_type: eventType, arm, summary, ts }].slice(-80)
    );
  }, []);

  useEffect(() => {
    if (drawerOpen && drawerScrollRef.current) {
      drawerScrollRef.current.scrollTop = drawerScrollRef.current.scrollHeight;
    }
  }, [eventLogs, drawerOpen]);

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
          hydrateFromReport(msg.latest_benchmark as BenchmarkReport);
        }
        return;
      }

      if (et === "bench_start") {
        setRaceStarted(true);
        setStdLoadingModel(false);
        stdStartRef.current = performance.now();
        setStdElapsedSec(0);
        setStdRunning(true);
        pushLog(et, "sys", `${String(msg.model)} · ${String(msg.scenario)}`);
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
          const label =
            toolsCalled.length > 0
              ? `Turn ${turn} · ${toolsCalled.join(", ")}`
              : `Turn ${turn} · final answer`;
          setStdRows((prev) => [
            ...prev,
            {
              id: `std-t-${turn}-${prev.length}`,
              turn,
              toolName: toolsCalled[0],
              label,
              tokens: runTok,
              ms: durMs,
            },
          ]);
          pushLog(et, "std", `Turn ${turn} ${kind} · ${runTok.toLocaleString()} tok · ${durMs.toFixed(0)}ms`);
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
          pushLog(et, "ptc", `Turn ${turn} ${kind} · ${runTok.toLocaleString()} tok · ${durMs.toFixed(0)}ms`);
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
          // Attach raw JSON byte size onto the matching turn row if present, else append
          setStdRows((prev) => {
            for (let i = prev.length - 1; i >= 0; i--) {
              if (prev[i].toolName === name && !prev[i].sizeText) {
                const updated = [...prev];
                updated[i] = { ...updated[i], sizeText: `+${kb.toFixed(1)} KB raw JSON` };
                return updated;
              }
            }
            return [
              ...prev,
              {
                id: `std-tool-${idx}-${prev.length}`,
                toolName: name,
                label: `Tool ${idx} · ${name}`,
                sizeText: `+${kb.toFixed(1)} KB raw JSON`,
              },
            ];
          });
        } else if (arm === "ptc") {
          setPtcTools(idx);
        }
        pushLog(et, arm === "standard" ? "std" : "ptc", `${name}() (+${kb.toFixed(1)} KB)`);
        return;
      }

      if (et === "sandbox_start") {
        if (!ptcStartRef.current) {
          ptcStartRef.current = performance.now();
          setPtcRunning(true);
        }
        setPtcSandboxState("running");
        if (typeof msg.code === "string" && msg.code) setPtcCode(msg.code);
        pushLog(et, "ptc", "sandbox started (--network=none --read-only)");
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
        pushLog(et, "ptc", `sandbox ${ok ? "done" : "error"} · ${durMs.toFixed(0)}ms · ${calls} tools`);
        return;
      }

      if (et === "arm_complete") {
        const arm = String(msg.arm || "");
        if (arm === "standard") {
          setStdRunning(false);
          setStdLoadingModel(false);
          setStdElapsedSec(Number(msg.wall_clock_sec || 0));
          setStdTurns(Number(msg.llm_turns || 0));
          setStdTokens(Number(msg.total_tokens || 0));
          setStdTools(Number(msg.tool_calls_count || 0));
          if (msg.accuracy) setStdAccuracy(msg.accuracy as AccuracyInfo);
          const errStr = msg.error ? String(msg.error) : null;
          if (errStr) setStdError(errStr);

          // Never leave the left column stuck on "Waiting..."
          if (stdRowsRef.current.length === 0) {
            const rawBytes = Number(msg.raw_tool_bytes || 0);
            const kbText = rawBytes > 0 ? ` · ${(rawBytes / 1024).toFixed(1)} KB raw JSON` : "";
            if (errStr) {
              setStdRows([{ id: "syn-arm-err", label: errStr, isError: true }]);
            } else {
              setStdRows([
                {
                  id: "syn-arm-done",
                  label: `${Number(msg.llm_turns || 0)} round-trips · ${Number(msg.tool_calls_count || 0)} tool calls${kbText}`,
                  tokens: Number(msg.total_tokens || 0),
                  ms: Number(msg.wall_clock_sec || 0) * 1000,
                },
              ]);
            }
          } else if (errStr) {
            setStdRows((prev) => [...prev, { id: "syn-arm-err", label: errStr, isError: true }]);
          }

          ptcStartRef.current = performance.now();
          setPtcRunning(true);
          pushLog(
            et,
            "std",
            errStr
              ? `${errStr} (${Number(msg.wall_clock_sec || 0).toFixed(2)}s)`
              : `complete · ${Number(msg.wall_clock_sec || 0).toFixed(2)}s · ${Number(msg.total_tokens || 0).toLocaleString()} tok`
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
            `complete · ${Number(msg.wall_clock_sec || 0).toFixed(2)}s · ${Number(msg.total_tokens || 0).toLocaleString()} tok`
          );
        }
        return;
      }

      if (et === "bench_complete") {
        const rep = msg as unknown as BenchmarkReport;
        hydrateFromReport(rep);
        setStdRunning(false);
        setPtcRunning(false);
        setRunning(false);
        pushLog(
          et,
          "sys",
          rep.comparison.speedup_x !== null
            ? `done · ${rep.comparison.speedup_x}× faster · ${rep.comparison.token_reduction_pct}% tokens saved`
            : "done"
        );
        return;
      }

      if (et === "bench_error") {
        const errMsg = String(msg.error || "Benchmark failed");
        setError(errMsg);
        setStdRunning(false);
        setPtcRunning(false);
        setRunning(false);
        pushLog(et, "sys", errMsg);
      }
    },
    [hydrateFromReport, pushLog]
  );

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
          setTimeout(connect, 2500);
        };
        ws.onerror = () => active && setWsConnected(false);
        ws.onmessage = (evt) => {
          try {
            handleWsEvent(JSON.parse(evt.data));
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
  }, [handleWsEvent, loadHealth]);

  const handlePresetChange = (nextId: PresetId) => {
    setPresetId(nextId);
    // Clear stale results immediately so displayed numbers never contradict selected preset
    if (!running) {
      clearDisplay();
      setEventLogs([]);
    }
  };

  const runBenchmark = async () => {
    const preset = PRESETS.find((p) => p.id === presetId) || PRESETS[0];
    clearDisplay();
    setEventLogs([]);
    setRaceStarted(true);
    setRunning(true);
    setShowingLabel(preset.label);
    // Keep timer idle until `bench_start` arrives so model loading never causes a jump/reset
    stdStartRef.current = null;
    setStdLoadingModel(true);
    setStdRunning(false);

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
      hydrateFromReport(data);
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.name === "AbortError"
            ? "Benchmark request timed out after 180s"
            : err.message
          : "Failed to run benchmark";
      setError(msg);
      pushLog("bench_error", "sys", msg);
    } finally {
      clearTimeout(timer);
      setStdRunning(false);
      setStdLoadingModel(false);
      setPtcRunning(false);
      setRunning(false);
    }
  };

  const maxTokenBar = Math.max(stdTokens, ptcTokens, 1);
  const stdBarPct = stdTokens > 0 ? Math.max(2, (stdTokens / maxTokenBar) * 100) : 0;
  const ptcBarPct = ptcTokens > 0 ? Math.max(2, (ptcTokens / maxTokenBar) * 100) : 0;
  const dockerReady = Boolean(health?.sandbox?.docker_available && health?.sandbox?.image_present);
  const latestEvent = eventLogs[eventLogs.length - 1];

  const stdFailed = Boolean(
    report &&
      (report.standard.error ||
        (report.standard.accuracy && !report.standard.accuracy.passed))
  );
  const bothPassed = Boolean(
    report && report.standard.accuracy?.passed && report.ptc.accuracy?.passed
  );
  const stdFailedPtcPassed = Boolean(stdFailed && report?.ptc.accuracy?.passed);
  const speedupVal = report?.comparison.speedup_x ?? null;
  const tokReductionVal = report?.comparison.token_reduction_pct ?? null;
  const formattedStdout = formatStdoutDisplay(ptcStdout);

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-black text-[#EDEDED]">
      {/* 1. Compact Single-Row Header (h-14) */}
      <header className="flex h-14 shrink-0 items-center justify-between gap-4 border-b border-[#222222] bg-black px-5">
        <div className="flex min-w-0 items-baseline gap-3">
          <span className="shrink-0 text-[15px] font-semibold tracking-tight text-white">
            LocalPTC
          </span>
          <span className="hidden truncate text-xs text-[#A0A0A0] sm:inline">
            Same tools. Same model. Chat loop vs. sandboxed Python.
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-3 whitespace-nowrap">
          <span className="text-xs text-[#888888]">
            <span className="mr-1 text-[#A0A0A0]">●</span>
            {wsConnected ? "Live" : "Offline"}
            <span className="mx-1.5 text-[#444444]">/</span>
            {dockerReady ? "Docker" : "No Docker"}
          </span>

          <select
            value={presetId}
            onChange={(e) => handlePresetChange(e.target.value as PresetId)}
            disabled={running}
            className="h-8 rounded-md border border-[#262626] bg-[#0A0A0A] px-2.5 text-xs text-[#EDEDED] focus:border-[#555555] focus:outline-none disabled:opacity-50"
          >
            {PRESETS.map((p) => (
              <option key={p.id} value={p.id} className="bg-[#0A0A0A] text-[#EDEDED]">
                {p.label}
              </option>
            ))}
          </select>

          <button
            onClick={runBenchmark}
            disabled={running}
            className={`inline-flex h-8 shrink-0 items-center gap-1.5 rounded-md px-3.5 text-xs font-medium transition ${
              running
                ? "cursor-not-allowed bg-neutral-800 text-neutral-300"
                : "bg-white text-black hover:bg-neutral-200"
            }`}
          >
            {running && (
              <span className="h-3 w-3 animate-spin rounded-full border-2 border-neutral-500 border-t-neutral-200" />
            )}
            {running ? "Running…" : "Run Benchmark"}
          </button>
        </div>
      </header>

      {/* Optional inline error banner */}
      {error && (
        <div className="flex shrink-0 items-center justify-between gap-4 border-b border-[#EF4444]/40 bg-[#140808] px-5 py-2 text-xs text-[#EF4444]">
          <span className="truncate font-mono">FAIL · {error}</span>
          <button
            onClick={() => setError(null)}
            className="shrink-0 text-[#A0A0A0] underline hover:text-white"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* 2. Flat 4-Column Result Strip */}
      <section className="grid shrink-0 grid-cols-4 divide-x divide-[#222222] border-b border-[#222222] bg-[#0A0A0A]">
        <div className="px-5 py-3">
          <div className="text-[11px] font-medium text-[#666666]">Faster</div>
          <div
            className={`mt-0.5 font-mono leading-tight tabular-nums ${
              stdFailedPtcPassed
                ? "text-xl font-semibold text-[#EDEDED]"
                : bothPassed && speedupVal !== null && speedupVal >= 1.0
                  ? "text-2xl font-semibold text-[#22C55E]"
                  : "text-2xl font-semibold text-[#EDEDED]"
            }`}
          >
            {report
              ? stdFailedPtcPassed
                ? "Baseline Failed"
                : speedupVal !== null
                  ? `${speedupVal}×`
                  : "ERR"
              : "—"}
          </div>
          <div className="mt-0.5 font-mono text-[11px] text-[#666666] tabular-nums">
            {report
              ? stdFailedPtcPassed
                ? `Standard loop failed (${report.standard.accuracy?.score ?? 0}/${report.standard.accuracy?.total ?? 5})`
                : `${report.standard.wall_clock_sec.toFixed(2)}s → ${report.ptc.wall_clock_sec.toFixed(2)}s`
              : showingLabel
                ? `Showing: ${showingLabel}`
                : "wall-clock"}
          </div>
        </div>

        <div className="px-5 py-3">
          <div className="text-[11px] font-medium text-[#666666]">Tokens Saved</div>
          <div
            className={`mt-0.5 font-mono text-2xl font-semibold leading-tight tabular-nums ${
              bothPassed && tokReductionVal !== null && tokReductionVal > 0
                ? "text-[#22C55E]"
                : stdFailedPtcPassed
                  ? "text-[#A0A0A0]"
                  : "text-[#EDEDED]"
            }`}
          >
            {report
              ? stdFailedPtcPassed
                ? "—"
                : tokReductionVal !== null
                  ? tokReductionVal > 0
                    ? `-${tokReductionVal}%`
                    : `${Math.abs(tokReductionVal)}% more`
                  : "—"
              : "—"}
          </div>
          <div className="mt-0.5 font-mono text-[11px] text-[#666666] tabular-nums">
            {report
              ? stdFailedPtcPassed
                ? `Baseline aborted at ${report.standard.total_tokens.toLocaleString()} tok`
                : !report.standard.error
                  ? `${report.standard.total_tokens.toLocaleString()} → ${report.ptc.total_tokens.toLocaleString()}`
                  : `PTC used ${report.ptc.total_tokens.toLocaleString()} tok`
              : "prompt + output"}
          </div>
        </div>

        <div className="px-5 py-3">
          <div className="text-[11px] font-medium text-[#666666]">AI Round-Trips</div>
          <div className="mt-0.5 font-mono text-2xl font-semibold leading-tight text-[#EDEDED] tabular-nums">
            {report
              ? stdFailedPtcPassed
                ? `${report.standard.llm_turns} (fail) → ${report.ptc.llm_turns}`
                : report.standard.error
                  ? `— → ${report.ptc.llm_turns}`
                  : `${report.standard.llm_turns} → ${report.ptc.llm_turns}`
              : "—"}
          </div>
          <div className="mt-0.5 font-mono text-[11px] text-[#666666] tabular-nums">
            {report
              ? stdFailedPtcPassed
                ? `${report.ptc.tool_calls_count} tools executed`
                : report.comparison.turns_saved !== null
                  ? `${report.comparison.turns_saved} fewer calls`
                  : "sequential vs. batched"
              : "sequential vs. batched"}
          </div>
        </div>

        <div className="px-5 py-3">
          <div className="flex items-center justify-between text-[11px] font-medium text-[#666666]">
            <span>Answer Accuracy</span>
            {showingLabel && report && (
              <span className="truncate pl-2 text-[10px] text-[#666666]">
                {showingLabel}
              </span>
            )}
          </div>
          <div className="mt-0.5 font-mono text-2xl font-semibold leading-tight tabular-nums">
            {report && report.standard.accuracy && report.ptc.accuracy ? (
              !report.standard.accuracy.passed ? (
                <span>
                  <span className="text-[#EF4444]">
                    {report.standard.accuracy.score}/{report.standard.accuracy.total}
                  </span>
                  <span className="mx-1.5 text-[#666666]">→</span>
                  <span className={report.ptc.accuracy.passed ? "text-[#22C55E]" : "text-[#EF4444]"}>
                    {report.ptc.accuracy.score}/{report.ptc.accuracy.total}{" "}
                    {report.ptc.accuracy.passed ? "PASS" : "FAIL"}
                  </span>
                </span>
              ) : (
                <span className={report.ptc.accuracy.passed ? "text-[#22C55E]" : "text-[#EF4444]"}>
                  {report.ptc.accuracy.score}/{report.ptc.accuracy.total}{" "}
                  {report.ptc.accuracy.passed ? "PASS" : "FAIL"}
                </span>
              )
            ) : ptcAccuracy ? (
              <span className={ptcAccuracy.passed ? "text-[#22C55E]" : "text-[#EF4444]"}>
                {ptcAccuracy.score}/{ptcAccuracy.total} {ptcAccuracy.passed ? "PASS" : "FAIL"}
              </span>
            ) : (
              <span className="text-[#EDEDED]">—</span>
            )}
          </div>
          <div className="mt-0.5 text-[11px] text-[#666666]">exact match</div>
        </div>
      </section>

      {/* 3. 2-Column Side-by-Side Race (fills remaining viewport height cleanly) */}
      <main className="grid min-h-0 flex-1 grid-cols-2 gap-4 px-5 py-4">
        {/* LEFT COLUMN: Without LocalPTC */}
        <section className="flex min-h-0 flex-col overflow-hidden rounded-md border border-[#222222] bg-[#0A0A0A]">
          <div className="flex shrink-0 items-start justify-between gap-3 border-b border-[#222222] px-4 py-3">
            <div className="min-w-0">
              <h2 className="text-sm font-medium text-[#EDEDED]">Without LocalPTC</h2>
              <p className="text-xs text-[#666666]">
                Standard AI tool loop · sends raw JSON every turn
              </p>
            </div>
            <div className="flex shrink-0 items-center gap-2.5">
              {!stdRunning && !stdLoadingModel && (stdError || stdAccuracy) && (
                stdError ? (
                  <span className="rounded-sm border border-[#EF4444]/40 bg-[#140808] px-2 py-0.5 font-mono text-[11px] font-medium text-[#EF4444]">
                    {report?.standard.error_status
                      ? `HTTP ${report.standard.error_status} FAIL`
                      : "FAIL"}
                  </span>
                ) : stdAccuracy && !stdAccuracy.passed ? (
                  <span className="rounded-sm border border-[#EF4444]/40 bg-[#140808] px-2 py-0.5 font-mono text-[11px] font-medium text-[#EF4444]">
                    {stdAccuracy.score}/{stdAccuracy.total} FAIL · {stdTools} tools
                  </span>
                ) : stdAccuracy ? (
                  <span className="rounded-sm border border-[#262626] bg-black px-2 py-0.5 font-mono text-[11px] font-medium text-[#A0A0A0]">
                    {stdAccuracy.score}/{stdAccuracy.total} PASS
                  </span>
                ) : null
              )}
              <div
                className={`font-mono text-xl font-semibold tabular-nums ${
                  stdLoadingModel ? "text-sm font-normal text-[#666666]" : "text-[#EDEDED]"
                }`}
              >
                {stdLoadingModel ? "Loading model…" : `${stdElapsedSec.toFixed(2)}s`}
              </div>
            </div>
          </div>

          <div className="flex min-h-0 flex-1 flex-col gap-3 p-4">
            {/* Compact proportional wasted-token bar */}
            <div className="shrink-0">
              <div className="mb-1 flex items-center justify-between text-xs">
                <span className="text-[#A0A0A0]">Tokens sent to AI</span>
                <span className="font-mono text-[#EDEDED] tabular-nums">
                  {stdTokens.toLocaleString()}
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-sm bg-[#161616]">
                <div
                  className="h-full rounded-sm bg-[#EF4444] transition-all duration-300"
                  style={{ width: `${stdBarPct}%` }}
                />
              </div>
            </div>

            {stdError && (
              <div className="shrink-0 rounded-md border border-[#EF4444]/40 bg-[#140808] px-3 py-2">
                <div className="font-mono text-xs font-medium text-[#EF4444]">
                  FAILED — {stdError.replace(/^FAILED\s*\(|\)$/g, "")}
                </div>
                <div className="mt-0.5 text-xs text-[#A0A0A0]">
                  Context limit exceeded by raw tool JSON.
                </div>
              </div>
            )}

            {/* Compact single-line live turn list */}
            <div className="min-h-0 flex-1 space-y-1.5 overflow-y-auto pr-1">
              {stdRows.length === 0 ? (
                <div className="flex h-full items-center justify-center text-xs text-[#666666]">
                  {raceStarted ? "Starting standard tool loop…" : "Ready"}
                </div>
              ) : (
                stdRows.map((row) => (
                  <div
                    key={row.id}
                    className={`flex items-center justify-between gap-3 rounded-sm border px-3 py-1.5 font-mono text-xs ${
                      row.isError
                        ? "border-[#EF4444]/40 bg-[#140808] text-[#EF4444]"
                        : "border-[#1C1C1C] bg-black text-[#EDEDED]"
                    }`}
                  >
                    <span className="truncate">
                      {row.label}
                      {row.sizeText ? (
                        <span className="text-[#A0A0A0]"> · {row.sizeText}</span>
                      ) : null}
                    </span>
                    <span className="shrink-0 text-[11px] text-[#666666] tabular-nums">
                      {row.tokens !== undefined ? `${row.tokens.toLocaleString()} tok` : ""}
                      {row.tokens !== undefined && row.ms !== undefined ? " · " : ""}
                      {row.ms !== undefined ? `${row.ms.toFixed(0)}ms` : ""}
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>
        </section>

        {/* RIGHT COLUMN: With LocalPTC */}
        <section className="flex min-h-0 flex-col overflow-hidden rounded-md border border-[#222222] bg-[#0A0A0A]">
          <div className="flex shrink-0 items-start justify-between border-b border-[#222222] px-4 py-3">
            <div>
              <h2 className="text-sm font-medium text-[#EDEDED]">With LocalPTC</h2>
              <p className="text-xs text-[#666666]">
                Writes 1 Python script · runs tools in locked sandbox
              </p>
            </div>
            <div className="font-mono text-xl font-semibold text-[#EDEDED] tabular-nums">
              {ptcElapsedSec.toFixed(2)}s
            </div>
          </div>

          <div className="flex min-h-0 flex-1 flex-col gap-3 p-4">
            {/* Compact proportional token bar */}
            <div className="shrink-0">
              <div className="mb-1 flex items-center justify-between text-xs">
                <span className="text-[#A0A0A0]">Tokens sent to AI</span>
                <span className="font-mono text-[#EDEDED] tabular-nums">
                  {ptcTokens.toLocaleString()}
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-sm bg-[#161616]">
                <div
                  className="h-full rounded-sm bg-[#22C55E] transition-all duration-300"
                  style={{ width: `${ptcBarPct}%` }}
                />
              </div>
            </div>

            {/* Quiet 1-line sandbox strip (strictly monochrome) */}
            <div className="shrink-0 truncate font-mono text-[11px] text-[#666666] tabular-nums">
              Isolated Docker sandbox · no network ·{" "}
              {ptcSandboxMs > 0
                ? `${ptcSandboxMs.toFixed(0)}ms`
                : ptcSandboxState === "running"
                  ? "running…"
                  : "—"}{" "}
              · {ptcTools}/{ptcTools || (report?.ptc.tool_calls_count ?? 0)} tools
            </div>

            {/* Block 1: AI writes 1 script */}
            <div className="flex min-h-0 flex-col">
              <div className="mb-1 text-[11px] font-medium text-[#A0A0A0]">
                1. AI writes 1 script
              </div>
              <pre className="max-h-40 overflow-y-auto rounded-md border border-[#222222] bg-black p-3 font-mono text-[12px] leading-snug text-[#EDEDED]">
                {ptcCode ||
                  (ptcRunning
                    ? "# Waiting for Turn 1 Python script…"
                    : "# Script appears here on Turn 1")}
              </pre>
            </div>

            {/* Block 2: Clean output sent back to AI */}
            <div className="flex min-h-0 flex-col">
              <div className="mb-1 flex items-center justify-between text-[11px] font-medium text-[#A0A0A0]">
                <span>2. Clean output sent back to AI</span>
                <span className="font-mono text-[#666666] tabular-nums">
                  {ptcTurns > 0 ? `${ptcTurns} turns` : ""}
                </span>
              </div>
              <pre className="max-h-28 overflow-y-auto whitespace-pre-wrap break-words rounded-md border border-[#222222] bg-black p-3 font-mono text-[12px] leading-snug text-[#A0A0A0]">
                {formattedStdout ||
                  (ptcSandboxState === "running"
                    ? "Running in isolated container…"
                    : "Waiting for sandbox output…")}
              </pre>
            </div>
          </div>
        </section>
      </main>

      {/* 4. 1-Line Collapsible Footer Ticker */}
      <footer className="relative flex h-9 shrink-0 items-center justify-between border-t border-[#222222] bg-black px-5 font-mono text-xs text-[#777777]">
        <span className="truncate pr-4">
          {latestEvent
            ? `${latestEvent.ts}  ${latestEvent.event_type}  [${latestEvent.arm}]  ${latestEvent.summary}`
            : "Idle · Waiting for benchmark run"}
        </span>

        <button
          onClick={() => setDrawerOpen((v) => !v)}
          className="shrink-0 whitespace-nowrap text-xs text-[#A0A0A0] hover:text-white"
        >
          {drawerOpen ? "Hide trace" : `Inspect trace (${eventLogs.length})`}
        </button>

        {drawerOpen && (
          <div className="absolute bottom-9 left-0 right-0 z-20 border-t border-[#222222] bg-[#0A0A0A]">
            <div
              ref={drawerScrollRef}
              className="max-h-52 space-y-1 overflow-y-auto px-5 py-3 font-mono text-xs"
            >
              {eventLogs.length === 0 ? (
                <div className="text-[#666666]">No events recorded yet.</div>
              ) : (
                eventLogs.map((evt) => (
                  <div key={evt.id} className="flex items-center gap-3 text-[#A0A0A0]">
                    <span className="shrink-0 text-[#666666]">{evt.ts}</span>
                    <span className="w-28 shrink-0 text-[#EDEDED]">{evt.event_type}</span>
                    <span className="w-8 shrink-0 text-[#666666]">[{evt.arm}]</span>
                    <span className="truncate">{evt.summary}</span>
                  </div>
                ))
              )}
            </div>
          </div>
        )}
      </footer>
    </div>
  );
}
