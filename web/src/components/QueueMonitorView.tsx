import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  approveJobScript,
  cancelQueueJob,
  pauseQueue,
  resumeQueue,
} from "../api";
import { BatchBuilderPanel } from "./BatchBuilderPanel";
import type {
  JobListItem,
  QueueSnapshotResponse,
  WorkerJobSummary,
  WorkerLogEntry,
} from "../types";

interface QueueMonitorViewProps {
  queue: QueueSnapshotResponse | null;
  jobs: JobListItem[];
  focusedJobId: string | null;
  onSelectFocusedJob: (jobId: string | null) => void;
  onRefreshQueue: () => Promise<void>;
  onRefreshJobs: () => Promise<void>;
  onOpenInspector: (jobId: string) => void;
}

const PIPELINE_STEPS = [
  { key: "script", label: "Guión", minPct: 10 },
  { key: "audio", label: "Audio", minPct: 35 },
  { key: "video", label: "Video", minPct: 65 },
  { key: "package", label: "Empaquetado", minPct: 90 },
] as const;

function normalizeStageKey(stage: string | null | undefined): string {
  if (!stage) return "";
  const lower = stage.toLowerCase();
  if (lower.includes("script") || lower.includes("01")) return "script";
  if (lower.includes("audio") || lower.includes("02")) return "audio";
  if (lower.includes("video") || lower.includes("03")) return "video";
  if (lower.includes("package") || lower.includes("04")) return "package";
  return lower;
}

function formatElapsed(startedAt: string | undefined, nowMs: number): string {
  if (!startedAt) return "00:00";
  const startMs = Date.parse(startedAt);
  if (Number.isNaN(startMs)) return "00:00";
  const sec = Math.max(0, Math.floor((nowMs - startMs) / 1000));
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  if (h > 0) {
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function classifyLogLine(entry: WorkerLogEntry): "error" | "warning" | "stage" | "normal" {
  const line = entry.line;
  if (
    entry.stream === "stderr" ||
    /\b(error|exception|traceback|failed|critical)\b/i.test(line)
  ) {
    return "error";
  }
  if (/\b(warn|warning|pausado|rate limit|reintentando)\b/i.test(line)) {
    return "warning";
  }
  if (
    /(\d\/4\s+Etapa|Etapa\s+0[1-4]|Pipeline\s+completado|Guion\s+generado|Audio\s+generado|Video\s+generado|Empaquetado\s+generado)/i.test(
      line,
    )
  ) {
    return "stage";
  }
  return "normal";
}

function statusPillClasses(status: string): string {
  switch (status) {
    case "running":
      return "border-amber-500/40 bg-amber-500/15 text-amber-300";
    case "queued":
      return "border-indigo-500/40 bg-indigo-500/15 text-indigo-300";
    case "paused_after_script":
      return "border-amber-400/50 bg-amber-400/15 text-amber-200";
    case "completed":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "failed":
      return "border-rose-500/40 bg-rose-500/15 text-rose-300";
    case "cancelled":
      return "border-zinc-700 bg-zinc-800 text-zinc-400";
    default:
      return "border-zinc-800 bg-zinc-900 text-zinc-400";
  }
}

export function QueueMonitorView({
  queue,
  jobs,
  focusedJobId,
  onSelectFocusedJob,
  onRefreshQueue,
  onRefreshJobs,
  onOpenInspector,
}: QueueMonitorViewProps) {
  const [logs, setLogs] = useState<WorkerLogEntry[]>([]);
  const [streamState, setStreamState] = useState<WorkerJobSummary | null>(null);
  const [sseConnected, setSseConnected] = useState<boolean>(false);
  const [autoScroll, setAutoScroll] = useState<boolean>(true);
  const [copied, setCopied] = useState<boolean>(false);
  const [actionBusy, setActionBusy] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());
  const [queueSubTab, setQueueSubTab] = useState<"monitor" | "batch">("monitor");
  const logContainerRef = useRef<HTMLDivElement | null>(null);

  const activeJob = queue?.active_job ?? null;
  const queuedJobs = queue?.queued_jobs ?? [];

  // Target job for SSE console: active job -> focused job -> most recent job
  const monitoredJobId = useMemo(() => {
    if (focusedJobId) return focusedJobId;
    if (activeJob) return activeJob.job_id;
    if (queuedJobs.length > 0) return queuedJobs[0].job_id;
    if (queue?.recent_jobs && queue.recent_jobs.length > 0) return queue.recent_jobs[0].job_id;
    return jobs[0]?.job_id ?? null;
  }, [focusedJobId, activeJob, queuedJobs, queue, jobs]);

  const jobsById = useMemo(() => {
    const map = new Map<string, JobListItem>();
    for (const j of jobs) {
      map.set(j.job_id, j);
    }
    return map;
  }, [jobs]);

  // Live elapsed timer when activeJob exists
  useEffect(() => {
    if (!activeJob) return;
    const timer = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [activeJob]);

  // SSE subscription to GET /api/jobs/{id}/events
  useEffect(() => {
    if (!monitoredJobId) {
      setLogs([]);
      setStreamState(null);
      setSseConnected(false);
      return;
    }

    setLogs([]);
    setStreamState(null);
    const url = `/api/jobs/${encodeURIComponent(monitoredJobId)}/events`;
    const es = new EventSource(url);

    es.onopen = () => {
      setSseConnected(true);
    };

    es.addEventListener("status", (evt) => {
      try {
        const data = JSON.parse((evt as MessageEvent).data) as WorkerJobSummary;
        setStreamState(data);
      } catch {
        // ignore malformed event
      }
    });

    es.addEventListener("stage", (evt) => {
      try {
        const data = JSON.parse((evt as MessageEvent).data) as {
          stage?: string;
          progress_pct?: number;
        };
        setStreamState((prev) =>
          prev
            ? {
                ...prev,
                stage: data.stage ?? prev.stage,
                progress_pct: data.progress_pct ?? prev.progress_pct,
              }
            : prev,
        );
      } catch {
        // ignore
      }
    });

    es.addEventListener("log", (evt) => {
      try {
        const entry = JSON.parse((evt as MessageEvent).data) as WorkerLogEntry;
        setLogs((prev) => {
          const next = [...prev, entry];
          return next.length > 600 ? next.slice(next.length - 600) : next;
        });
      } catch {
        // ignore
      }
    });

    es.addEventListener("done", (evt) => {
      try {
        const data = JSON.parse((evt as MessageEvent).data) as WorkerJobSummary;
        setStreamState(data);
      } catch {
        // ignore
      }
      setSseConnected(false);
      es.close();
      void onRefreshQueue();
      void onRefreshJobs();
    });

    es.onerror = () => {
      setSseConnected(false);
    };

    return () => {
      es.close();
      setSseConnected(false);
    };
  }, [monitoredJobId, onRefreshQueue, onRefreshJobs]);

  // Auto-scroll console
  useEffect(() => {
    if (!autoScroll || !logContainerRef.current) return;
    logContainerRef.current.scrollTop = logContainerRef.current.scrollHeight;
  }, [logs, autoScroll]);

  const handleCopyLogs = async () => {
    const text = logs.map((l) => l.line).join("\n");
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setActionError("No se pudo copiar al portapapeles.");
    }
  };

  const handleTogglePauseQueue = async () => {
    setActionBusy("queue-toggle");
    setActionError(null);
    try {
      if (queue?.queue_paused) {
        await resumeQueue();
      } else {
        await pauseQueue();
      }
      await onRefreshQueue();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setActionBusy(null);
    }
  };

  const handleCancelJob = async (jobId: string, isRunning: boolean) => {
    if (isRunning) {
      const ok = window.confirm(
        `¿Seguro que querés cancelar el job en ejecución \`${jobId}\`? Se detendrá el subproceso actual.`,
      );
      if (!ok) return;
    }
    setActionBusy(`cancel-${jobId}`);
    setActionError(null);
    try {
      await cancelQueueJob(jobId);
      await onRefreshQueue();
      await onRefreshJobs();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setActionBusy(null);
    }
  };

  const handleApproveScript = useCallback(
    async (jobId: string) => {
      setActionBusy(`approve-${jobId}`);
      setActionError(null);
      try {
        await approveJobScript(jobId);
        onSelectFocusedJob(jobId);
        await onRefreshQueue();
        await onRefreshJobs();
      } catch (err) {
        setActionError(err instanceof Error ? err.message : String(err));
      } finally {
        setActionBusy(null);
      }
    },
    [onRefreshJobs, onRefreshQueue, onSelectFocusedJob],
  );

  // Merge worker recent_jobs with persisted SQLite jobs so history survives reloads
  const recentList = useMemo(() => {
    const seen = new Set<string>();
    const activeOrQueued = new Set<string>();
    if (activeJob) activeOrQueued.add(activeJob.job_id);
    for (const q of queuedJobs) activeOrQueued.add(q.job_id);

    const merged: Array<{
      job_id: string;
      channel_id: string;
      title: string | null;
      status: string;
      stage: string | null;
      updated_at: string | null;
    }> = [];

    for (const r of queue?.recent_jobs ?? []) {
      if (seen.has(r.job_id) || activeOrQueued.has(r.job_id)) continue;
      seen.add(r.job_id);
      const dbJob = jobsById.get(r.job_id);
      merged.push({
        job_id: r.job_id,
        channel_id: r.channel_id,
        title: dbJob?.title ?? null,
        status: dbJob?.status ?? r.status,
        stage: r.stage ?? dbJob?.current_stage ?? null,
        updated_at: r.updated_at ?? dbJob?.updated_at ?? null,
      });
    }

    for (const j of jobs) {
      if (seen.has(j.job_id) || activeOrQueued.has(j.job_id)) continue;
      seen.add(j.job_id);
      merged.push({
        job_id: j.job_id,
        channel_id: j.channel_id,
        title: j.title,
        status: j.status,
        stage: j.current_stage,
        updated_at: j.updated_at,
      });
      if (merged.length >= 15) break;
    }

    return merged;
  }, [queue, jobs, jobsById, activeJob, queuedJobs]);

  const activeJobInfo = activeJob ? jobsById.get(activeJob.job_id) : undefined;
  const activeStageKey = normalizeStageKey(
    (activeJob && streamState?.job_id === activeJob.job_id
      ? streamState.stage
      : activeJob?.stage) ?? null,
  );
  const activePct =
    activeJob && streamState?.job_id === activeJob.job_id && streamState.progress_pct !== undefined
      ? streamState.progress_pct
      : (activeJob?.progress_pct ?? 0);

  return (
    <div className="space-y-6">
      {/* Header + global queue controls */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-zinc-100">
            Cola y Monitor en Vivo
          </h2>
          <p className="text-xs text-zinc-400">
            Ejecución secuencial (1 job a la vez) con consola en tiempo real vía SSE.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900/70 p-1">
            <button
              type="button"
              onClick={() => setQueueSubTab("monitor")}
              className={`rounded-md px-3 py-1 text-xs font-semibold transition-colors ${
                queueSubTab === "monitor"
                  ? "bg-indigo-600 text-white"
                  : "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
              }`}
            >
              Monitor en Vivo
            </button>
            <button
              type="button"
              onClick={() => setQueueSubTab("batch")}
              className={`rounded-md px-3 py-1 text-xs font-semibold transition-colors ${
                queueSubTab === "batch"
                  ? "bg-indigo-600 text-white"
                  : "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
              }`}
            >
              Armador de Lotes (Batch)
            </button>
          </div>
          <span className="rounded border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 font-mono text-xs text-zinc-300">
            Worker: <strong className="text-zinc-100">{queue?.worker_status ?? "—"}</strong>
          </span>
          <button
            type="button"
            onClick={() => void handleTogglePauseQueue()}
            disabled={actionBusy === "queue-toggle"}
            className={`rounded border px-3 py-1.5 text-xs font-medium transition-colors disabled:opacity-50 ${
              queue?.queue_paused
                ? "border-emerald-500/40 bg-emerald-600/20 text-emerald-200 hover:bg-emerald-600/30"
                : "border-amber-500/40 bg-amber-600/20 text-amber-200 hover:bg-amber-600/30"
            }`}
          >
            {queue?.queue_paused ? "▶ Reanudar cola" : "⏸ Pausar cola"}
          </button>
        </div>
      </div>

      {queueSubTab === "batch" ? (
        <BatchBuilderPanel
          onBatchLaunched={(firstJobId) => {
            if (firstJobId) onSelectFocusedJob(firstJobId);
            setQueueSubTab("monitor");
            void onRefreshQueue();
            void onRefreshJobs();
          }}
        />
      ) : (
        <>
          {/* Resumen de lotes activos/recientes con tope de costo */}
          {queue?.batches && queue.batches.length > 0 && (
            <div className="space-y-2">
              {queue.batches.slice(-3).reverse().map((batch) => (
                <div
                  key={batch.batch_id}
                  className={`flex flex-wrap items-center justify-between gap-2 rounded-lg border px-4 py-2.5 text-xs ${
                    batch.stopped_by_budget
                      ? "border-amber-500/50 bg-amber-500/10 text-amber-200"
                      : "border-indigo-500/30 bg-indigo-500/10 text-indigo-100"
                  }`}
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono font-semibold">{batch.batch_id}</span>
                    {batch.name && (
                      <span className="rounded bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
                        {batch.name}
                      </span>
                    )}
                    <span>
                      {batch.completed_jobs}/{batch.job_ids.length} completados
                      {batch.failed_jobs > 0 ? ` · ${batch.failed_jobs} fallidos` : ""}
                      {batch.cancelled_due_to_budget.length > 0
                        ? ` · ${batch.cancelled_due_to_budget.length} cancelados por presupuesto`
                        : ""}
                    </span>
                  </div>
                  <span className="font-mono text-[11px]">
                    Costo: ${batch.accumulated_cost_usd.toFixed(4)}
                    {batch.max_cost_usd !== null ? ` / $${batch.max_cost_usd.toFixed(2)}` : ""}
                  </span>
                </div>
              ))}
            </div>
          )}

          {actionError && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-xs text-rose-200">
          {actionError}
        </div>
      )}

      {/* 1. Trabajo en ejecución */}
      <section className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              Trabajo en ejecución
            </span>
            {activeJob ? (
              <div className="mt-1 flex flex-wrap items-center gap-2.5">
                <span className="font-mono text-base font-semibold text-zinc-100">
                  {activeJob.job_id}
                </span>
                <span className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 font-mono text-xs text-zinc-300">
                  {activeJob.channel_id}
                </span>
                {activeJob.test_mode && (
                  <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 text-[10px] font-medium text-indigo-300">
                    test-mode
                  </span>
                )}
                <span className="inline-flex items-center gap-1.5 rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[11px] font-medium text-amber-300">
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-400" />
                  Corriendo
                </span>
              </div>
            ) : (
              <p className="mt-1 text-sm text-zinc-400">
                No hay ningún video renderizándose en este momento.
              </p>
            )}
            {activeJobInfo?.title && (
              <p className="mt-1 text-xs text-zinc-400">{activeJobInfo.title}</p>
            )}
          </div>

          {activeJob && (
            <div className="flex items-center gap-3">
              <div className="text-right">
                <span className="block text-[10px] uppercase tracking-wider text-zinc-500">
                  Transcurrido
                </span>
                <span className="font-mono text-sm font-semibold text-zinc-100 tabular-nums">
                  {formatElapsed(activeJob.started_at, nowMs)}
                </span>
              </div>
              <button
                type="button"
                onClick={() => void handleCancelJob(activeJob.job_id, true)}
                disabled={actionBusy === `cancel-${activeJob.job_id}`}
                className="rounded border border-rose-500/40 bg-rose-600/20 px-3 py-1.5 text-xs font-medium text-rose-200 hover:bg-rose-600/30 disabled:opacity-50"
              >
                Cancelar
              </button>
            </div>
          )}
        </div>

        {/* Barra de progreso por etapas */}
        {activeJob && (
          <div className="space-y-2">
            <div className="grid grid-cols-4 gap-2">
              {PIPELINE_STEPS.map((step, idx) => {
                const currentIdx = PIPELINE_STEPS.findIndex((s) => s.key === activeStageKey);
                const isDone =
                  currentIdx > idx || activePct >= (PIPELINE_STEPS[idx + 1]?.minPct ?? 100);
                const isActive = currentIdx === idx;
                return (
                  <div
                    key={step.key}
                    className={`rounded border px-3 py-2 text-xs transition-colors ${
                      isDone
                        ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                        : isActive
                          ? "border-indigo-500/50 bg-indigo-500/15 text-indigo-200"
                          : "border-zinc-800 bg-zinc-950/60 text-zinc-500"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-medium">{step.label}</span>
                      <span className="font-mono text-[10px]">
                        {isDone ? "✓" : isActive ? "●" : `${idx + 1}/4`}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
              <div
                className="h-full bg-indigo-500 transition-all duration-300"
                style={{ width: `${Math.min(100, Math.max(5, activePct))}%` }}
              />
            </div>
          </div>
        )}

        {/* Consola en vivo SSE */}
        <div className="rounded-lg border border-zinc-800 bg-zinc-950 overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 bg-zinc-900/80 px-3 py-2">
            <div className="flex items-center gap-2 text-xs">
              <span
                className={`h-2 w-2 rounded-full ${
                  sseConnected ? "bg-emerald-400 animate-pulse" : "bg-zinc-600"
                }`}
              />
              <span className="font-mono text-zinc-300">
                Consola en vivo {monitoredJobId ? `— ${monitoredJobId}` : ""}
              </span>
              {streamState?.status && (
                <span
                  className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${statusPillClasses(streamState.status)}`}
                >
                  {streamState.status}
                </span>
              )}
            </div>

            <div className="flex items-center gap-3 text-xs">
              <label className="inline-flex items-center gap-1.5 text-zinc-400 cursor-pointer">
                <input
                  type="checkbox"
                  checked={autoScroll}
                  onChange={(e) => setAutoScroll(e.target.checked)}
                  className="accent-indigo-500"
                />
                Auto-scroll
              </label>
              <button
                type="button"
                onClick={() => void handleCopyLogs()}
                disabled={logs.length === 0}
                className="rounded border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-[11px] text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
              >
                {copied ? "✓ Copiado" : "Copiar logs"}
              </button>
            </div>
          </div>

          <div
            ref={logContainerRef}
            className="h-72 overflow-y-auto p-3 font-mono text-xs leading-relaxed"
          >
            {logs.length === 0 ? (
              <p className="text-zinc-600">
                {monitoredJobId
                  ? "Esperando salida del worker..."
                  : "Encolá un video o seleccioná un job reciente para inspeccionar su log."}
              </p>
            ) : (
              logs.map((entry, idx) => {
                const kind = classifyLogLine(entry);
                const colorClass =
                  kind === "error"
                    ? "text-rose-300 bg-rose-950/30"
                    : kind === "warning"
                      ? "text-amber-300 bg-amber-950/20"
                      : kind === "stage"
                        ? "text-indigo-300 font-semibold bg-indigo-950/30"
                        : "text-zinc-300";
                return (
                  <div
                    key={`${idx}-${entry.timestamp ?? "na"}`}
                    className={`rounded px-1.5 py-0.5 whitespace-pre-wrap break-words ${colorClass}`}
                  >
                    {entry.line}
                  </div>
                );
              })
            )}
          </div>
        </div>
      </section>

      {/* 2. Cola pendiente e Historial reciente */}
      <div className="grid gap-6 lg:grid-cols-2">
        {/* Cola pendiente */}
        <section className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              Cola pendiente ({queuedJobs.length})
            </h3>
            {queue?.queue_paused && (
              <span className="rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[10px] font-medium text-amber-300">
                Pausada
              </span>
            )}
          </div>

          {queuedJobs.length === 0 ? (
            <p className="rounded border border-dashed border-zinc-800 py-8 text-center text-xs text-zinc-500">
              No hay trabajos esperando en cola.
            </p>
          ) : (
            <ul className="space-y-2">
              {queuedJobs.map((item, idx) => (
                <li
                  key={item.job_id}
                  className="flex items-center justify-between gap-3 rounded border border-zinc-800 bg-zinc-950/70 px-3 py-2.5"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-[11px] text-zinc-500">#{idx + 1}</span>
                      <button
                        type="button"
                        onClick={() => onSelectFocusedJob(item.job_id)}
                        className="font-mono text-xs font-semibold text-zinc-200 hover:text-indigo-300"
                      >
                        {item.job_id}
                      </button>
                      <span className="rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                        {item.channel_id}
                      </span>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => void handleCancelJob(item.job_id, false)}
                    disabled={actionBusy === `cancel-${item.job_id}`}
                    className="shrink-0 rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-300 hover:border-rose-500/50 hover:text-rose-300 disabled:opacity-50"
                  >
                    Quitar
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>

        {/* Historial reciente */}
        <section className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-4 space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            Historial reciente ({recentList.length})
          </h3>

          {recentList.length === 0 ? (
            <p className="rounded border border-dashed border-zinc-800 py-8 text-center text-xs text-zinc-500">
              Aún no hay trabajos recientes registrados.
            </p>
          ) : (
            <ul className="space-y-2 max-h-[380px] overflow-y-auto pr-1">
              {recentList.map((item) => (
                <li
                  key={item.job_id}
                  className="flex flex-wrap items-center justify-between gap-2 rounded border border-zinc-800 bg-zinc-950/70 px-3 py-2.5"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => onSelectFocusedJob(item.job_id)}
                        className="font-mono text-xs font-semibold text-zinc-200 hover:text-indigo-300"
                      >
                        {item.job_id}
                      </button>
                      <span className="rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                        {item.channel_id}
                      </span>
                      <span
                        className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${statusPillClasses(item.status)}`}
                      >
                        {item.status}
                      </span>
                    </div>
                    {item.title && (
                      <p className="mt-0.5 truncate text-xs text-zinc-400">{item.title}</p>
                    )}
                  </div>

                  <div className="flex items-center gap-1.5">
                    {item.status === "paused_after_script" && (
                      <>
                        <button
                          type="button"
                          onClick={() => void handleApproveScript(item.job_id)}
                          disabled={actionBusy === `approve-${item.job_id}`}
                          className="rounded bg-emerald-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                        >
                          {actionBusy === `approve-${item.job_id}`
                            ? "Encolando..."
                            : "Aprobar y producir video"}
                        </button>
                        <button
                          type="button"
                          onClick={() => onOpenInspector(item.job_id)}
                          className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800"
                        >
                          Ver
                        </button>
                      </>
                    )}

                    {item.status === "completed" && (
                      <button
                        type="button"
                        onClick={() => onOpenInspector(item.job_id)}
                        className="rounded border border-indigo-500/40 bg-indigo-600/20 px-2.5 py-1 text-[11px] font-medium text-indigo-200 hover:bg-indigo-600/30"
                      >
                        Abrir en Inspector
                      </button>
                    )}

                    {item.status !== "paused_after_script" && item.status !== "completed" && (
                      <button
                        type="button"
                        onClick={() => onOpenInspector(item.job_id)}
                        className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-400 hover:text-zinc-200"
                      >
                        Inspector
                      </button>
                    )}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
        </>
      )}
    </div>
  );
}
