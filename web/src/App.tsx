import { useCallback, useEffect, useState } from "react";
import { fetchJobs, fetchQueueStatus } from "./api";
import { ChannelsPromptsAssetsView } from "./components/ChannelsPromptsAssetsView";
import { ExperimentsView } from "./components/ExperimentsView";
import { JobDetail } from "./components/JobDetail";
import { JobsTable } from "./components/JobsTable";
import { QueueMonitorView } from "./components/QueueMonitorView";
import { ThumbnailStudioView } from "./components/ThumbnailStudioView";
import { VideoCreatorView } from "./components/VideoCreatorView";
import type { JobListItem, QueueSnapshotResponse } from "./types";

type ActiveModule =
  | "creator"
  | "queue"
  | "jobs"
  | "thumbnails"
  | "channels"
  | "experiments";

export function App() {
  const [activeModule, setActiveModule] = useState<ActiveModule>("creator");
  const [jobs, setJobs] = useState<JobListItem[]>([]);
  const [jobsLoading, setJobsLoading] = useState<boolean>(true);
  const [jobsError, setJobsError] = useState<string | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);

  const [queue, setQueue] = useState<QueueSnapshotResponse | null>(null);
  const [focusedMonitorJobId, setFocusedMonitorJobId] = useState<string | null>(null);
  const [thumbnailStudioJobId, setThumbnailStudioJobId] = useState<string | null>(null);

  const loadJobs = useCallback(async () => {
    setJobsLoading(true);
    try {
      const list = await fetchJobs();
      setJobs(list);
      setJobsError(null);
    } catch (err) {
      setJobsError(err instanceof Error ? err.message : String(err));
    } finally {
      setJobsLoading(false);
    }
  }, []);

  const loadQueue = useCallback(async () => {
    try {
      const snap = await fetchQueueStatus();
      setQueue(snap);
    } catch {
      // keep previous snapshot on transient error
    }
  }, []);

  useEffect(() => {
    void loadJobs();
    void loadQueue();
  }, [loadJobs, loadQueue]);

  // Poll queue status every 3s for live sidebar badge and monitor updates
  useEffect(() => {
    const interval = window.setInterval(() => {
      void loadQueue();
    }, 3000);
    return () => window.clearInterval(interval);
  }, [loadQueue]);

  const handleJobCreated = (jobId: string) => {
    setFocusedMonitorJobId(jobId);
    setActiveModule("queue");
    void loadQueue();
    void loadJobs();
  };

  const handleOpenInspector = (jobId: string) => {
    setSelectedJobId(jobId);
    setActiveModule("jobs");
  };

  const handleOpenThumbnailStudio = (jobId: string) => {
    setThumbnailStudioJobId(jobId);
    setActiveModule("thumbnails");
  };

  const handleBackToJobs = () => {
    setSelectedJobId(null);
    void loadJobs();
  };

  const runningCount = queue?.active_job ? 1 : 0;
  const queuedCount = queue?.queued_jobs?.length ?? 0;

  const navItems: Array<{
    id: ActiveModule;
    label: string;
    subtitle: string;
    badge?: string;
    badgeActive?: boolean;
    phaseTag?: string;
  }> = [
    {
      id: "creator",
      label: "Nuevo Video",
      subtitle: "Creador con overrides",
    },
    {
      id: "queue",
      label: "Cola y Monitor",
      subtitle: "Logs en vivo (SSE)",
      badge:
        runningCount > 0
          ? queuedCount > 0
            ? `1 + ${queuedCount}`
            : "1 activo"
          : queuedCount > 0
            ? `${queuedCount} en cola`
            : undefined,
      badgeActive: runningCount > 0,
    },
    {
      id: "jobs",
      label: "Jobs / Inspector",
      subtitle: "Revisión, MP4 y subida",
      badge: jobs.length > 0 ? String(jobs.length) : undefined,
    },
    {
      id: "thumbnails",
      label: "Thumbnail Studio",
      subtitle: "Editor visual 1280×720",
    },
    {
      id: "channels",
      label: "Canales y Prompts",
      subtitle: "YAML, prompts y assets",
    },
  ];

  return (
    <div className="flex min-h-screen bg-zinc-950 text-zinc-100">
      {/* Barra lateral persistente */}
      <aside className="flex w-64 shrink-0 flex-col border-r border-zinc-800/90 bg-zinc-950">
        <div className="border-b border-zinc-800/90 px-4 py-4">
          <button
            type="button"
            onClick={() => {
              setActiveModule("creator");
              setSelectedJobId(null);
            }}
            className="flex items-center gap-2.5 text-left"
          >
            <span className="flex h-8 w-8 items-center justify-center rounded-md bg-indigo-600 font-mono text-xs font-bold text-white">
              YT
            </span>
            <div>
              <h1 className="text-sm font-semibold tracking-tight text-zinc-100">
                yt-story-lab
              </h1>
              <p className="text-[11px] text-zinc-500">Studio Local · 127.0.0.1</p>
            </div>
          </button>
        </div>

        <nav className="flex-1 space-y-1 p-3">
          <p className="px-2.5 pb-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
            Producción
          </p>
          {navItems.map((item) => {
            const isActive = activeModule === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setActiveModule(item.id);
                  if (item.id !== "jobs") {
                    setSelectedJobId(null);
                  }
                }}
                className={`flex w-full items-center justify-between gap-2 rounded-md px-3 py-2 text-left transition-colors ${
                  isActive
                    ? "bg-zinc-800/90 text-zinc-100"
                    : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200"
                }`}
              >
                <div className="min-w-0">
                  <div className="text-xs font-medium">{item.label}</div>
                  <div className="truncate text-[10px] text-zinc-500">{item.subtitle}</div>
                </div>
                {item.badge && (
                  <span
                    className={`shrink-0 rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                      item.badgeActive
                        ? "bg-amber-500/20 text-amber-300 border border-amber-500/40 animate-pulse"
                        : "bg-zinc-800 text-zinc-300 border border-zinc-700"
                    }`}
                  >
                    {item.badge}
                  </span>
                )}
                {!item.badge && item.phaseTag && (
                  <span className="shrink-0 rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 font-mono text-[9px] text-zinc-500">
                    {item.phaseTag}
                  </span>
                )}
              </button>
            );
          })}

          <div className="pt-4">
            <p className="px-2.5 pb-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
              Analítica
            </p>
            <button
              type="button"
              onClick={() => {
                setActiveModule("experiments");
                setSelectedJobId(null);
              }}
              className={`flex w-full items-center justify-between gap-2 rounded-md px-3 py-2 text-left transition-colors ${
                activeModule === "experiments"
                  ? "bg-zinc-800/90 text-zinc-100"
                  : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200"
              }`}
            >
              <div className="min-w-0">
                <div className="text-xs font-medium">Experimentos</div>
                <div className="truncate text-[10px] text-zinc-500">
                  YouTube Analytics (CTR/Ret)
                </div>
              </div>
            </button>
          </div>
        </nav>

        <div className="border-t border-zinc-800/90 px-4 py-3 text-[11px] text-zinc-500 flex items-center justify-between">
          <span className="font-mono">LOCAL ONLY</span>
          <span
            className={`inline-flex items-center gap-1.5 font-mono text-[10px] ${
              runningCount > 0 ? "text-amber-300" : "text-emerald-400"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                runningCount > 0 ? "bg-amber-400 animate-pulse" : "bg-emerald-400"
              }`}
            />
            {queue?.worker_status ?? "idle"}
          </span>
        </div>
      </aside>

      {/* Contenido principal */}
      <div className="flex-1 min-w-0">
        <main className="mx-auto max-w-6xl px-6 py-6">
          {activeModule === "creator" && (
            <VideoCreatorView onJobCreated={handleJobCreated} />
          )}

          {activeModule === "queue" && (
            <QueueMonitorView
              queue={queue}
              jobs={jobs}
              focusedJobId={focusedMonitorJobId}
              onSelectFocusedJob={setFocusedMonitorJobId}
              onRefreshQueue={loadQueue}
              onRefreshJobs={loadJobs}
              onOpenInspector={handleOpenInspector}
            />
          )}

          {activeModule === "jobs" &&
            (selectedJobId ? (
              <JobDetail
                jobId={selectedJobId}
                onBack={handleBackToJobs}
                onOpenThumbnailStudio={handleOpenThumbnailStudio}
                onNavigateToMonitor={handleJobCreated}
              />
            ) : (
              <JobsTable
                jobs={jobs}
                loading={jobsLoading}
                error={jobsError}
                onRefresh={() => void loadJobs()}
                onSelectJob={setSelectedJobId}
              />
            ))}

          {activeModule === "thumbnails" && (
            <ThumbnailStudioView
              jobs={jobs}
              initialJobId={thumbnailStudioJobId}
              onJobChange={setThumbnailStudioJobId}
              onThumbnailSaved={() => void loadJobs()}
            />
          )}

          {activeModule === "channels" && <ChannelsPromptsAssetsView />}

          {activeModule === "experiments" && <ExperimentsView />}
        </main>
      </div>
    </div>
  );
}
