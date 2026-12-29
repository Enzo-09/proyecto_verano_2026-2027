import { useCallback, useEffect, useState } from "react";
import { fetchCatalog, fetchJobsOverview, fetchQueueStatus } from "./api";
import { ChannelsPromptsAssetsView } from "./components/ChannelsPromptsAssetsView";
import { ExperimentsView } from "./components/ExperimentsView";
import { JobDetail } from "./components/JobDetail";
import { JobsTable } from "./components/JobsTable";
import {
  DEFAULT_BOARD_CHANNELS,
  MultiChannelLauncher,
  loadStoredBoardChannels,
  saveStoredBoardChannels,
} from "./components/MultiChannelLauncher";
import { PublishBoardView } from "./components/PublishBoardView";
import { QueueMonitorView } from "./components/QueueMonitorView";
import { ThumbnailStudioView } from "./components/ThumbnailStudioView";
import { VideoCreatorView } from "./components/VideoCreatorView";
import type {
  CatalogChannelItem,
  JobListItem,
  QueueSnapshotResponse,
} from "./types";

type PrimaryArea = "board" | "studio";
type StudioSubTab =
  | "thumbnails"
  | "inspector"
  | "creator"
  | "queue"
  | "channels"
  | "experiments";

const STUDIO_SUBTABS: Array<{ id: StudioSubTab; label: string }> = [
  { id: "thumbnails", label: "Thumbnail Studio" },
  { id: "inspector", label: "Inspector de Guión / Jobs" },
  { id: "creator", label: "Creador Avanzado" },
  { id: "queue", label: "Cola y Lotes" },
  { id: "channels", label: "Canales, Prompts y Assets" },
  { id: "experiments", label: "Experimentos" },
];

export function App() {
  const [primaryArea, setPrimaryArea] = useState<PrimaryArea>("board");
  const [studioTab, setStudioTab] = useState<StudioSubTab>("thumbnails");

  const [jobs, setJobs] = useState<JobListItem[]>([]);
  const [totalRunsBytes, setTotalRunsBytes] = useState<number>(0);
  const [totalCleanableBytes, setTotalCleanableBytes] = useState<number>(0);
  const [jobsLoading, setJobsLoading] = useState<boolean>(true);
  const [jobsError, setJobsError] = useState<string | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);

  const [queue, setQueue] = useState<QueueSnapshotResponse | null>(null);
  const [focusedMonitorJobId, setFocusedMonitorJobId] = useState<string | null>(null);
  const [thumbnailStudioJobId, setThumbnailStudioJobId] = useState<string | null>(null);

  const [channels, setChannels] = useState<CatalogChannelItem[]>([]);
  const [selectedChannels, setSelectedChannels] = useState<string[]>(
    DEFAULT_BOARD_CHANNELS,
  );
  const [launcherOpen, setLauncherOpen] = useState<boolean>(false);

  const loadJobs = useCallback(async () => {
    setJobsLoading(true);
    try {
      const overview = await fetchJobsOverview();
      setJobs(overview.jobs);
      setTotalRunsBytes(overview.total_runs_bytes ?? 0);
      setTotalCleanableBytes(overview.total_cleanable_bytes ?? 0);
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

  const loadCatalogChannels = useCallback(async () => {
    try {
      const cat = await fetchCatalog();
      setChannels(cat.channels);
      const slugs = cat.channels.map((c) => c.slug);
      setSelectedChannels(loadStoredBoardChannels(slugs));
    } catch {
      setSelectedChannels(loadStoredBoardChannels([]));
    }
  }, []);

  useEffect(() => {
    void loadJobs();
    void loadQueue();
    void loadCatalogChannels();
  }, [loadJobs, loadQueue, loadCatalogChannels]);

  // Poll queue status every 3s for live badge & monitor bar
  useEffect(() => {
    const interval = window.setInterval(() => {
      void loadQueue();
    }, 3000);
    return () => window.clearInterval(interval);
  }, [loadQueue]);

  // Refresh jobs periodically when worker is busy so cards appear in real time
  useEffect(() => {
    if (!queue?.active_job) return;
    const interval = window.setInterval(() => {
      void loadJobs();
    }, 6000);
    return () => window.clearInterval(interval);
  }, [queue?.active_job, loadJobs]);

  const handleSelectedChannelsChange = useCallback(
    (next: string[]) => {
      setSelectedChannels(next);
      saveStoredBoardChannels(next);
    },
    [],
  );

  const handleJobCreated = (jobId: string) => {
    setFocusedMonitorJobId(jobId);
    setPrimaryArea("board");
    void loadQueue();
    void loadJobs();
  };

  const handleBatchCreated = (_batchId: string, jobIds: string[]) => {
    if (jobIds[0]) setFocusedMonitorJobId(jobIds[0]);
    void loadQueue();
    void loadJobs();
  };

  const handleOpenInspector = (jobId: string) => {
    setSelectedJobId(jobId);
    setStudioTab("inspector");
    setPrimaryArea("studio");
  };

  const handleOpenThumbnailStudio = (jobId: string) => {
    setThumbnailStudioJobId(jobId);
    setStudioTab("thumbnails");
    setPrimaryArea("studio");
  };

  const handleOpenAdvancedCreator = () => {
    setStudioTab("creator");
    setPrimaryArea("studio");
  };

  const handleBackToJobs = () => {
    setSelectedJobId(null);
    void loadJobs();
  };

  const runningCount = queue?.active_job ? 1 : 0;
  const queuedCount = queue?.queued_jobs?.length ?? 0;

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      {/* Header compacto de 2 áreas: Tablero | Ajustes y Estudio */}
      <header className="sticky top-0 z-30 border-b border-zinc-800/90 bg-zinc-950/95 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1800px] flex-wrap items-center justify-between gap-3 px-5 py-2.5">
          {/* Branding + Navegación principal de 2 áreas */}
          <div className="flex items-center gap-5">
            <button
              type="button"
              onClick={() => setPrimaryArea("board")}
              className="flex items-center gap-2 text-left"
            >
              <span className="flex h-7 w-7 items-center justify-center rounded-md bg-indigo-600 font-mono text-xs font-bold text-white">
                YT
              </span>
              <div className="leading-tight">
                <span className="block text-sm font-semibold tracking-tight text-zinc-100">
                  yt-story-lab
                </span>
                <span className="block text-[10px] text-zinc-500">
                  Studio v2 · 127.0.0.1
                </span>
              </div>
            </button>

            <nav className="flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900/70 p-1">
              <button
                type="button"
                onClick={() => setPrimaryArea("board")}
                className={`rounded-md px-3.5 py-1.5 text-xs font-semibold transition-colors ${
                  primaryArea === "board"
                    ? "bg-indigo-600 text-white shadow-xs"
                    : "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
                }`}
              >
                Tablero
              </button>
              <button
                type="button"
                onClick={() => setPrimaryArea("studio")}
                className={`rounded-md px-3.5 py-1.5 text-xs font-semibold transition-colors ${
                  primaryArea === "studio"
                    ? "bg-indigo-600 text-white shadow-xs"
                    : "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
                }`}
              >
                Ajustes y Estudio
              </button>
            </nav>
          </div>

          {/* Estado compacto del worker en header */}
          <div className="flex items-center gap-3 text-[11px]">
            {(runningCount > 0 || queuedCount > 0) && (
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-semibold ${
                  runningCount > 0
                    ? "border-amber-500/40 bg-amber-500/15 text-amber-300"
                    : "border-indigo-500/40 bg-indigo-500/15 text-indigo-300"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    runningCount > 0 ? "bg-amber-400 animate-pulse" : "bg-indigo-400"
                  }`}
                />
                {runningCount > 0
                  ? queuedCount > 0
                    ? `1 activo + ${queuedCount} en cola`
                    : "1 activo"
                  : `${queuedCount} en cola`}
              </span>
            )}
            <span className="hidden sm:inline-flex items-center gap-1.5 font-mono text-[10px] text-zinc-500">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  runningCount > 0 ? "bg-amber-400 animate-pulse" : "bg-emerald-400"
                }`}
              />
              {queue?.worker_status ?? "idle"} · LOCAL
            </span>
          </div>
        </div>

        {/* Sub-tabs limpias cuando está en "Ajustes y Estudio" */}
        {primaryArea === "studio" && (
          <div className="border-t border-zinc-800/80 bg-zinc-900/40">
            <div className="mx-auto flex max-w-[1600px] items-center justify-between gap-2 overflow-x-auto px-5 py-2">
              <div className="flex items-center gap-1">
                {STUDIO_SUBTABS.map((tab) => {
                  const active = studioTab === tab.id;
                  return (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => {
                        setStudioTab(tab.id);
                        if (tab.id !== "inspector") {
                          setSelectedJobId(null);
                        }
                      }}
                      className={`shrink-0 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                        active
                          ? "bg-zinc-800 text-zinc-100 border border-zinc-700"
                          : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200 border border-transparent"
                      }`}
                    >
                      {tab.label}
                    </button>
                  );
                })}
              </div>

              <button
                type="button"
                onClick={() => setPrimaryArea("board")}
                className="shrink-0 rounded border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-400 hover:border-zinc-700 hover:text-zinc-100"
              >
                ← Volver al Tablero
              </button>
            </div>
          </div>
        )}
      </header>

      {/* Contenido principal */}
      {primaryArea === "board" ? (
        <main className="mx-auto max-w-[1800px] px-5 py-4">
          <PublishBoardView
            jobs={jobs}
            jobsLoading={jobsLoading}
            queue={queue}
            channels={channels}
            selectedChannels={selectedChannels}
            onSelectedChannelsChange={handleSelectedChannelsChange}
            onRefreshJobs={loadJobs}
            onRefreshQueue={loadQueue}
            onOpenLauncher={() => setLauncherOpen(true)}
            onOpenThumbnailStudio={handleOpenThumbnailStudio}
            onOpenInspector={handleOpenInspector}
          />
        </main>
      ) : (
        <main className="mx-auto max-w-6xl px-6 py-6">
          {studioTab === "thumbnails" && (
            <ThumbnailStudioView
              jobs={jobs}
              initialJobId={thumbnailStudioJobId}
              onJobChange={setThumbnailStudioJobId}
              onThumbnailSaved={() => void loadJobs()}
            />
          )}

          {studioTab === "inspector" &&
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
                totalRunsBytes={totalRunsBytes}
                totalCleanableBytes={totalCleanableBytes}
                loading={jobsLoading}
                error={jobsError}
                onRefresh={() => void loadJobs()}
                onSelectJob={setSelectedJobId}
                onJobsDeleted={(deletedIds) => {
                  const deletedSet = new Set(deletedIds);
                  setJobs((prev) => {
                    const remaining = prev.filter((item) => !deletedSet.has(item.job_id));
                    const removedBytes = prev
                      .filter((item) => deletedSet.has(item.job_id))
                      .reduce((acc, item) => acc + (item.disk_usage_bytes ?? 0), 0);
                    const removedCleanable = prev
                      .filter((item) => deletedSet.has(item.job_id))
                      .reduce((acc, item) => acc + (item.cleanable_bytes ?? 0), 0);
                    setTotalRunsBytes((bytes) => Math.max(0, bytes - removedBytes));
                    setTotalCleanableBytes((bytes) => Math.max(0, bytes - removedCleanable));
                    return remaining;
                  });
                  setSelectedJobId((current) =>
                    current && deletedSet.has(current) ? null : current,
                  );
                }}
              />
            ))}

          {studioTab === "creator" && (
            <VideoCreatorView onJobCreated={handleJobCreated} />
          )}

          {studioTab === "queue" && (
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

          {studioTab === "channels" && <ChannelsPromptsAssetsView />}

          {studioTab === "experiments" && <ExperimentsView />}
        </main>
      )}

      {/* Drawer lateral "+ Generar Lote" */}
      <MultiChannelLauncher
        open={launcherOpen}
        channels={channels}
        selectedChannels={selectedChannels}
        onSelectedChannelsChange={handleSelectedChannelsChange}
        onClose={() => setLauncherOpen(false)}
        onBatchCreated={handleBatchCreated}
        onOpenAdvancedCreator={handleOpenAdvancedCreator}
      />
    </div>
  );
}
