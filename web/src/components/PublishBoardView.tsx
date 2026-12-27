import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiRequestError,
  approveJobScript,
  cancelQueueJob,
  disconnectChannelOAuth,
  downloadVideoPreview2m,
  enqueueBatchUploads,
  fetchChannelsAuthStatus,
  fetchUploadsStatus,
  patchJobMetadata,
  pauseQueue,
  pickThumbnailVariant,
  resumeQueue,
  retryJob,
  startChannelOAuth,
} from "../api";
import type {
  CatalogChannelItem,
  ChannelAuthStatusItem,
  ChannelsAuthStatusResponse,
  JobListItem,
  QueueSnapshotResponse,
  UploadQueueItemSnapshot,
  UploadsStatusResponse,
  WorkerJobSummary,
  WorkerLogEntry,
} from "../types";
import {
  DEFAULT_BOARD_CHANNELS,
  getSlotAccent,
  isExcludedDefaultChannel,
} from "./MultiChannelLauncher";
import { StageBadge } from "./StageBadge";

const ARCHIVED_JOBS_STORAGE_KEY = "yt_story_lab_archived_jobs_v1";

type BoardFilter = "ready" | "in_progress" | "uploaded" | "all";

interface PublishBoardViewProps {
  jobs: JobListItem[];
  jobsLoading: boolean;
  queue: QueueSnapshotResponse | null;
  channels: CatalogChannelItem[];
  selectedChannels: string[];
  onSelectedChannelsChange: (next: string[]) => void;
  onRefreshJobs: () => Promise<void>;
  onRefreshQueue: () => Promise<void>;
  onOpenLauncher: () => void;
  onOpenThumbnailStudio: (jobId: string) => void;
  onOpenInspector: (jobId: string) => void;
}

interface LocalJobOverride {
  selectedThumbnailIndex?: number;
  thumbnailVersion?: number;
  thumbnailHook?: string;
  selectedTitleIndex?: number;
  titleOptions?: string[];
  title?: string;
}

function loadArchivedJobIds(): Set<string> {
  try {
    const raw = window.localStorage.getItem(ARCHIVED_JOBS_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        return new Set(parsed.filter((x): x is string => typeof x === "string"));
      }
    }
  } catch {
    // ignore
  }
  return new Set();
}

function saveArchivedJobIds(ids: Set<string>): void {
  try {
    window.localStorage.setItem(ARCHIVED_JOBS_STORAGE_KEY, JSON.stringify(Array.from(ids)));
  } catch {
    // ignore
  }
}

function formatDuration(sec: number | null): string {
  if (sec === null || Number.isNaN(sec)) return "—";
  if (sec < 60) return `${Math.round(sec)}s`;
  const total = Math.round(sec);
  const mins = Math.floor(total / 60);
  const rem = total % 60;
  return `${mins}:${String(rem).padStart(2, "0")}`;
}

function formatElapsed(startedAt: string | undefined, nowMs: number): string {
  if (!startedAt) return "00:00";
  const startMs = Date.parse(startedAt);
  if (Number.isNaN(startMs)) return "00:00";
  const sec = Math.max(0, Math.floor((nowMs - startMs) / 1000));
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function withVersionParam(url: string, version: number | null | undefined): string {
  if (!version) return url;
  const sep = url.includes("?") ? "&" : "?";
  // Reemplaza parámetro v existente si ya lo trae
  if (/[?&]v=\d+/.test(url)) {
    return url.replace(/([?&])v=\d+/, `$1v=${version}`);
  }
  return `${url}${sep}v=${version}`;
}

function isJobUploaded(job: JobListItem): boolean {
  return Boolean(job.youtube_video_id) || job.stages.uploaded === "done";
}

function isJobReady(job: JobListItem): boolean {
  return (
    !isJobUploaded(job) &&
    job.stages.video === "done" &&
    job.stages.packaging === "done" &&
    job.status !== "failed" &&
    job.status !== "running" &&
    job.status !== "queued"
  );
}

function classifyLogLine(entry: WorkerLogEntry): string {
  const line = entry.line;
  if (entry.stream === "stderr" || /\b(error|exception|traceback|failed|critical)\b/i.test(line)) {
    return "text-rose-300";
  }
  if (/\b(warn|warning|pausado|reintentando)\b/i.test(line)) {
    return "text-amber-300";
  }
  if (/(\d\/4\s+Etapa|Etapa\s+0[1-4]|Pipeline\s+completado)/i.test(line)) {
    return "text-indigo-300 font-semibold";
  }
  return "text-zinc-300";
}

const LANE_BADGE_STYLES: Record<string, string> = {
  gpu: "bg-violet-500/20 text-violet-200 border-violet-500/40",
  audio: "bg-cyan-500/20 text-cyan-200 border-cyan-500/40",
  render: "bg-amber-500/20 text-amber-200 border-amber-500/40",
  package: "bg-emerald-500/20 text-emerald-200 border-emerald-500/40",
};

const DEFAULT_EMPTY_LANES = [
  { lane_id: "gpu", label: "GPU", status: "idle", active_job: null, queued_count: 0 },
  { lane_id: "audio", label: "Audio", status: "idle", active_job: null, queued_count: 0 },
  { lane_id: "render", label: "Render", status: "idle", active_job: null, queued_count: 0 },
  { lane_id: "package", label: "Miniaturas", status: "idle", active_job: null, queued_count: 0 },
];

export function PublishBoardView({
  jobs,
  jobsLoading,
  queue,
  channels,
  selectedChannels,
  onSelectedChannelsChange,
  onRefreshJobs,
  onRefreshQueue,
  onOpenLauncher,
  onOpenThumbnailStudio,
  onOpenInspector,
}: PublishBoardViewProps) {
  const [filter, setFilter] = useState<BoardFilter>("ready");
  const [archivedIds, setArchivedIds] = useState<Set<string>>(() => loadArchivedJobIds());
  const [selectedJobIds, setSelectedJobIds] = useState<Set<string>>(() => new Set());
  const [localOverrides, setLocalOverrides] = useState<Record<string, LocalJobOverride>>({});

  // OAuth & cuota diaria
  const [authData, setAuthData] = useState<ChannelsAuthStatusResponse | null>(null);
  const [authStartingSlug, setAuthStartingSlug] = useState<string | null>(null);
  const [authDisconnectingSlug, setAuthDisconnectingSlug] = useState<string | null>(null);
  const [boardNotice, setBoardNotice] = useState<{ kind: "info" | "error"; text: string } | null>(
    null,
  );

  // Subida en lote y estado en vivo
  const [uploadsStatus, setUploadsStatus] = useState<UploadsStatusResponse | null>(null);
  const [dryRunUpload, setDryRunUpload] = useState<boolean>(false);
  const [uploadSubmitting, setUploadSubmitting] = useState<boolean>(false);
  const [showUploadHistory, setShowUploadHistory] = useState<boolean>(false);
  const hadActiveUploadsRef = useRef<boolean>(false);

  // Monitor compacto + logs SSE desplegables (filtrables por job)
  const [logsExpanded, setLogsExpanded] = useState<boolean>(false);
  const [selectedLogJobId, setSelectedLogJobId] = useState<string>("");
  const [sseLogs, setSseLogs] = useState<WorkerLogEntry[]>([]);
  const [sseConnected, setSseConnected] = useState<boolean>(false);
  const [queueBusy, setQueueBusy] = useState<boolean>(false);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());
  const logBoxRef = useRef<HTMLDivElement | null>(null);

  // Modal ligero de video
  const [previewVideoJob, setPreviewVideoJob] = useState<{
    job_id: string;
    title: string;
    video_url: string;
  } | null>(null);

  // Estado de botones por tarjeta
  const [pickingThumbKey, setPickingThumbKey] = useState<string | null>(null);
  const [savingTitleJobId, setSavingTitleJobId] = useState<string | null>(null);
  const [savedTitleJobId, setSavedTitleJobId] = useState<string | null>(null);
  const [titleDrafts, setTitleDrafts] = useState<Record<string, string>>({});
  const [approvingJobId, setApprovingJobId] = useState<string | null>(null);
  const [retryingJobId, setRetryingJobId] = useState<string | null>(null);
  const [downloadingPreviewJobId, setDownloadingPreviewJobId] = useState<string | null>(null);
  const [previewErrorByJob, setPreviewErrorByJob] = useState<Record<string, string>>({});

  const handleDownloadPreview2m = async (jobId: string) => {
    setDownloadingPreviewJobId(jobId);
    setPreviewErrorByJob((prev) => {
      if (!(jobId in prev)) return prev;
      const next = { ...prev };
      delete next[jobId];
      return next;
    });
    try {
      await downloadVideoPreview2m(jobId);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "No se pudo descargar el recorte de 2 minutos.";
      setPreviewErrorByJob((prev) => ({ ...prev, [jobId]: message }));
    } finally {
      setDownloadingPreviewJobId((current) => (current === jobId ? null : current));
    }
  };

  const loadAuthStatus = useCallback(async () => {
    try {
      const resp = await fetchChannelsAuthStatus();
      setAuthData(resp);
    } catch {
      // silent transient error
    }
  }, []);

  const loadUploadsStatus = useCallback(async () => {
    try {
      const resp = await fetchUploadsStatus();
      setUploadsStatus(resp);
      const hasOngoing = resp.active.length > 0 || resp.queued.length > 0;
      if (hadActiveUploadsRef.current && !hasOngoing) {
        // Acaba de terminar una tanda de subidas -> refrescar jobs y cuota
        void onRefreshJobs();
        void loadAuthStatus();
      }
      hadActiveUploadsRef.current = hasOngoing;
    } catch {
      // silent transient error
    }
  }, [onRefreshJobs, loadAuthStatus]);

  useEffect(() => {
    void loadAuthStatus();
    void loadUploadsStatus();
  }, [loadAuthStatus, loadUploadsStatus]);

  // Poll uploads status faster while uploads are active/queued
  const hasOngoingUploads =
    (uploadsStatus?.active.length ?? 0) > 0 || (uploadsStatus?.queued.length ?? 0) > 0;

  useEffect(() => {
    const delay = hasOngoingUploads ? 1800 : 8000;
    const timer = window.setInterval(() => {
      void loadUploadsStatus();
    }, delay);
    return () => window.clearInterval(timer);
  }, [hasOngoingUploads, loadUploadsStatus]);

  // Poll auth status while any channel has an active OAuth flow
  const hasRunningOAuth = useMemo(() => {
    return (authData?.channels ?? []).some((c) => c.auth_flow?.status === "running");
  }, [authData]);

  useEffect(() => {
    if (!hasRunningOAuth) return;
    const timer = window.setInterval(() => {
      void loadAuthStatus();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [hasRunningOAuth, loadAuthStatus]);

  // Escucha resultado instantáneo desde la ventana popup del callback OAuth
  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      const data = event.data as
        | {
            type?: string;
            ok?: boolean;
            channel_id?: string | null;
            message?: string;
            warning?: string | null;
            youtube_channel_title?: string | null;
            youtube_custom_url?: string | null;
          }
        | undefined;
      if (!data || data.type !== "yt_oauth_result") return;
      void loadAuthStatus();
      if (!data.ok) {
        setBoardNotice({
          kind: "error",
          text: data.message || "Error al vincular la cuenta de YouTube.",
        });
      } else if (data.warning) {
        setBoardNotice({
          kind: "error",
          text: `Canal conectado con advertencia: ${data.warning}`,
        });
      } else {
        const label =
          data.youtube_channel_title && data.youtube_custom_url
            ? `${data.youtube_channel_title} (${data.youtube_custom_url})`
            : data.youtube_channel_title || data.youtube_custom_url || data.channel_id || "YouTube";
        setBoardNotice({
          kind: "info",
          text: `✓ Canal vinculado correctamente: ${label}.`,
        });
      }
    };
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
  }, [loadAuthStatus]);

  // Reloj en vivo para los 4 carriles (GPU, Audio, Render, Miniaturas)
  const activeLanes = useMemo(() => {
    if (queue?.lanes && queue.lanes.length > 0) {
      return queue.lanes;
    }
    if (queue?.active_job) {
      return [
        {
          lane_id: queue.active_job.lane ?? "gpu",
          label: "GPU",
          status: queue.worker_status,
          active_job: queue.active_job,
          queued_count: queue.queued_jobs.length,
        },
        ...DEFAULT_EMPTY_LANES.slice(1),
      ];
    }
    return DEFAULT_EMPTY_LANES.map((lane) => ({
      ...lane,
      status: queue?.queue_paused ? "paused" : "idle",
    }));
  }, [queue]);

  const activeJobsList: WorkerJobSummary[] = useMemo(() => {
    if (queue?.active_jobs && queue.active_jobs.length > 0) {
      return queue.active_jobs;
    }
    return activeLanes
      .map((l) => l.active_job)
      .filter((j): j is WorkerJobSummary => j !== null);
  }, [queue, activeLanes]);

  const anyActiveJob: WorkerJobSummary | null = activeJobsList[0] ?? null;

  // Opciones de jobs filtrables en la consola SSE (activos + cola + recientes)
  const logJobOptions = useMemo(() => {
    const seen = new Set<string>();
    const options: Array<{ job_id: string; channel_id: string; tag: string }> = [];
    for (const j of activeJobsList) {
      if (seen.has(j.job_id)) continue;
      seen.add(j.job_id);
      options.push({
        job_id: j.job_id,
        channel_id: j.channel_id,
        tag: j.lane ? `${j.lane.toUpperCase()} · ${j.stage ?? "running"}` : "running",
      });
    }
    for (const q of queue?.queued_jobs ?? []) {
      if (seen.has(q.job_id)) continue;
      seen.add(q.job_id);
      options.push({
        job_id: q.job_id,
        channel_id: q.channel_id,
        tag: "en cola",
      });
    }
    for (const r of queue?.recent_jobs ?? []) {
      if (seen.has(r.job_id)) continue;
      seen.add(r.job_id);
      options.push({
        job_id: r.job_id,
        channel_id: r.channel_id,
        tag: r.status,
      });
    }
    return options;
  }, [activeJobsList, queue]);

  useEffect(() => {
    if (!anyActiveJob) return;
    const timer = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [anyActiveJob]);

  // SSE logs filtrados por el job seleccionado (o primer job activo / reciente por defecto)
  const sseTargetJobId = useMemo(() => {
    if (selectedLogJobId && logJobOptions.some((opt) => opt.job_id === selectedLogJobId)) {
      return selectedLogJobId;
    }
    return anyActiveJob?.job_id ?? queue?.recent_jobs?.[0]?.job_id ?? null;
  }, [selectedLogJobId, logJobOptions, anyActiveJob, queue]);

  useEffect(() => {
    if (!logsExpanded || !sseTargetJobId) {
      setSseConnected(false);
      return;
    }
    setSseLogs([]);
    const es = new EventSource(`/api/jobs/${encodeURIComponent(sseTargetJobId)}/events`);
    es.onopen = () => setSseConnected(true);
    es.addEventListener("log", (evt) => {
      try {
        const entry = JSON.parse((evt as MessageEvent).data) as WorkerLogEntry;
        setSseLogs((prev) => {
          const next = [...prev, entry];
          return next.length > 250 ? next.slice(next.length - 250) : next;
        });
      } catch {
        // ignore
      }
    });
    es.addEventListener("done", () => {
      setSseConnected(false);
      es.close();
      void onRefreshQueue();
      void onRefreshJobs();
    });
    es.onerror = () => setSseConnected(false);
    return () => {
      es.close();
      setSseConnected(false);
    };
  }, [logsExpanded, sseTargetJobId, onRefreshJobs, onRefreshQueue]);

  useEffect(() => {
    if (!logsExpanded || !logBoxRef.current) return;
    logBoxRef.current.scrollTop = logBoxRef.current.scrollHeight;
  }, [sseLogs, logsExpanded]);

  // Esc cierra modal de video
  useEffect(() => {
    if (!previewVideoJob) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setPreviewVideoJob(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [previewVideoJob]);

  // Mapas auxiliares
  const channelCatalogMap = useMemo(() => {
    const map = new Map<string, CatalogChannelItem>();
    for (const ch of channels) map.set(ch.slug, ch);
    return map;
  }, [channels]);

  const authByChannel = useMemo(() => {
    const map = new Map<string, ChannelAuthStatusItem>();
    for (const item of authData?.channels ?? []) {
      map.set(item.channel_id, item);
    }
    return map;
  }, [authData]);

  const uploadActiveByJob = useMemo(() => {
    const map = new Map<string, UploadQueueItemSnapshot>();
    for (const item of uploadsStatus?.active ?? []) map.set(item.job_id, item);
    for (const item of uploadsStatus?.queued ?? []) map.set(item.job_id, item);
    return map;
  }, [uploadsStatus]);

  const queuedWorkerIds = useMemo(() => {
    const set = new Set<string>();
    for (const q of queue?.queued_jobs ?? []) set.add(q.job_id);
    if (queue?.active_job) set.add(queue.active_job.job_id);
    for (const a of queue?.active_jobs ?? []) set.add(a.job_id);
    return set;
  }, [queue]);

  // Combinar jobs con overrides optimistas locales
  const mergedJobs = useMemo(() => {
    return jobs.map((job) => {
      const ov = localOverrides[job.job_id];
      if (!ov) return job;
      return {
        ...job,
        selected_thumbnail_index: ov.selectedThumbnailIndex ?? job.selected_thumbnail_index,
        thumbnail_version: ov.thumbnailVersion ?? job.thumbnail_version,
        thumbnail_hook: ov.thumbnailHook ?? job.thumbnail_hook,
        selected_title_index: ov.selectedTitleIndex ?? job.selected_title_index,
        title_options: ov.titleOptions ?? job.title_options,
        title: ov.title ?? job.title,
      };
    });
  }, [jobs, localOverrides]);

  const visibleJobsPool = useMemo(() => {
    const selectedSet = new Set(selectedChannels);
    return mergedJobs.filter(
      (j) => selectedSet.has(j.channel_id) && !archivedIds.has(j.job_id),
    );
  }, [mergedJobs, selectedChannels, archivedIds]);

  const filterCounts = useMemo(() => {
    let ready = 0;
    let inProgress = 0;
    let uploaded = 0;
    for (const j of visibleJobsPool) {
      if (isJobUploaded(j)) {
        uploaded++;
      } else if (isJobReady(j)) {
        ready++;
      } else {
        inProgress++;
      }
    }
    return {
      ready,
      in_progress: inProgress,
      uploaded,
      all: visibleJobsPool.length,
    };
  }, [visibleJobsPool]);

  const matchesFilter = useCallback(
    (job: JobListItem): boolean => {
      if (filter === "all") return true;
      if (filter === "uploaded") return isJobUploaded(job);
      if (filter === "ready") return isJobReady(job);
      // in_progress
      return !isJobUploaded(job) && !isJobReady(job);
    },
    [filter],
  );

  // Handlers de acciones
  const handleToggleQueuePause = async () => {
    setQueueBusy(true);
    try {
      if (queue?.queue_paused) {
        await resumeQueue();
      } else {
        await pauseQueue();
      }
      await onRefreshQueue();
    } catch (err) {
      setBoardNotice({
        kind: "error",
        text: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setQueueBusy(false);
    }
  };

  const handleCancelActiveJob = async (jobId: string) => {
    if (!window.confirm(`¿Cancelar el job en ejecución ${jobId}?`)) return;
    setQueueBusy(true);
    try {
      await cancelQueueJob(jobId);
      await onRefreshQueue();
      await onRefreshJobs();
    } catch (err) {
      setBoardNotice({
        kind: "error",
        text: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setQueueBusy(false);
    }
  };

  const handleStartOAuth = async (slug: string, force = false) => {
    setAuthStartingSlug(slug);
    setBoardNotice(null);
    try {
      const resp = await startChannelOAuth(slug, { force });
      const popup = window.open(
        resp.auth_url,
        `yt_oauth_${slug}`,
        "width=560,height=720,menubar=no,toolbar=no,status=no",
      );
      if (!popup) {
        setBoardNotice({
          kind: "error",
          text: `El navegador bloqueó el popup de Google para ${slug}. Habilitá popups para este sitio y volvé a intentar.`,
        });
      } else {
        popup.focus();
        setBoardNotice({
          kind: "info",
          text: `Elegí la Cuenta de Marca correspondiente a ${slug} en la ventana de Google (timeout ${resp.timeout_sec}s).`,
        });
      }
      await loadAuthStatus();
    } catch (err) {
      setBoardNotice({
        kind: "error",
        text: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setAuthStartingSlug(null);
    }
  };

  const handleDisconnectOAuth = async (slug: string, connectedLabel?: string) => {
    const label = connectedLabel ? `${slug} (${connectedLabel})` : slug;
    if (!window.confirm(`¿Desconectar la cuenta de YouTube vinculada a ${label}?`)) {
      return;
    }
    setAuthDisconnectingSlug(slug);
    setBoardNotice(null);
    try {
      await disconnectChannelOAuth(slug);
      setBoardNotice({
        kind: "info",
        text: `Canal ${slug} desconectado de YouTube.`,
      });
      await loadAuthStatus();
    } catch (err) {
      setBoardNotice({
        kind: "error",
        text: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setAuthDisconnectingSlug(null);
    }
  };

  const handlePickThumbnail = async (job: JobListItem, variantIndex: 0 | 1 | 2) => {
    const key = `${job.job_id}:${variantIndex}`;
    setPickingThumbKey(key);
    setBoardNotice(null);

    // Resaltado optimista instantáneo
    setLocalOverrides((prev) => ({
      ...prev,
      [job.job_id]: {
        ...prev[job.job_id],
        selectedThumbnailIndex: variantIndex,
      },
    }));

    try {
      const res = await pickThumbnailVariant(job.job_id, variantIndex);
      setLocalOverrides((prev) => ({
        ...prev,
        [job.job_id]: {
          ...prev[job.job_id],
          selectedThumbnailIndex: res.selected_thumbnail_index,
          thumbnailHook: res.thumbnail_hook,
          thumbnailVersion: res.thumbnail_version,
        },
      }));
    } catch (err) {
      setBoardNotice({
        kind: "error",
        text: `Error al seleccionar miniatura en ${job.job_id}: ${
          err instanceof Error ? err.message : String(err)
        }`,
      });
      void onRefreshJobs();
    } finally {
      setPickingThumbKey(null);
    }
  };

  const handleSelectTitleOption = async (job: JobListItem, nextIndex: number) => {
    const options = job.title_options ?? [];
    const chosenTitle = options[nextIndex] ?? job.title ?? "";
    setTitleDrafts((prev) => ({ ...prev, [job.job_id]: chosenTitle }));
    setLocalOverrides((prev) => ({
      ...prev,
      [job.job_id]: {
        ...prev[job.job_id],
        selectedTitleIndex: nextIndex,
        title: chosenTitle,
      },
    }));

    setSavingTitleJobId(job.job_id);
    try {
      const updated = await patchJobMetadata(job.job_id, {
        selected_title_index: nextIndex,
      });
      setLocalOverrides((prev) => ({
        ...prev,
        [job.job_id]: {
          ...prev[job.job_id],
          selectedTitleIndex: updated.selected_title_index,
          titleOptions: updated.title_options,
          title: updated.title_options[updated.selected_title_index] ?? chosenTitle,
        },
      }));
      setSavedTitleJobId(job.job_id);
      window.setTimeout(() => {
        setSavedTitleJobId((cur) => (cur === job.job_id ? null : cur));
      }, 1400);
    } catch (err) {
      setBoardNotice({
        kind: "error",
        text: `No se pudo cambiar el título de ${job.job_id}: ${
          err instanceof Error ? err.message : String(err)
        }`,
      });
    } finally {
      setSavingTitleJobId(null);
    }
  };

  const handleSaveInlineTitle = async (job: JobListItem) => {
    const raw = (titleDrafts[job.job_id] ?? job.title ?? "").trim();
    if (!raw) return;
    if (raw.length > 100) {
      setBoardNotice({
        kind: "error",
        text: `El título de ${job.job_id} supera los 100 caracteres (${raw.length}/100).`,
      });
      return;
    }

    const idx = job.selected_title_index ?? 0;
    setSavingTitleJobId(job.job_id);
    setBoardNotice(null);
    try {
      const updated = await patchJobMetadata(job.job_id, {
        selected_title_index: idx,
        selected_title: raw,
      });
      setLocalOverrides((prev) => ({
        ...prev,
        [job.job_id]: {
          ...prev[job.job_id],
          selectedTitleIndex: updated.selected_title_index,
          titleOptions: updated.title_options,
          title: updated.title_options[updated.selected_title_index] ?? raw,
        },
      }));
      setTitleDrafts((prev) => {
        const copy = { ...prev };
        delete copy[job.job_id];
        return copy;
      });
      setSavedTitleJobId(job.job_id);
      window.setTimeout(() => {
        setSavedTitleJobId((cur) => (cur === job.job_id ? null : cur));
      }, 1500);
    } catch (err) {
      setBoardNotice({
        kind: "error",
        text: `Error guardando título de ${job.job_id}: ${
          err instanceof Error ? err.message : String(err)
        }`,
      });
    } finally {
      setSavingTitleJobId(null);
    }
  };

  const handleArchiveJob = (jobId: string) => {
    setArchivedIds((prev) => {
      const next = new Set(prev);
      next.add(jobId);
      saveArchivedJobIds(next);
      return next;
    });
    setSelectedJobIds((prev) => {
      if (!prev.has(jobId)) return prev;
      const next = new Set(prev);
      next.delete(jobId);
      return next;
    });
  };

  const handleRestoreArchived = () => {
    const empty = new Set<string>();
    setArchivedIds(empty);
    saveArchivedJobIds(empty);
  };

  const handleToggleSelectJob = (jobId: string) => {
    setSelectedJobIds((prev) => {
      const next = new Set(prev);
      if (next.has(jobId)) next.delete(jobId);
      else next.add(jobId);
      return next;
    });
  };

  const handleApproveScript = async (jobId: string) => {
    setApprovingJobId(jobId);
    setBoardNotice(null);
    try {
      await approveJobScript(jobId);
      await onRefreshQueue();
      await onRefreshJobs();
    } catch (err) {
      setBoardNotice({
        kind: "error",
        text: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setApprovingJobId(null);
    }
  };

  const handleRetryJob = async (jobId: string) => {
    setRetryingJobId(jobId);
    setBoardNotice(null);
    try {
      const res = await retryJob(jobId);
      setBoardNotice({
        kind: "info",
        text: `Job ${jobId} reencolado desde ${res.from_stage} (reutilizando etapas ya completadas).`,
      });
      await onRefreshQueue();
      await onRefreshJobs();
    } catch (err) {
      setBoardNotice({
        kind: "error",
        text: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setRetryingJobId(null);
    }
  };

  // Selección para barra flotante
  const selectedJobsList = useMemo(() => {
    return mergedJobs.filter((j) => selectedJobIds.has(j.job_id));
  }, [mergedJobs, selectedJobIds]);

  const selectedChannelsCount = useMemo(() => {
    return new Set(selectedJobsList.map((j) => j.channel_id)).size;
  }, [selectedJobsList]);

  const handleBatchUpload = async () => {
    if (selectedJobsList.length === 0 || uploadSubmitting) return;
    setUploadSubmitting(true);
    setBoardNotice(null);
    try {
      const items = selectedJobsList.map((job) => {
        const editedTitle = titleDrafts[job.job_id]?.trim();
        const hasVariants = (job.thumbnail_variants?.length ?? 0) > 0;
        return {
          job_id: job.job_id,
          title: editedTitle || job.title || undefined,
          title_index: job.selected_title_index ?? 0,
          thumbnail_variant_index: hasVariants ? (job.selected_thumbnail_index ?? 0) : undefined,
        };
      });

      const resp = await enqueueBatchUploads({
        items,
        dry_run: dryRunUpload,
      });

      setSelectedJobIds(new Set());
      setShowUploadHistory(true);
      setBoardNotice({
        kind: "info",
        text: `${resp.count} ${resp.count === 1 ? "video encolado" : "videos encolados"} para subida (${
          resp.dry_run ? "Dry Run" : "Privados en YouTube"
        }).`,
      });
      await loadUploadsStatus();
    } catch (err) {
      setBoardNotice({
        kind: "error",
        text:
          err instanceof ApiRequestError
            ? err.message
            : err instanceof Error
              ? err.message
              : String(err),
      });
    } finally {
      setUploadSubmitting(false);
    }
  };

  const handleChangeColumnChannel = (slotIdx: number, nextSlug: string) => {
    const next = [...selectedChannels];
    next[slotIdx] = nextSlug;
    onSelectedChannelsChange(next);
  };

  const handleAddColumn = () => {
    const used = new Set(selectedChannels);
    const activeUnused = channels.find(
      (ch) => !isExcludedDefaultChannel(ch.slug) && !used.has(ch.slug),
    );
    const anyUnused = channels.find((ch) => !used.has(ch.slug));
    const fallback = channels[0];
    const nextSlug = activeUnused?.slug ?? anyUnused?.slug ?? fallback?.slug;
    if (!nextSlug) return;
    onSelectedChannelsChange([...selectedChannels, nextSlug]);
  };

  const handleResetDefaultColumns = () => {
    onSelectedChannelsChange([...DEFAULT_BOARD_CHANNELS]);
  };

  const isCustomColumnLayout =
    selectedChannels.length !== DEFAULT_BOARD_CHANNELS.length ||
    selectedChannels.some((slug, idx) => slug !== DEFAULT_BOARD_CHANNELS[idx]);

  const handleRemoveColumn = (slotIdx: number) => {
    if (selectedChannels.length <= 1) return;
    onSelectedChannelsChange(selectedChannels.filter((_, idx) => idx !== slotIdx));
  };

  const boardGridClass = useMemo(() => {
    const count = selectedChannels.length;
    if (count <= 1) return "grid-cols-1";
    if (count === 2) return "grid-cols-1 lg:grid-cols-2";
    if (count === 3) return "grid-cols-1 md:grid-cols-2 xl:grid-cols-3";
    if (count === 4) return "grid-cols-1 md:grid-cols-2 2xl:grid-cols-4";
    return "grid-cols-1 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4";
  }, [selectedChannels.length]);

  const recentUploads = (uploadsStatus?.history ?? []).slice(0, 6);
  const showFloatingBar =
    selectedJobsList.length > 0 ||
    hasOngoingUploads ||
    (showUploadHistory && recentUploads.length > 0);

  return (
    <div className={`space-y-4 ${showFloatingBar ? "pb-36" : "pb-8"}`}>
      {/* 1. Barra superior compacta de Monitor en Vivo + CTA "+ Generar Lote" */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/75 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3">
          {/* Estado de los 4 carriles en vivo (GPU, Audio, Render, Miniaturas) */}
          <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2.5">
            <div className="flex items-center gap-2">
              <span
                className={`h-2.5 w-2.5 shrink-0 rounded-full ${
                  anyActiveJob
                    ? "bg-amber-400 animate-pulse"
                    : queue?.queue_paused
                      ? "bg-amber-500"
                      : "bg-emerald-400"
                }`}
              />
              <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                Carriles
              </span>
            </div>

            <div className="grid min-w-0 flex-1 grid-cols-2 gap-2 lg:grid-cols-4">
              {activeLanes.map((lane) => {
                const job = lane.active_job;
                const badgeStyle =
                  LANE_BADGE_STYLES[lane.lane_id] ??
                  "bg-amber-500/15 text-amber-300 border-amber-500/30";
                const qCount = lane.queued_count ?? 0;

                if (!job) {
                  return (
                    <div
                      key={lane.lane_id}
                      className="flex items-center justify-between gap-2 rounded-lg border border-zinc-800/90 bg-zinc-950/70 px-2.5 py-1.5 text-[11px]"
                    >
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span
                          className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${badgeStyle}`}
                        >
                          {lane.label}
                        </span>
                        <span className="truncate text-zinc-500">
                          {lane.status === "paused" ? "pausado" : "libre"}
                        </span>
                      </div>
                      {qCount > 0 && (
                        <span className="shrink-0 rounded-full bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
                          +{qCount}
                        </span>
                      )}
                    </div>
                  );
                }

                const pct = Math.min(100, Math.max(5, job.progress_pct ?? 10));
                const isSelectedLog = logsExpanded && sseTargetJobId === job.job_id;
                return (
                  <div
                    key={lane.lane_id}
                    onClick={() => {
                      setSelectedLogJobId(job.job_id);
                      setLogsExpanded(true);
                    }}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        setSelectedLogJobId(job.job_id);
                        setLogsExpanded(true);
                      }
                    }}
                    title={`Click para ver logs SSE de ${job.job_id} (${job.channel_id})`}
                    className={`flex cursor-pointer items-center gap-2 rounded-lg border px-2.5 py-1.5 transition-colors ${
                      isSelectedLog
                        ? "border-indigo-400/70 bg-indigo-950/30"
                        : "border-amber-500/35 bg-zinc-950/90 hover:border-amber-400/60"
                    }`}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-1.5 text-[11px]">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span
                            className={`shrink-0 rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${badgeStyle}`}
                          >
                            {lane.label}
                          </span>
                          <span className="font-mono font-semibold text-zinc-100 truncate">
                            {job.channel_id}
                          </span>
                        </div>
                        <span className="shrink-0 font-mono text-[10px] text-amber-200 tabular-nums">
                          {formatElapsed(job.started_at, nowMs)}
                        </span>
                      </div>
                      <div className="mt-0.5 flex items-center justify-between gap-1.5 text-[10px] text-zinc-400">
                        <span className="font-mono truncate">{job.job_id}</span>
                        <span className="shrink-0 font-mono text-zinc-500">
                          {job.stage ?? "running"}
                          {qCount > 0 ? ` · +${qCount}` : ""}
                        </span>
                      </div>
                      <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-zinc-800">
                        <div
                          className="h-full bg-gradient-to-r from-indigo-500 to-amber-400 transition-all duration-300"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleCancelActiveJob(job.job_id);
                      }}
                      disabled={queueBusy}
                      title={`Detener ${job.job_id}`}
                      className="shrink-0 rounded border border-rose-500/30 bg-rose-950/40 px-1.5 py-1 text-[10px] font-medium text-rose-300 hover:bg-rose-900/50 disabled:opacity-50"
                    >
                      ✕
                    </button>
                  </div>
                );
              })}
            </div>

            {(queue?.queued_jobs?.length ?? 0) > 0 && (
              <span className="rounded-full border border-indigo-500/35 bg-indigo-500/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-200">
                +{queue?.queued_jobs.length} en cola
              </span>
            )}
          </div>

          {/* Controles rápidos de monitor + botón prominente + Generar Lote */}
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void handleToggleQueuePause()}
              disabled={queueBusy}
              className={`rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors disabled:opacity-50 ${
                queue?.queue_paused
                  ? "border-emerald-500/40 bg-emerald-600/20 text-emerald-200 hover:bg-emerald-600/30"
                  : "border-zinc-700 bg-zinc-800/80 text-zinc-200 hover:bg-zinc-700"
              }`}
            >
              {queue?.queue_paused ? "▶ Reanudar" : "⏸ Pausar"}
            </button>

            <button
              type="button"
              onClick={() => setLogsExpanded((prev) => !prev)}
              className={`rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                logsExpanded
                  ? "border-indigo-500/50 bg-indigo-500/15 text-indigo-200"
                  : "border-zinc-700 bg-zinc-800/80 text-zinc-300 hover:bg-zinc-700"
              }`}
            >
              {logsExpanded ? "▾ Ocultar logs SSE" : "▸ Logs SSE"}
            </button>

            <button
              type="button"
              onClick={onOpenLauncher}
              className="inline-flex items-center gap-1.5 rounded-md bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white shadow-sm shadow-indigo-950/50 hover:bg-indigo-500"
            >
              <span className="text-sm leading-none">+</span>
              Generar Lote
            </button>
          </div>
        </div>

        {/* Consola SSE desplegable (filtrable por job) */}
        {logsExpanded && (
          <div className="border-t border-zinc-800 bg-zinc-950/95 px-4 py-2.5">
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`h-2 w-2 rounded-full ${
                    sseConnected ? "bg-emerald-400 animate-pulse" : "bg-zinc-600"
                  }`}
                />
                <span className="font-mono text-zinc-400">Logs SSE:</span>
                {logJobOptions.length > 0 ? (
                  <select
                    value={sseTargetJobId ?? ""}
                    onChange={(e) => setSelectedLogJobId(e.target.value)}
                    aria-label="Filtrar logs SSE por job"
                    className="rounded border border-zinc-700 bg-zinc-900 px-2 py-0.5 font-mono text-[11px] text-zinc-200 focus:border-indigo-500 focus:outline-none"
                  >
                    {logJobOptions.map((opt) => (
                      <option key={opt.job_id} value={opt.job_id}>
                        {opt.job_id} · {opt.channel_id} ({opt.tag})
                      </option>
                    ))}
                  </select>
                ) : (
                  <span className="font-mono text-zinc-500">(sin job activo)</span>
                )}
              </div>
              {sseTargetJobId && (
                <button
                  type="button"
                  onClick={() => onOpenInspector(sseTargetJobId)}
                  className="text-indigo-400 hover:text-indigo-300"
                >
                  Abrir en Inspector →
                </button>
              )}
            </div>
            <div
              ref={logBoxRef}
              className="h-44 overflow-y-auto rounded border border-zinc-800/90 bg-black/50 p-2.5 font-mono text-[11px] leading-relaxed"
            >
              {sseLogs.length === 0 ? (
                <p className="text-zinc-600">
                  {sseTargetJobId
                    ? "Conectado. Esperando líneas del worker..."
                    : "No hay ningún job reciente para mostrar logs."}
                </p>
              ) : (
                sseLogs.map((entry, idx) => (
                  <div
                    key={`${idx}-${entry.timestamp ?? "na"}`}
                    className={`whitespace-pre-wrap break-words ${classifyLogLine(entry)}`}
                  >
                    {entry.lane && (
                      <span className="mr-1.5 rounded bg-zinc-800 px-1 py-0.5 text-[10px] uppercase text-zinc-300">
                        {entry.lane}
                      </span>
                    )}
                    {entry.line}
                  </div>
                ))
              )}
            </div>
          </div>
        )}
      </section>

      {/* Banner de feedback rápido */}
      {boardNotice && (
        <div
          className={`flex items-center justify-between gap-3 rounded-lg border px-4 py-2.5 text-xs ${
            boardNotice.kind === "error"
              ? "border-rose-500/40 bg-rose-950/40 text-rose-200"
              : "border-indigo-500/40 bg-indigo-950/40 text-indigo-200"
          }`}
        >
          <span>{boardNotice.text}</span>
          <button
            type="button"
            onClick={() => setBoardNotice(null)}
            className="shrink-0 text-zinc-400 hover:text-zinc-100"
          >
            ✕
          </button>
        </div>
      )}

      {/* 2. Filtros rápidos + selector de canales sincronizado */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900/70 p-1">
          {(
            [
              { id: "ready", label: "Listos", count: filterCounts.ready },
              { id: "in_progress", label: "En proceso", count: filterCounts.in_progress },
              { id: "uploaded", label: "Subidos", count: filterCounts.uploaded },
              { id: "all", label: "Todos", count: filterCounts.all },
            ] as const
          ).map((tab) => {
            const active = filter === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilter(tab.id)}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                  active
                    ? "bg-indigo-600 text-white shadow-xs"
                    : "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
                }`}
              >
                <span>{tab.label}</span>
                <span
                  className={`rounded-full px-1.5 py-0.5 font-mono text-[10px] tabular-nums ${
                    active ? "bg-indigo-500/60 text-white" : "bg-zinc-800 text-zinc-400"
                  }`}
                >
                  {tab.count}
                </span>
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {archivedIds.size > 0 && (
            <button
              type="button"
              onClick={handleRestoreArchived}
              className="rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-[11px] text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
            >
              Restaurar archivados ({archivedIds.size})
            </button>
          )}
          {isCustomColumnLayout && (
            <button
              type="button"
              onClick={handleResetDefaultColumns}
              title="Restablecer las 4 columnas por defecto"
              className="rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-[11px] text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
            >
              ↺ 4 por defecto
            </button>
          )}
          <button
            type="button"
            onClick={handleAddColumn}
            disabled={channels.length === 0}
            title="Agregar una columna de canal al tablero"
            className="rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-300 hover:border-indigo-500/50 hover:bg-zinc-800 hover:text-indigo-200 disabled:opacity-50"
          >
            + Agregar columna
          </button>
          <button
            type="button"
            onClick={() => {
              void onRefreshJobs();
              void onRefreshQueue();
              void loadAuthStatus();
              void loadUploadsStatus();
            }}
            disabled={jobsLoading}
            className="rounded-md border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800 disabled:opacity-50"
          >
            {jobsLoading ? "Actualizando..." : "↻ Actualizar"}
          </button>
        </div>
      </div>

      {/* 3. Layout dinámico de N Columnas Paralelas (1 por canal) */}
      <div className={`grid gap-4 ${boardGridClass}`}>
        {selectedChannels.map((slug, slotIdx) => {
          const colStyle = getSlotAccent(slotIdx, slug);
          const catalogInfo = channelCatalogMap.get(slug);
          const authInfo = authByChannel.get(slug);
          const quotaInfo = uploadsStatus?.quota_summary?.channels?.[slug];

          const uploadsToday = quotaInfo?.uploads_today ?? authInfo?.uploads_today ?? 0;
          const dailyLimit = quotaInfo?.daily_limit_estimate ?? authInfo?.daily_limit_estimate ?? 6;
          const remainingToday = quotaInfo?.remaining_today ?? authInfo?.remaining_today ?? Math.max(0, dailyLimit - uploadsToday);
          const sharedWith = quotaInfo?.shared_quota_channels ?? authInfo?.shared_quota_channels ?? [];
          const quotaUnits = quotaInfo?.quota_units_today ?? authInfo?.quota_units_today ?? 0;

          const quotaTooltip =
            sharedWith.length > 0
              ? `Cuota compartida con: ${sharedWith.join(", ")} (mismo proyecto GCP) · ${quotaUnits.toLocaleString()}/10,000 u hoy`
              : `Cuota diaria de YouTube (proyecto independiente) · ${quotaUnits.toLocaleString()}/10,000 u hoy`;

          const quotaClasses =
            remainingToday === 0
              ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
              : remainingToday <= 2
                ? "border-amber-500/40 bg-amber-500/15 text-amber-300"
                : "border-emerald-500/35 bg-emerald-500/10 text-emerald-300";

          const colJobs = mergedJobs.filter(
            (j) => j.channel_id === slug && !archivedIds.has(j.job_id) && matchesFilter(j),
          );

          const readySelectableInCol = colJobs.filter(
            (j) => isJobReady(j) && !uploadActiveByJob.has(j.job_id),
          );
          const allReadySelected =
            readySelectableInCol.length > 0 &&
            readySelectableInCol.every((j) => selectedJobIds.has(j.job_id));

          const toggleSelectColumnReady = () => {
            setSelectedJobIds((prev) => {
              const next = new Set(prev);
              if (allReadySelected) {
                for (const j of readySelectableInCol) next.delete(j.job_id);
              } else {
                for (const j of readySelectableInCol) next.add(j.job_id);
              }
              return next;
            });
          };

          const oauthRunning = authInfo?.auth_flow?.status === "running" || authStartingSlug === slug;
          const oauthDisconnecting = authDisconnectingSlug === slug;
          const oauthStatus = authInfo?.status ?? "needs_auth";
          const connectedYtTitle = authInfo?.youtube_channel_title?.trim() || null;
          const connectedYtHandle = authInfo?.youtube_custom_url?.trim() || null;
          const connectedBadgeLabel =
            connectedYtTitle && connectedYtHandle
              ? `${connectedYtTitle} (${connectedYtHandle})`
              : connectedYtTitle || connectedYtHandle || "Conectado";
          const oauthFlowError =
            authInfo?.auth_flow?.status === "failed" ? authInfo.auth_flow.error : null;

          return (
            <section
              key={`${slotIdx}-${slug}`}
              className={`flex min-h-[460px] flex-col rounded-xl border border-zinc-800 border-t-2 ${colStyle.headerBorder} bg-zinc-900/45`}
            >
              {/* Header de columna */}
              <div className="space-y-2.5 border-b border-zinc-800/90 bg-zinc-900/80 p-3.5 rounded-t-xl">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 flex-1 items-center gap-2">
                    <span className={`h-2 w-2 shrink-0 rounded-full ${colStyle.dot}`} />
                    <select
                      value={slug}
                      onChange={(e) => handleChangeColumnChannel(slotIdx, e.target.value)}
                      aria-label={`Canal de columna ${slotIdx + 1}`}
                      className="min-w-0 flex-1 truncate rounded border border-zinc-800 bg-zinc-950/90 px-2 py-1 text-xs font-semibold text-zinc-100 focus:border-indigo-500 focus:outline-none"
                    >
                      {channels.map((ch) => (
                        <option key={ch.slug} value={ch.slug}>
                          {ch.config.name}
                        </option>
                      ))}
                      {!catalogInfo && <option value={slug}>{slug}</option>}
                    </select>
                  </div>

                  {/* Badge cuota diaria X/6 hoy + botón quitar columna */}
                  <div className="flex shrink-0 items-center gap-1.5">
                    <span
                      title={quotaTooltip}
                      className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold cursor-help ${quotaClasses}`}
                    >
                      <span>
                        {uploadsToday}/{dailyLimit} hoy
                      </span>
                      {sharedWith.length > 0 && (
                        <span className="opacity-80" aria-label="Cuota compartida">
                          ⇄
                        </span>
                      )}
                    </span>

                    {selectedChannels.length > 1 && (
                      <button
                        type="button"
                        onClick={() => handleRemoveColumn(slotIdx)}
                        title="Quitar columna del tablero"
                        aria-label={`Quitar columna ${slotIdx + 1}`}
                        className="rounded border border-transparent px-1.5 py-0.5 text-[11px] text-zinc-500 hover:border-zinc-700 hover:bg-zinc-800 hover:text-zinc-200"
                      >
                        ✕
                      </button>
                    )}
                  </div>
                </div>

                {/* Fila secundaria: slug + semáforo OAuth + seleccionar listos */}
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                    <span className="font-mono text-[10px] text-zinc-500">{slug}</span>

                    {/* Semáforo OAuth */}
                    {oauthRunning ? (
                      <div className="inline-flex items-center gap-1">
                        <span className="inline-flex items-center gap-1 rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[10px] font-medium text-amber-200 animate-pulse">
                          <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />
                          Autorizando...
                        </span>
                        <button
                          type="button"
                          onClick={() => void handleStartOAuth(slug, true)}
                          title="Reabrir ventana de autorización de Google"
                          className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 text-[10px] text-zinc-300 hover:border-amber-500/50 hover:text-amber-200"
                        >
                          ↻
                        </button>
                      </div>
                    ) : oauthStatus === "connected" ? (
                      <div className="inline-flex max-w-full items-center gap-1">
                        <span
                          title={
                            authInfo?.youtube_channel_id
                              ? `Conectado a ${connectedBadgeLabel} · ID: ${authInfo.youtube_channel_id}`
                              : "OAuth conectado y válido para YouTube Data API"
                          }
                          className="inline-flex max-w-[230px] items-center gap-1 truncate rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-200"
                        >
                          <span className="shrink-0 text-emerald-400">✓</span>
                          <span className="truncate">{connectedBadgeLabel}</span>
                        </span>
                        <button
                          type="button"
                          onClick={() => void handleStartOAuth(slug, true)}
                          disabled={oauthDisconnecting}
                          title="Reconectar o cambiar Cuenta de Marca de este canal"
                          aria-label={`Reconectar ${slug}`}
                          className="rounded border border-zinc-800 bg-zinc-950/70 px-1.5 py-0.5 text-[10px] text-zinc-400 hover:border-indigo-500/40 hover:text-indigo-200 disabled:opacity-50"
                        >
                          ↻
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleDisconnectOAuth(slug, connectedBadgeLabel)}
                          disabled={oauthDisconnecting}
                          title="Desconectar este canal de YouTube"
                          aria-label={`Desconectar ${slug}`}
                          className="rounded border border-zinc-800 bg-zinc-950/70 px-1.5 py-0.5 text-[10px] text-zinc-400 hover:border-rose-500/40 hover:text-rose-300 disabled:opacity-50"
                        >
                          {oauthDisconnecting ? "…" : "×"}
                        </button>
                      </div>
                    ) : oauthStatus === "expired" ? (
                      <div className="inline-flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => void handleStartOAuth(slug, true)}
                          title={authInfo?.error ?? "Token expirado. Clic para reconectar."}
                          className="inline-flex items-center gap-1 rounded border border-amber-500/50 bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold text-amber-200 hover:bg-amber-500/25"
                        >
                          <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />
                          Token expirado · Reconectar
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleDisconnectOAuth(slug)}
                          disabled={oauthDisconnecting}
                          title="Desconectar token expirado"
                          aria-label={`Desconectar ${slug}`}
                          className="rounded border border-zinc-800 bg-zinc-950/70 px-1.5 py-0.5 text-[10px] text-zinc-400 hover:border-rose-500/40 hover:text-rose-300 disabled:opacity-50"
                        >
                          ×
                        </button>
                      </div>
                    ) : oauthStatus === "missing_secret" || oauthStatus === "missing_client_secret" ? (
                      <button
                        type="button"
                        onClick={() => void handleStartOAuth(slug)}
                        title={
                          authInfo?.error ??
                          `Falta credentials/client_secret.json (o credentials/${slug}_client_secret.json)`
                        }
                        className="inline-flex items-center gap-1 rounded border border-rose-500/40 bg-rose-500/10 px-2 py-0.5 text-[10px] font-medium text-rose-300 hover:bg-rose-500/20"
                      >
                        <span className="h-1.5 w-1.5 rounded-full bg-rose-400" />
                        Sin secret
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => void handleStartOAuth(slug)}
                        title={authInfo?.error ?? "Conectar Cuenta de Marca de YouTube vía OAuth"}
                        className="inline-flex items-center gap-1 rounded border border-indigo-500/40 bg-indigo-500/15 px-2 py-0.5 text-[10px] font-semibold text-indigo-200 hover:bg-indigo-500/25"
                      >
                        + Conectar
                      </button>
                    )}
                  </div>

                  {readySelectableInCol.length > 0 && (
                    <button
                      type="button"
                      onClick={toggleSelectColumnReady}
                      className="text-[10px] font-medium text-zinc-400 hover:text-indigo-300"
                    >
                      {allReadySelected
                        ? "Quitar selección"
                        : `Seleccionar listos (${readySelectableInCol.length})`}
                    </button>
                  )}
                </div>

                {authInfo?.handle_mismatch && authInfo.handle_warning && (
                  <div className="rounded-md border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-[11px] leading-snug text-amber-200">
                    ⚠ {authInfo.handle_warning}
                  </div>
                )}

                {oauthFlowError && (
                  <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-2.5 py-1.5 text-[11px] leading-snug text-rose-200">
                    ✕ {oauthFlowError}
                  </div>
                )}
              </div>

              {/* Lista de tarjetas de la columna */}
              <div className="flex-1 space-y-3 p-3">
                {colJobs.length === 0 ? (
                  <div className="flex h-40 flex-col items-center justify-center rounded-lg border border-dashed border-zinc-800/90 px-4 text-center">
                    <p className="text-xs text-zinc-500">
                      {filter === "ready"
                        ? "No hay videos listos en este canal."
                        : filter === "in_progress"
                          ? "Sin videos en proceso."
                          : filter === "uploaded"
                            ? "Aún no hay videos subidos."
                            : "Sin videos registrados."}
                    </p>
                    {filter === "ready" && (
                      <button
                        type="button"
                        onClick={onOpenLauncher}
                        className="mt-2 text-[11px] font-medium text-indigo-400 hover:text-indigo-300"
                      >
                        + Generar lote para este canal
                      </button>
                    )}
                  </div>
                ) : (
                  colJobs.map((job) => {
                    const ready = isJobReady(job);
                    const uploaded = isJobUploaded(job);
                    const activeUpload = uploadActiveByJob.get(job.job_id);
                    const isSelected = selectedJobIds.has(job.job_id);
                    const variants = job.thumbnail_variants ?? [];
                    const selectedVariantIdx = job.selected_thumbnail_index ?? 0;
                    const titleOptions = job.title_options ?? [];
                    const selectedTitleIdx = job.selected_title_index ?? 0;
                    const persistedTitle =
                      titleOptions[selectedTitleIdx] ?? job.title ?? "";
                    const draftTitle = titleDrafts[job.job_id] ?? persistedTitle;
                    const isTitleDirty =
                      titleDrafts[job.job_id] !== undefined &&
                      titleDrafts[job.job_id].trim() !== persistedTitle.trim();
                    const isWorkerRunning =
                      queue?.active_job?.job_id === job.job_id || job.status === "running";
                    const isWorkerQueued =
                      !isWorkerRunning &&
                      (queuedWorkerIds.has(job.job_id) || job.status === "queued");

                    return (
                      <article
                        key={job.job_id}
                        className={`rounded-lg border bg-zinc-950/85 p-3 space-y-2.5 transition-colors ${
                          isSelected
                            ? "border-indigo-500/70 ring-1 ring-indigo-500/35"
                            : "border-zinc-800/90 hover:border-zinc-700/90"
                        }`}
                      >
                        {/* Cabecera de la tarjeta */}
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-2">
                            {ready && !activeUpload ? (
                              <input
                                type="checkbox"
                                checked={isSelected}
                                onChange={() => handleToggleSelectJob(job.job_id)}
                                aria-label={`Seleccionar ${job.job_id} para subida`}
                                className="h-4 w-4 shrink-0 cursor-pointer accent-indigo-500"
                              />
                            ) : (
                              <span className="h-4 w-4 shrink-0" />
                            )}
                            <button
                              type="button"
                              onClick={() => onOpenInspector(job.job_id)}
                              className="truncate font-mono text-[11px] font-semibold text-zinc-200 hover:text-indigo-300"
                              title="Abrir en Inspector"
                            >
                              {job.job_id}
                            </button>
                            {job.test_mode && (
                              <span className="rounded bg-indigo-500/15 px-1.5 py-0.5 font-mono text-[9px] font-medium text-indigo-300">
                                test
                              </span>
                            )}
                          </div>

                          <div className="flex shrink-0 items-center gap-1.5">
                            {job.duration_sec !== null && (
                              <span className="font-mono text-[10px] text-zinc-400 tabular-nums">
                                {formatDuration(job.duration_sec)}
                              </span>
                            )}
                            {uploaded && job.youtube_video_id && (
                              <a
                                href={`https://studio.youtube.com/video/${job.youtube_video_id}/edit`}
                                target="_blank"
                                rel="noreferrer"
                                className="rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-emerald-300 hover:bg-emerald-500/25"
                                title={`Ver borrador en YouTube Studio (${job.youtube_video_id})`}
                              >
                                Privado ↗
                              </a>
                            )}
                            {activeUpload && (
                              <span className="rounded border border-indigo-500/40 bg-indigo-500/20 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-indigo-200 animate-pulse">
                                {activeUpload.status === "uploading" ? "Subiendo..." : "En cola subida"}
                              </span>
                            )}
                            {isWorkerRunning && (
                              <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 font-mono text-[9px] text-amber-300 animate-pulse">
                                {job.current_stage ?? "corriendo"}
                              </span>
                            )}
                            {isWorkerQueued && (
                              <span className="rounded border border-zinc-700 bg-zinc-800 px-1.5 py-0.5 font-mono text-[9px] text-zinc-300">
                                en cola
                              </span>
                            )}
                            {job.status === "failed" && (
                              <span
                                title={job.error_message ?? "Falló la ejecución"}
                                className="rounded border border-rose-500/40 bg-rose-500/15 px-1.5 py-0.5 font-mono text-[9px] text-rose-300"
                              >
                                error
                              </span>
                            )}
                          </div>
                        </div>

                        {/* Tira clicable de 3 miniaturas (con fallback a 1 miniatura o etapas) */}
                        {variants.length > 0 ? (
                          <div className="space-y-1">
                            <div className="grid grid-cols-3 gap-1.5">
                              {variants.slice(0, 3).map((variant, pos) => {
                                const variantIdx = (variant.index ?? pos) as 0 | 1 | 2;
                                const isChosen =
                                  selectedVariantIdx === pos || selectedVariantIdx === variant.index;
                                const isPicking =
                                  pickingThumbKey === `${job.job_id}:${variantIdx}`;
                                const imgSrc = withVersionParam(
                                  variant.url,
                                  job.thumbnail_version,
                                );

                                return (
                                  <button
                                    key={`${job.job_id}-v-${variant.index}`}
                                    type="button"
                                    onClick={() => void handlePickThumbnail(job, variantIdx)}
                                    disabled={isPicking}
                                    title={`${variant.label} — "${variant.hook_text}"`}
                                    className={`group relative overflow-hidden rounded-md border text-left transition-all ${
                                      isChosen
                                        ? "border-indigo-400 ring-2 ring-indigo-400/80 shadow-sm"
                                        : "border-zinc-800 opacity-75 hover:border-zinc-600 hover:opacity-100"
                                    }`}
                                  >
                                    <img
                                      src={imgSrc}
                                      alt={`Variante ${pos + 1} — ${variant.hook_text}`}
                                      loading="lazy"
                                      className="aspect-video w-full object-cover"
                                    />
                                    <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/85 via-black/40 to-transparent px-1 py-0.5">
                                      <span className="block truncate font-mono text-[9px] text-zinc-200">
                                        {variant.hook_text}
                                      </span>
                                    </div>
                                    {isChosen && (
                                      <span className="absolute right-1 top-1 flex h-4 w-4 items-center justify-center rounded-full bg-indigo-500 text-[9px] font-bold text-white shadow">
                                        ✓
                                      </span>
                                    )}
                                  </button>
                                );
                              })}
                            </div>
                          </div>
                        ) : job.thumbnail_url ? (
                          <div className="overflow-hidden rounded-md border border-zinc-800">
                            <img
                              src={withVersionParam(job.thumbnail_url, job.thumbnail_version)}
                              alt={`Miniatura ${job.job_id}`}
                              loading="lazy"
                              className="aspect-video w-full object-cover"
                            />
                          </div>
                        ) : (
                          <div className="rounded-md border border-zinc-800/80 bg-zinc-900/60 p-2.5 space-y-2">
                            <div className="flex flex-wrap gap-1">
                              <StageBadge label="Script" state={job.stages.script} />
                              <StageBadge label="Audio" state={job.stages.audio} />
                              <StageBadge label="Video" state={job.stages.video} />
                              <StageBadge label="Pack" state={job.stages.packaging} />
                            </div>
                            {job.status === "paused_after_script" && (
                              <button
                                type="button"
                                onClick={() => void handleApproveScript(job.job_id)}
                                disabled={approvingJobId === job.job_id}
                                className="w-full rounded bg-emerald-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                              >
                                {approvingJobId === job.job_id
                                  ? "Encolando..."
                                  : "Aprobar guión y producir video"}
                              </button>
                            )}
                          </div>
                        )}

                        {job.status === "failed" && (
                          <div className="rounded-md border border-rose-500/30 bg-rose-950/25 p-2 space-y-1.5">
                            {job.error_message && (
                              <p
                                className="line-clamp-2 text-[10px] leading-snug text-rose-200/90"
                                title={job.error_message}
                              >
                                {job.error_message}
                              </p>
                            )}
                            <button
                              type="button"
                              onClick={() => void handleRetryJob(job.job_id)}
                              disabled={retryingJobId === job.job_id}
                              className="w-full rounded bg-rose-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-rose-500 disabled:opacity-50"
                            >
                              {retryingJobId === job.job_id ? "Reencolando..." : "Reintentar"}
                            </button>
                          </div>
                        )}

                        {/* Selector de título + edición inline rápida */}
                        {titleOptions.length > 0 ? (
                          <div className="space-y-1.5">
                            <select
                              value={selectedTitleIdx}
                              onChange={(e) =>
                                void handleSelectTitleOption(job, Number(e.target.value))
                              }
                              aria-label={`Opciones de título para ${job.job_id}`}
                              className="w-full rounded border border-zinc-800 bg-zinc-900/90 px-2 py-1 text-[11px] text-zinc-300 focus:border-indigo-500 focus:outline-none"
                            >
                              {titleOptions.map((opt, idx) => (
                                <option key={idx} value={idx}>
                                  #{idx + 1}: {opt}
                                </option>
                              ))}
                            </select>

                            <div className="flex items-center gap-1.5">
                              <input
                                type="text"
                                value={draftTitle}
                                maxLength={100}
                                onChange={(e) =>
                                  setTitleDrafts((prev) => ({
                                    ...prev,
                                    [job.job_id]: e.target.value,
                                  }))
                                }
                                onKeyDown={(e) => {
                                  if (e.key === "Enter" && isTitleDirty) {
                                    e.preventDefault();
                                    void handleSaveInlineTitle(job);
                                  }
                                }}
                                placeholder="Editar título..."
                                className="min-w-0 flex-1 rounded border border-zinc-800 bg-zinc-950 px-2 py-1 text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-indigo-500 focus:outline-none"
                              />
                              {isTitleDirty ? (
                                <button
                                  type="button"
                                  onClick={() => void handleSaveInlineTitle(job)}
                                  disabled={savingTitleJobId === job.job_id}
                                  className="shrink-0 rounded bg-indigo-600 px-2 py-1 text-[10px] font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                                >
                                  {savingTitleJobId === job.job_id ? "..." : "Guardar"}
                                </button>
                              ) : savedTitleJobId === job.job_id ? (
                                <span className="shrink-0 font-mono text-[10px] text-emerald-400">
                                  ✓
                                </span>
                              ) : (
                                <span className="shrink-0 font-mono text-[10px] text-zinc-600 tabular-nums">
                                  {draftTitle.length}/100
                                </span>
                              )}
                            </div>
                          </div>
                        ) : (
                          <p className="line-clamp-2 text-xs text-zinc-300">
                            {job.title ?? "Generando título y guión..."}
                          </p>
                        )}

                        {/* Acciones rápidas de la tarjeta */}
                        <div className="flex items-center justify-between gap-1.5 border-t border-zinc-800/70 pt-2">
                          <div className="flex flex-wrap items-center gap-1.5">
                            {job.video_url && (
                              <button
                                type="button"
                                onClick={() =>
                                  setPreviewVideoJob({
                                    job_id: job.job_id,
                                    title: draftTitle || job.job_id,
                                    video_url: job.video_url!,
                                  })
                                }
                                className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[10px] font-medium text-zinc-200 hover:border-indigo-500/60 hover:text-indigo-200"
                              >
                                ▶ Play
                              </button>
                            )}
                            {job.video_url && (
                              <button
                                type="button"
                                disabled={downloadingPreviewJobId === job.job_id}
                                onClick={() => void handleDownloadPreview2m(job.job_id)}
                                title="Descargar recorte con los primeros 2 minutos sin re-encodear"
                                className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[10px] font-medium text-zinc-200 hover:border-emerald-500/60 hover:text-emerald-200 disabled:cursor-not-allowed disabled:opacity-50"
                              >
                                {downloadingPreviewJobId === job.job_id
                                  ? "Preparando..."
                                  : "✂ 2 min"}
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={() => onOpenThumbnailStudio(job.job_id)}
                              className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-[10px] font-medium text-zinc-300 hover:border-zinc-700 hover:text-zinc-100"
                            >
                              Studio
                            </button>
                            <button
                              type="button"
                              onClick={() => onOpenInspector(job.job_id)}
                              className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-[10px] font-medium text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
                            >
                              Inspector
                            </button>
                          </div>

                          <button
                            type="button"
                            onClick={() => handleArchiveJob(job.job_id)}
                            title="Archivar / ocultar del tablero (no borra archivos en disco)"
                            className="rounded px-1.5 py-1 text-[10px] text-zinc-500 hover:bg-zinc-900 hover:text-rose-300"
                          >
                            Archivar
                          </button>
                        </div>

                        {previewErrorByJob[job.job_id] && (
                          <div className="flex items-start justify-between gap-2 rounded border border-rose-500/40 bg-rose-950/50 px-2 py-1.5 text-[10px] text-rose-200">
                            <span className="break-words">
                              Error al descargar 2 min: {previewErrorByJob[job.job_id]}
                            </span>
                            <button
                              type="button"
                              onClick={() =>
                                setPreviewErrorByJob((prev) => {
                                  const next = { ...prev };
                                  delete next[job.job_id];
                                  return next;
                                })
                              }
                              className="shrink-0 text-rose-300 hover:text-rose-100"
                              aria-label="Cerrar error"
                            >
                              ✕
                            </button>
                          </div>
                        )}
                      </article>
                    );
                  })
                )}
              </div>
            </section>
          );
        })}
      </div>

      {/* 4. Barra inferior flotante de subida masiva + progreso en vivo por canal */}
      {showFloatingBar && (
        <div className="fixed inset-x-0 bottom-0 z-40 border-t border-zinc-800 bg-zinc-950/95 backdrop-blur-md shadow-2xl">
          <div className="mx-auto max-w-[1600px] px-5 py-3 space-y-2.5">
            {/* Progreso en vivo por canal desde GET /api/uploads/status */}
            {(hasOngoingUploads || (showUploadHistory && recentUploads.length > 0)) && (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-semibold uppercase tracking-wider text-zinc-400">
                    {hasOngoingUploads
                      ? `Subidas concurrentes (${uploadsStatus?.active.length ?? 0} activas · ${
                          uploadsStatus?.queued.length ?? 0
                        } en cola)`
                      : "Últimas subidas"}
                  </span>
                  {!hasOngoingUploads && (
                    <button
                      type="button"
                      onClick={() => setShowUploadHistory(false)}
                      className="text-zinc-500 hover:text-zinc-300"
                    >
                      Ocultar ✕
                    </button>
                  )}
                </div>

                {/* Barras activas por canal */}
                {(uploadsStatus?.active.length ?? 0) > 0 && (
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
                    {uploadsStatus!.active.map((item) => (
                      <div
                        key={item.upload_id}
                        className="rounded-lg border border-indigo-500/35 bg-zinc-900/90 px-3 py-2"
                      >
                        <div className="flex items-center justify-between gap-2 text-[11px]">
                          <span className="font-mono font-semibold text-indigo-200 truncate">
                            {item.channel_id}
                          </span>
                          <span className="font-mono text-[10px] text-zinc-400 truncate">
                            {item.job_id}
                            {item.dry_run ? " (dry-run)" : ""}
                          </span>
                        </div>
                        <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                          <div className="h-full w-2/3 animate-pulse rounded-full bg-gradient-to-r from-indigo-500 via-cyan-400 to-indigo-500" />
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {/* Resumen reciente (completados / errores) */}
                {recentUploads.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5">
                    {recentUploads.map((item) => (
                      <span
                        key={item.upload_id}
                        title={item.error ?? item.video_id ?? item.job_id}
                        className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 font-mono text-[10px] ${
                          item.status === "done"
                            ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-300"
                            : "border-rose-500/40 bg-rose-500/15 text-rose-300"
                        }`}
                      >
                        <span>{item.status === "done" ? "✓" : "✕"}</span>
                        <span>{item.channel_id}</span>
                        <span className="opacity-70">{item.job_id}</span>
                        {item.dry_run && <span className="opacity-70">(dry)</span>}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Barra de acción cuando hay >= 1 video seleccionado */}
            {selectedJobsList.length > 0 && (
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-3">
                  <span className="text-xs font-semibold text-zinc-100">
                    Subir{" "}
                    <span className="font-mono text-indigo-300">
                      {selectedJobsList.length}{" "}
                      {selectedJobsList.length === 1 ? "video" : "videos"}
                    </span>{" "}
                    a{" "}
                    <span className="font-mono text-indigo-300">
                      {selectedChannelsCount}{" "}
                      {selectedChannelsCount === 1 ? "canal" : "canales"}
                    </span>{" "}
                    <span className="text-zinc-400">(Privados)</span>
                  </span>

                  <label className="inline-flex cursor-pointer items-center gap-1.5 rounded border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-300">
                    <input
                      type="checkbox"
                      checked={dryRunUpload}
                      onChange={(e) => setDryRunUpload(e.target.checked)}
                      className="accent-indigo-500"
                    />
                    Dry Run (prueba sin cuota)
                  </label>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setSelectedJobIds(new Set())}
                    disabled={uploadSubmitting}
                    className="rounded-md border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800 disabled:opacity-50"
                  >
                    Limpiar selección
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleBatchUpload()}
                    disabled={uploadSubmitting}
                    className="rounded-md bg-emerald-600 px-4 py-1.5 text-xs font-semibold text-white shadow-sm hover:bg-emerald-500 disabled:opacity-50"
                  >
                    {uploadSubmitting
                      ? "Encolando subidas..."
                      : dryRunUpload
                        ? `Simular subida (${selectedJobsList.length})`
                        : `Subir ${selectedJobsList.length} ${
                            selectedJobsList.length === 1 ? "video" : "videos"
                          } (Privados)`}
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Modal ligero de preview de video (`05_final.mp4`) */}
      {previewVideoJob && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-xs"
          onClick={(e) => {
            if (e.target === e.currentTarget) setPreviewVideoJob(null);
          }}
        >
          <div className="w-full max-w-4xl overflow-hidden rounded-xl border border-zinc-800 bg-zinc-950 shadow-2xl">
            <div className="flex items-center justify-between gap-3 border-b border-zinc-800 px-4 py-3">
              <div className="min-w-0">
                <p className="truncate text-sm font-semibold text-zinc-100">
                  {previewVideoJob.title}
                </p>
                <p className="font-mono text-[11px] text-zinc-500">
                  {previewVideoJob.job_id} · 05_final.mp4
                </p>
              </div>
              <button
                type="button"
                onClick={() => setPreviewVideoJob(null)}
                className="rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-300 hover:bg-zinc-800"
              >
                Esc ✕
              </button>
            </div>
            <div className="bg-black">
              <video
                src={previewVideoJob.video_url}
                controls
                autoPlay
                className="max-h-[75vh] w-full"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
