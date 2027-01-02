import { useCallback, useEffect, useRef, useState } from "react";
import {
  downloadVideoPreview2m,
  fetchJobDetail,
  fetchJobStageLog,
  fetchJobTask,
  patchJobMetadata,
  rerenderJob,
  rerunJobStage,
  retryJob,
  uploadJobToYouTube,
} from "../api";
import type { BackgroundTask, Chapter, JobDetailResponse } from "../types";
import {
  PrePublishCheckPanel,
  type PrePublishChecklistState,
} from "./PrePublishCheckPanel";
import { ScriptScenesTab } from "./ScriptScenesTab";
import { StageBadge } from "./StageBadge";

const DEFAULT_PREPUBLISH_CHECKLIST: PrePublishChecklistState = {
  packagingOk: false,
  audioIntroOk: false,
  factsToneOk: false,
  overrideEnabled: false,
};

function loadStoredChecklist(jobId: string): PrePublishChecklistState {
  try {
    const raw = window.localStorage.getItem(`yt_story_lab_prepublish_${jobId}`);
    if (!raw) return DEFAULT_PREPUBLISH_CHECKLIST;
    const parsed = JSON.parse(raw) as Partial<PrePublishChecklistState>;
    return {
      packagingOk: Boolean(parsed.packagingOk),
      audioIntroOk: Boolean(parsed.audioIntroOk),
      factsToneOk: Boolean(parsed.factsToneOk),
      overrideEnabled: Boolean(parsed.overrideEnabled),
    };
  } catch {
    return DEFAULT_PREPUBLISH_CHECKLIST;
  }
}

function saveStoredChecklist(jobId: string, state: PrePublishChecklistState): void {
  try {
    window.localStorage.setItem(
      `yt_story_lab_prepublish_${jobId}`,
      JSON.stringify(state),
    );
  } catch {
    // ignore storage errors
  }
}

interface JobDetailProps {
  jobId: string;
  onBack: () => void;
  onOpenThumbnailStudio?: (jobId: string) => void;
  onNavigateToMonitor?: (jobId: string) => void;
}

type InspectorTab = "script" | "media";

function formatSecToTimestamp(sec: number): string {
  const safe = Math.max(0, Math.floor(sec));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const rem = safe % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

export function JobDetail({
  jobId,
  onBack,
  onOpenThumbnailStudio,
  onNavigateToMonitor,
}: JobDetailProps) {
  const [detail, setDetail] = useState<JobDetailResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<InspectorTab>("script");
  const [initialTabResolved, setInitialTabResolved] = useState<boolean>(false);

  // Estado editable de metadatos
  const [selectedTitleIdx, setSelectedTitleIdx] = useState<number>(0);
  const [titleOptions, setTitleOptions] = useState<string[]>([]);
  const [description, setDescription] = useState<string>("");
  const [tagsText, setTagsText] = useState<string>("");
  const [chapters, setChapters] = useState<Chapter[]>([]);
  const [savingMeta, setSavingMeta] = useState<boolean>(false);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);

  // Estado de tareas en background y cache-buster de media
  const [activeTask, setActiveTask] = useState<BackgroundTask | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [downloadingPreview, setDownloadingPreview] = useState<boolean>(false);
  const [mediaVersion, setMediaVersion] = useState<number>(() => Date.now());
  const [checklist, setChecklist] = useState<PrePublishChecklistState>(() =>
    loadStoredChecklist(jobId),
  );

  // Estado del panel de error real (colapsable, copiar, log completo y reintento desde etapa fallida)
  const [errorExpanded, setErrorExpanded] = useState<boolean>(true);
  const [copiedError, setCopiedError] = useState<boolean>(false);
  const [retryingFailed, setRetryingFailed] = useState<boolean>(false);
  const [fullLogStage, setFullLogStage] = useState<string | null>(null);
  const [fullLogContent, setFullLogContent] = useState<string | null>(null);
  const [loadingFullLog, setLoadingFullLog] = useState<boolean>(false);
  const errorPanelRef = useRef<HTMLDivElement | null>(null);

  const syncMetadataForm = useCallback((data: JobDetailResponse) => {
    if (data.metadata) {
      setSelectedTitleIdx(data.metadata.selected_title_index);
      setTitleOptions(data.metadata.title_options);
      setDescription(data.metadata.description);
      setTagsText((data.metadata.tags ?? []).join(", "));
      setChapters(data.metadata.chapters);
    }
  }, []);

  const loadDetail = useCallback(async () => {
    try {
      const data = await fetchJobDetail(jobId);
      setDetail(data);
      setActiveTask(data.active_task);
      syncMetadataForm(data);
      if (!initialTabResolved) {
        if (data.job.status === "paused_after_script" || !data.media.video_url) {
          setActiveTab("script");
        } else {
          setActiveTab("media");
        }
        setInitialTabResolved(true);
      }
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [jobId, syncMetadataForm, initialTabResolved]);

  useEffect(() => {
    setInitialTabResolved(false);
    setChecklist(loadStoredChecklist(jobId));
  }, [jobId]);

  useEffect(() => {
    setLoading(true);
    void loadDetail();
  }, [loadDetail]);

  // Polling mientras haya una tarea background activa
  useEffect(() => {
    if (!activeTask || activeTask.status !== "running") return;

    const timer = window.setInterval(() => {
      void (async () => {
        try {
          const latest = await fetchJobTask(jobId);
          setActiveTask(latest);
          if (!latest || latest.status !== "running") {
            setMediaVersion(Date.now());
            await loadDetail();
          }
        } catch (err) {
          setActionError(err instanceof Error ? err.message : String(err));
        }
      })();
    }, 2000);

    return () => window.clearInterval(timer);
  }, [activeTask, jobId, loadDetail]);

  const isBusy = activeTask?.status === "running";

  const handleChecklistChange = (next: PrePublishChecklistState) => {
    setChecklist(next);
    saveStoredChecklist(jobId, next);
  };

  const handleQuickSavePackaging = async (payload: {
    selected_title: string;
    thumbnail_eyebrow: string | null;
    thumbnail_hook: string | null;
  }) => {
    if (!detail?.metadata) return;
    setSavingMeta(true);
    setSaveMessage(null);
    setActionError(null);
    try {
      const updated = await patchJobMetadata(jobId, {
        selected_title_index: selectedTitleIdx,
        selected_title: payload.selected_title,
        thumbnail_eyebrow: payload.thumbnail_eyebrow,
        thumbnail_hook: payload.thumbnail_hook,
      });
      setDetail((prev) => (prev ? { ...prev, metadata: updated } : prev));
      setTitleOptions(updated.title_options);
      setSelectedTitleIdx(updated.selected_title_index);
      setSaveMessage("Textos de packaging guardados en 06_metadata.json.");
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingMeta(false);
    }
  };

  const handleSaveMetadata = async () => {
    if (!detail?.metadata) return;
    setSavingMeta(true);
    setSaveMessage(null);
    setActionError(null);
    try {
      const parsedTags = tagsText
        .split(",")
        .map((t) => t.trim())
        .filter((t) => t.length > 0);
      const updated = await patchJobMetadata(jobId, {
        selected_title_index: selectedTitleIdx,
        title_options: titleOptions,
        description,
        tags: parsedTags,
        chapters,
      });
      setDetail((prev) => (prev ? { ...prev, metadata: updated } : prev));
      setTagsText((updated.tags ?? []).join(", "));
      setSaveMessage("Metadatos guardados en 06_metadata.json.");
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingMeta(false);
    }
  };

  const handleRerun = async (stage: "audio" | "video" | "package") => {
    setActionError(null);
    setSaveMessage(null);
    try {
      const task = await rerunJobStage(jobId, stage);
      setActiveTask(task);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleUpload = async () => {
    setActionError(null);
    setSaveMessage(null);
    try {
      const task = await uploadJobToYouTube(jobId, selectedTitleIdx);
      setActiveTask(task);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    }
  };

  const updateSelectedTitleText = (value: string) => {
    setTitleOptions((prev) =>
      prev.map((opt, idx) => (idx === selectedTitleIdx ? value : opt)),
    );
  };

  const updateChapterTitle = (index: number, title: string) => {
    setChapters((prev) =>
      prev.map((ch, idx) => (idx === index ? { ...ch, title } : ch)),
    );
  };

  const updateChapterStart = (index: number, startSecRaw: string) => {
    const parsed = Number.parseInt(startSecRaw, 10);
    const value = Number.isNaN(parsed) ? 0 : Math.max(0, parsed);
    setChapters((prev) =>
      prev.map((ch, idx) => (idx === index ? { ...ch, start_sec: value } : ch)),
    );
  };

  const handleDownloadPreview2m = async () => {
    setActionError(null);
    setDownloadingPreview(true);
    try {
      await downloadVideoPreview2m(jobId);
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : "No se pudo descargar el recorte de 2 minutos.",
      );
    } finally {
      setDownloadingPreview(false);
    }
  };

  const handleCopyError = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedError(true);
      window.setTimeout(() => setCopiedError(false), 2000);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleRetryFromFailedStage = async () => {
    setActionError(null);
    setSaveMessage(null);
    setRetryingFailed(true);
    try {
      const res = await retryJob(jobId);
      setSaveMessage(
        `Job ${jobId} reencolado desde \`${res.from_stage}\` conservando las etapas ya completadas.`,
      );
      if (onNavigateToMonitor) {
        onNavigateToMonitor(jobId);
      } else {
        await loadDetail();
      }
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setRetryingFailed(false);
    }
  };

  const handleToggleFullStageLog = async (stageName: string) => {
    if (fullLogStage === stageName && fullLogContent !== null) {
      setFullLogStage(null);
      setFullLogContent(null);
      return;
    }
    setLoadingFullLog(true);
    try {
      const res = await fetchJobStageLog(jobId, stageName);
      setFullLogStage(stageName);
      setFullLogContent(res.content);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingFullLog(false);
    }
  };

  const focusErrorPanel = () => {
    setErrorExpanded(true);
    window.setTimeout(() => {
      errorPanelRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }, 30);
  };

  if (loading) {
    return (
      <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-8 text-center text-sm text-zinc-400">
        Cargando detalle de {jobId}...
      </div>
    );
  }

  if (error || !detail) {
    return (
      <div className="space-y-4">
        <button
          type="button"
          onClick={onBack}
          className="rounded border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700"
        >
          ← Volver a jobs
        </button>
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 p-4 text-sm text-rose-200">
          {error ?? "No se pudo cargar el job."}
        </div>
      </div>
    );
  }

  const {
    job,
    metadata,
    blueprint,
    script_qa,
    video_manifest,
    audio_manifest,
    media,
    error_log,
    error_detail,
  } = detail;
  const realErrorText = error_detail?.summary ?? error_log ?? job.error_message ?? null;
  const failedStageName = error_detail?.stage ?? null;
  const failedExitCode = error_detail?.exit_code ?? null;
  const availableStageLogs = error_detail?.available_stage_logs ?? [];
  const primaryLogToView =
    failedStageName && availableStageLogs.includes(failedStageName)
      ? failedStageName
      : availableStageLogs.includes("worker")
        ? "worker"
        : (availableStageLogs[0] ?? null);
  const videoSrc = media.video_url ? `${media.video_url}?v=${mediaVersion}` : null;
  const audioSrc = media.audio_url ? `${media.audio_url}?v=${mediaVersion}` : null;
  const thumbSrc = media.thumbnail_url ? `${media.thumbnail_url}?v=${mediaVersion}` : null;
  const showPrePublishPanel =
    job.status === "completed" ||
    job.stages.packaging === "done" ||
    (Boolean(videoSrc) && Boolean(metadata));
  const prePublishUnlocked =
    !showPrePublishPanel ||
    (checklist.packagingOk && checklist.audioIntroOk && checklist.factsToneOk) ||
    checklist.overrideEnabled;

  return (
    <div className="space-y-5">
      {/* Encabezado */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-lg border border-zinc-800 bg-zinc-900/70 px-4 py-3">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={onBack}
            className="rounded border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-700"
          >
            ← Jobs
          </button>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="font-mono text-base font-semibold text-zinc-100">{job.job_id}</h2>
              <span className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 font-mono text-xs text-zinc-300">
                {job.channel_id}
              </span>
              {job.youtube_video_id && (
                <a
                  href={`https://studio.youtube.com/video/${job.youtube_video_id}/edit`}
                  target="_blank"
                  rel="noreferrer"
                  className="rounded border border-emerald-500/40 bg-emerald-500/10 px-2 py-0.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20"
                >
                  YouTube Studio ({job.youtube_video_id}) ↗
                </a>
              )}
            </div>
            <div className="mt-1 flex flex-wrap items-center gap-3 text-xs text-zinc-400">
              <span>
                Duración:{" "}
                <strong className="font-mono text-zinc-200">
                  {job.duration_sec !== null ? `${job.duration_sec.toFixed(1)}s` : "—"}
                </strong>
              </span>
              <span>
                Costo:{" "}
                <strong className="font-mono text-zinc-200">
                  ${job.estimated_cost_usd.toFixed(4)}
                </strong>
              </span>
              {video_manifest && (
                <span className="font-mono text-zinc-400">
                  {video_manifest.resolution} @ {video_manifest.fps}fps ({video_manifest.encoder_used})
                </span>
              )}
              {audio_manifest && (
                <span className="font-mono text-zinc-400">
                  {audio_manifest.lufs_measured.toFixed(1)} LUFS
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="flex flex-wrap gap-1.5">
          <StageBadge
            label="Script"
            state={job.stages.script}
            onClick={job.stages.script === "failed" ? focusErrorPanel : undefined}
            title={job.stages.script === "failed" ? "Ver error real de Script" : undefined}
          />
          <StageBadge
            label="Audio"
            state={job.stages.audio}
            onClick={job.stages.audio === "failed" ? focusErrorPanel : undefined}
            title={job.stages.audio === "failed" ? "Ver error real de Audio" : undefined}
          />
          <StageBadge
            label="Video"
            state={job.stages.video}
            onClick={job.stages.video === "failed" ? focusErrorPanel : undefined}
            title={job.stages.video === "failed" ? "Ver error real de Video" : undefined}
          />
          <StageBadge
            label="Packaging"
            state={job.stages.packaging}
            onClick={job.stages.packaging === "failed" ? focusErrorPanel : undefined}
            title={job.stages.packaging === "failed" ? "Ver error real de Packaging" : undefined}
          />
          <StageBadge
            label="Subido"
            state={job.stages.uploaded}
            onClick={job.stages.uploaded === "failed" ? focusErrorPanel : undefined}
            title={job.stages.uploaded === "failed" ? "Ver error real de Subida" : undefined}
          />
        </div>
      </div>

      {/* Panel de error real (visible en ambas pestañas cuando hay fallo) */}
      {realErrorText && (
        <div
          ref={errorPanelRef}
          className="rounded-lg border border-rose-500/45 bg-rose-950/30 p-4 space-y-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => setErrorExpanded((prev) => !prev)}
              className="flex items-center gap-2 text-left text-xs font-semibold uppercase tracking-wider text-rose-200 hover:text-white"
            >
              <span>{errorExpanded ? "▾" : "▸"}</span>
              <span>Error real del pipeline</span>
              {failedStageName && (
                <span className="rounded border border-rose-400/40 bg-rose-500/20 px-1.5 py-0.5 font-mono text-[10px] normal-case text-rose-100">
                  {failedStageName}
                </span>
              )}
              {failedExitCode !== null && (
                <span className="rounded border border-rose-500/40 bg-zinc-950/70 px-1.5 py-0.5 font-mono text-[10px] normal-case text-rose-300">
                  exit {failedExitCode}
                </span>
              )}
            </button>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => void handleCopyError(fullLogContent ?? realErrorText)}
                className="rounded border border-rose-400/40 bg-zinc-950/70 px-2.5 py-1 text-[11px] font-medium text-rose-100 hover:bg-rose-900/40"
              >
                {copiedError ? "Copiado ✓" : "Copiar error"}
              </button>
              {primaryLogToView && (
                <button
                  type="button"
                  onClick={() => void handleToggleFullStageLog(primaryLogToView)}
                  disabled={loadingFullLog}
                  className="rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:bg-zinc-800 disabled:opacity-50"
                >
                  {loadingFullLog
                    ? "Cargando log..."
                    : fullLogStage === primaryLogToView
                      ? "Ver resumen"
                      : `Ver log completo (${primaryLogToView})`}
                </button>
              )}
              {job.status === "failed" &&
                /checkpoint|hash|desactualizado|stale/i.test(realErrorText) && (
                  <button
                    type="button"
                    onClick={async () => {
                      const target: "audio" | "video" | "package" =
                        failedStageName === "video"
                          ? "video"
                          : failedStageName === "package" || failedStageName === "package_metadata"
                            ? "package"
                            : "audio";
                      setRetryingFailed(true);
                      try {
                        await rerenderJob(job.job_id, target, true);
                        setSaveMessage(
                          `Job ${job.job_id} reencolado desde \`${target}\` con --ignore-stale-checkpoint.`,
                        );
                        await loadDetail();
                      } catch (err) {
                        setActionError(err instanceof Error ? err.message : String(err));
                      } finally {
                        setRetryingFailed(false);
                      }
                    }}
                    disabled={retryingFailed}
                    className="rounded border border-amber-400/50 bg-amber-500/20 px-2.5 py-1 text-[11px] font-medium text-amber-100 hover:bg-amber-500/30 disabled:opacity-50"
                  >
                    Continuar ignorando checkpoint desactualizado
                  </button>
                )}
              {job.status === "failed" && (
                <button
                  type="button"
                  onClick={() => void handleRetryFromFailedStage()}
                  disabled={retryingFailed}
                  className="rounded bg-rose-600 px-3 py-1 text-[11px] font-semibold text-white hover:bg-rose-500 disabled:opacity-50"
                >
                  {retryingFailed
                    ? "Reencolando..."
                    : failedStageName
                      ? `Reintentar desde ${failedStageName}`
                      : "Reintentar etapa fallida"}
                </button>
              )}
            </div>
          </div>

          {errorExpanded && (
            <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words rounded border border-rose-500/20 bg-zinc-950 p-3 font-mono text-[11px] leading-relaxed text-rose-200">
              {fullLogContent ?? realErrorText}
            </pre>
          )}
        </div>
      )}

      {/* Selector de pestañas del Inspector */}
      <div className="flex items-center gap-2 border-b border-zinc-800 pb-2">
        <button
          type="button"
          onClick={() => setActiveTab("script")}
          className={`flex items-center gap-2 rounded-md px-4 py-2 text-xs font-semibold transition-colors ${
            activeTab === "script"
              ? "bg-indigo-600 text-white shadow-sm"
              : "bg-zinc-900/70 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
          }`}
        >
          <span>Guión y Escenas</span>
          {detail.script && (
            <span
              className={`rounded-full px-1.5 py-0.5 font-mono text-[10px] ${
                activeTab === "script"
                  ? "bg-indigo-500/40 text-indigo-100"
                  : "bg-zinc-800 text-zinc-300"
              }`}
            >
              {detail.script.scenes.length}
            </span>
          )}
          {job.status === "paused_after_script" && (
            <span className="rounded-full bg-amber-400/20 border border-amber-400/50 px-1.5 py-0.5 text-[10px] text-amber-200">
              Pausado
            </span>
          )}
        </button>

        <button
          type="button"
          onClick={() => setActiveTab("media")}
          className={`flex items-center gap-2 rounded-md px-4 py-2 text-xs font-semibold transition-colors ${
            activeTab === "media"
              ? "bg-indigo-600 text-white shadow-sm"
              : "bg-zinc-900/70 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
          }`}
        >
          <span>Video, Metadatos y Subida</span>
        </button>
      </div>

      {activeTab === "script" ? (
        <ScriptScenesTab
          jobId={job.job_id}
          jobStatus={job.status}
          hasVideo={Boolean(videoSrc)}
          hasAudio={Boolean(audioSrc || audio_manifest)}
          onNavigateToMonitor={onNavigateToMonitor}
          onJobUpdated={() => void loadDetail()}
        />
      ) : (
        <>
          {/* Estado de tarea background */}
          {activeTask && (
        <div
          className={`flex items-center justify-between rounded-lg border px-4 py-2.5 text-xs ${
            activeTask.status === "running"
              ? "border-amber-500/40 bg-amber-500/10 text-amber-200"
              : activeTask.status === "failed"
                ? "border-rose-500/40 bg-rose-950/40 text-rose-200"
                : "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
          }`}
        >
          <span>
            {activeTask.status === "running" && (
              <>
                Ejecutando <strong>{activeTask.action}</strong> en segundo plano (polling activo)...
              </>
            )}
            {activeTask.status === "completed" && (
              <>
                Tarea <strong>{activeTask.action}</strong> completada correctamente.
              </>
            )}
            {activeTask.status === "failed" && (
              <>
                Error en tarea <strong>{activeTask.action}</strong>: {activeTask.error}
              </>
            )}
          </span>
          <span className="font-mono text-[11px] opacity-75">#{activeTask.task_id}</span>
        </div>
      )}

      {actionError && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-200">
          {actionError}
        </div>
      )}

      {saveMessage && (
        <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
          {saveMessage}
        </div>
      )}

      {showPrePublishPanel && (
        <PrePublishCheckPanel
          job={job}
          metadata={metadata}
          blueprint={blueprint}
          scriptQa={script_qa}
          audioManifest={audio_manifest}
          videoSrc={videoSrc}
          thumbSrc={thumbSrc}
          isBusy={isBusy}
          savingPackaging={savingMeta}
          checklist={checklist}
          onChecklistChange={handleChecklistChange}
          onQuickSavePackaging={handleQuickSavePackaging}
          onRerunPackage={() => void handleRerun("package")}
          onUpload={() => void handleUpload()}
          onOpenThumbnailStudio={onOpenThumbnailStudio}
        />
      )}

      {/* Grid principal: Media + Acciones | Metadatos */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Columna izquierda: Reproductor, Miniatura y Botones */}
        <div className="space-y-4 lg:col-span-7">
          <div className="overflow-hidden rounded-lg border border-zinc-800 bg-black">
            {videoSrc ? (
              <video
                key={videoSrc}
                src={videoSrc}
                controls
                preload="metadata"
                className="aspect-video w-full bg-black"
              />
            ) : (
              <div className="flex aspect-video w-full items-center justify-center bg-zinc-950 text-sm text-zinc-500">
                `05_final.mp4` todavía no fue generado.
              </div>
            )}
          </div>

          {!videoSrc && audioSrc && (
            <div className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-3">
              <p className="mb-2 text-xs text-zinc-400">Audio master (`03_master.wav`)</p>
              <audio key={audioSrc} src={audioSrc} controls className="w-full" />
            </div>
          )}

          {/* Barra de acciones */}
          <div className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => void handleRerun("audio")}
                  className="rounded border border-zinc-700 bg-zinc-800 px-3 py-2 text-xs font-medium text-zinc-100 hover:bg-zinc-700 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Re-generar Audio
                </button>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => void handleRerun("video")}
                  className="rounded border border-zinc-700 bg-zinc-800 px-3 py-2 text-xs font-medium text-zinc-100 hover:bg-zinc-700 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Re-generar Video
                </button>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => void handleRerun("package")}
                  className="rounded border border-zinc-700 bg-zinc-800 px-3 py-2 text-xs font-medium text-zinc-100 hover:bg-zinc-700 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Re-generar Miniatura
                </button>
                {videoSrc && (
                  <button
                    type="button"
                    disabled={downloadingPreview}
                    onClick={() => void handleDownloadPreview2m()}
                    title="Descargar recorte con los primeros 2 minutos sin re-encodear"
                    className="rounded border border-zinc-700 bg-zinc-800 px-3 py-2 text-xs font-medium text-zinc-100 hover:border-emerald-500/60 hover:bg-zinc-700 hover:text-emerald-200 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {downloadingPreview ? "Preparando..." : "✂ Descargar 2 min"}
                  </button>
                )}
              </div>

              <button
                type="button"
                disabled={isBusy || !videoSrc || !metadata || !prePublishUnlocked}
                onClick={() => void handleUpload()}
                title={
                  prePublishUnlocked
                    ? "Subir video en modo privado a YouTube"
                    : "Completá el Pre-Publish Check (o activá Override) para habilitar la subida"
                }
                className="rounded bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Subir a Borradores (Private)
              </button>
            </div>
          </div>

          {/* Vista de miniatura */}
          <div className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-4">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                  Miniatura (1280×720)
                </h3>
                {metadata?.thumbnail_hook && (
                  <span className="font-mono text-xs text-zinc-400">
                    Hook: {metadata.thumbnail_hook}
                  </span>
                )}
              </div>
              {onOpenThumbnailStudio && (
                <button
                  type="button"
                  onClick={() => onOpenThumbnailStudio(job.job_id)}
                  className="rounded border border-indigo-500/50 bg-indigo-500/15 px-2.5 py-1 text-xs font-semibold text-indigo-200 hover:bg-indigo-500/25"
                >
                  Editar en Thumbnail Studio
                </button>
              )}
            </div>
            {thumbSrc ? (
              <img
                src={thumbSrc}
                alt={`Miniatura ${job.job_id}`}
                className="aspect-video w-full rounded border border-zinc-800 object-cover"
              />
            ) : (
              <div className="flex aspect-video w-full items-center justify-center rounded border border-zinc-800 bg-zinc-950 text-xs text-zinc-500">
                `06_thumbnail.png` no generada aún.
              </div>
            )}
          </div>
        </div>

        {/* Columna derecha: Títulos, Descripción y Capítulos */}
        <div className="space-y-4 lg:col-span-5">
          <div className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                Metadatos para YouTube
              </h3>
              <button
                type="button"
                disabled={savingMeta || !metadata}
                onClick={() => void handleSaveMetadata()}
                className="rounded bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
              >
                {savingMeta ? "Guardando..." : "Guardar cambios"}
              </button>
            </div>

            {!metadata ? (
              <p className="text-xs text-zinc-500">
                `06_metadata.json` no disponible todavía. Ejecutá `package` para generarlo.
              </p>
            ) : (
              <>
                {/* Selector radio de 5 títulos */}
                <div className="space-y-2">
                  <label className="block text-xs font-medium text-zinc-300">
                    Opciones de título (elegí 1 de 5)
                  </label>
                  <div className="space-y-1.5">
                    {titleOptions.map((option, idx) => (
                      <label
                        key={idx}
                        className={`flex cursor-pointer items-start gap-2.5 rounded border p-2.5 text-xs transition-colors ${
                          selectedTitleIdx === idx
                            ? "border-indigo-500/60 bg-indigo-500/10 text-zinc-100"
                            : "border-zinc-800 bg-zinc-950/70 text-zinc-300 hover:border-zinc-700"
                        }`}
                      >
                        <input
                          type="radio"
                          name="selected_title"
                          checked={selectedTitleIdx === idx}
                          onChange={() => setSelectedTitleIdx(idx)}
                          className="mt-0.5 accent-indigo-500"
                        />
                        <span className="leading-snug">{option}</span>
                      </label>
                    ))}
                  </div>

                  {/* Editor rápido del título seleccionado */}
                  <div className="pt-1">
                    <label className="mb-1 block text-[11px] text-zinc-400">
                      Editar título seleccionado (#{selectedTitleIdx + 1})
                    </label>
                    <input
                      type="text"
                      value={titleOptions[selectedTitleIdx] ?? ""}
                      onChange={(e) => updateSelectedTitleText(e.target.value)}
                      maxLength={100}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                    />
                  </div>
                </div>

                {/* Descripción */}
                <div className="space-y-1.5">
                  <label className="block text-xs font-medium text-zinc-300">Descripción</label>
                  <textarea
                    rows={7}
                    value={description}
                    onChange={(e) => setDescription(e.target.value)}
                    className="w-full rounded border border-zinc-700 bg-zinc-950 p-3 font-sans text-xs leading-relaxed text-zinc-100 focus:border-indigo-500 focus:outline-none"
                  />
                </div>

                {/* Tags */}
                <div className="space-y-1.5">
                  <label className="block text-xs font-medium text-zinc-300">
                    Tags (separados por coma)
                  </label>
                  <input
                    type="text"
                    value={tagsText}
                    onChange={(e) => setTagsText(e.target.value)}
                    placeholder="storytelling, mystery, audiobook"
                    className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                  />
                </div>

                {/* Capítulos */}
                <div className="space-y-2">
                  <label className="block text-xs font-medium text-zinc-300">
                    Capítulos ({chapters.length})
                  </label>
                  {chapters.length === 0 ? (
                    <p className="text-xs text-zinc-500">Sin capítulos definidos.</p>
                  ) : (
                    <div className="space-y-1.5">
                      {chapters.map((chapter, idx) => (
                        <div key={idx} className="flex items-center gap-2">
                          <span className="w-12 font-mono text-[11px] text-zinc-400 tabular-nums">
                            {formatSecToTimestamp(chapter.start_sec)}
                          </span>
                          <input
                            type="number"
                            min={0}
                            value={chapter.start_sec}
                            onChange={(e) => updateChapterStart(idx, e.target.value)}
                            disabled={idx === 0}
                            title="Segundo de inicio"
                            className="w-20 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-xs text-zinc-200 disabled:opacity-50"
                          />
                          <input
                            type="text"
                            value={chapter.title}
                            onChange={(e) => updateChapterTitle(idx, e.target.value)}
                            className="flex-1 rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                          />
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </>
            )}
          </div>

          {/* Panel de error real ya visible en la cabecera superior */}
        </div>
      </div>
        </>
      )}
    </div>
  );
}
