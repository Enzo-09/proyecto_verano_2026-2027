import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  approveJobScript,
  fetchJobScript,
  patchJobScript,
  regenerateSceneImage,
  rerenderJob,
} from "../api";
import type { ScriptDocument, ScriptScene, ScriptSceneMedia } from "../types";

interface ScriptScenesTabProps {
  jobId: string;
  jobStatus: string;
  hasVideo: boolean;
  hasAudio: boolean;
  onNavigateToMonitor?: (jobId: string) => void;
  onJobUpdated?: () => void;
}

const WORDS_PER_MINUTE = 150;

function countWords(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return trimmed.split(/\s+/).length;
}

function formatDurationHuman(totalSec: number): string {
  const safe = Math.max(0, Math.round(totalSec));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  if (mins === 0) return `${secs}s`;
  return `${mins}m ${String(secs).padStart(2, "0")}s`;
}

function AutoResizeTextarea({
  value,
  onChange,
  placeholder,
  minRows = 3,
  className = "",
}: {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  minRows?: number;
  className?: string;
}) {
  const ref = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }, [value]);

  return (
    <textarea
      ref={ref}
      rows={minRows}
      value={value}
      placeholder={placeholder}
      onChange={(e) => onChange(e.target.value)}
      className={`resize-none overflow-hidden ${className}`}
    />
  );
}

export function ScriptScenesTab({
  jobId,
  jobStatus,
  hasVideo,
  hasAudio,
  onNavigateToMonitor,
  onJobUpdated,
}: ScriptScenesTabProps) {
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [savedScript, setSavedScript] = useState<ScriptDocument | null>(null);
  const [draftTitle, setDraftTitle] = useState<string>("");
  const [draftScenes, setDraftScenes] = useState<ScriptScene[]>([]);
  const [statusFromApi, setStatusFromApi] = useState<string>(jobStatus);
  const [mediaBySceneId, setMediaBySceneId] = useState<Record<number, ScriptSceneMedia>>({});

  // Estado de guardado y notificaciones
  const [saving, setSaving] = useState<boolean>(false);
  const [saveBanner, setSaveBanner] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [narrationChangedSinceLoad, setNarrationChangedSinceLoad] = useState<boolean>(false);
  const [visualsChangedSinceLoad, setVisualsChangedSinceLoad] = useState<boolean>(false);

  // Estado de acciones de pipeline (aprobar / re-render)
  const [submittingPipeline, setSubmittingPipeline] = useState<string | null>(null);

  // Estado de regeneración puntual por escena (independiente por tarjeta)
  const [regeneratingByScene, setRegeneratingByScene] = useState<Record<number, boolean>>({});
  const [sceneErrorByScene, setSceneErrorByScene] = useState<Record<number, string | null>>({});
  const [sceneSuccessByScene, setSceneSuccessByScene] = useState<Record<number, string | null>>({});

  // Filtro rápido y modal de imagen en grande
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [lightbox, setLightbox] = useState<{
    sceneId: number;
    url: string;
    prompt: string;
  } | null>(null);

  const loadScript = useCallback(async () => {
    setLoading(true);
    try {
      const data = await fetchJobScript(jobId);
      setSavedScript(data.script);
      setDraftTitle(data.script.title);
      setDraftScenes(data.script.scenes);
      setStatusFromApi(data.status);

      const mediaMap: Record<number, ScriptSceneMedia> = {};
      for (const item of data.scenes_media) {
        mediaMap[item.scene_id] = item;
      }
      setMediaBySceneId(mediaMap);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [jobId]);

  useEffect(() => {
    void loadScript();
  }, [loadScript]);

  useEffect(() => {
    setStatusFromApi(jobStatus);
  }, [jobStatus]);

  // Cierre de lightbox con Escape
  useEffect(() => {
    if (!lightbox) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLightbox(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [lightbox]);

  // Estadísticas recalculadas en vivo al editar
  const liveStats = useMemo(() => {
    let totalWords = 0;
    let totalPauseMs = 0;
    for (const sc of draftScenes) {
      totalWords += countWords(sc.narration_text);
      totalPauseMs += Math.max(0, sc.pause_after_ms || 0);
    }
    const speechSec = (totalWords / WORDS_PER_MINUTE) * 60;
    const estimatedDurationSec = Math.max(1, Math.round(speechSec + totalPauseMs / 1000));
    return {
      sceneCount: draftScenes.length,
      totalWords,
      estimatedDurationSec,
    };
  }, [draftScenes]);

  // Detección de cambios sin guardar (narration vs visuals vs title)
  const dirtyState = useMemo(() => {
    if (!savedScript) {
      return { hasChanges: false, narrationDirty: false, visualsDirty: false };
    }
    let hasChanges = draftTitle !== savedScript.title;
    let narrationDirty = false;
    let visualsDirty = false;

    if (draftScenes.length !== savedScript.scenes.length) {
      return { hasChanges: true, narrationDirty: true, visualsDirty: true };
    }

    for (let i = 0; i < draftScenes.length; i++) {
      const a = savedScript.scenes[i];
      const b = draftScenes[i];
      if (a.narration_text !== b.narration_text || a.pause_after_ms !== b.pause_after_ms) {
        hasChanges = true;
        narrationDirty = true;
      }
      if (a.visual_prompt !== b.visual_prompt || a.mood !== b.mood) {
        hasChanges = true;
        visualsDirty = true;
      }
      if ((a.chapter_title ?? "") !== (b.chapter_title ?? "")) {
        hasChanges = true;
      }
    }
    return { hasChanges, narrationDirty, visualsDirty };
  }, [savedScript, draftTitle, draftScenes]);

  const highlightAudioRerender =
    dirtyState.narrationDirty || narrationChangedSinceLoad;
  const highlightVideoRerender =
    !highlightAudioRerender && (dirtyState.visualsDirty || visualsChangedSinceLoad);

  const updateScene = (sceneId: number, patch: Partial<ScriptScene>) => {
    setDraftScenes((prev) =>
      prev.map((sc) => (sc.scene_id === sceneId ? { ...sc, ...patch } : sc)),
    );
  };

  const handleSaveScript = async (): Promise<boolean> => {
    if (!savedScript) return false;
    setSaving(true);
    setActionError(null);
    setSaveBanner(null);
    try {
      const res = await patchJobScript(jobId, {
        title: draftTitle,
        scenes: draftScenes,
      });
      setSavedScript(res.script);
      setDraftTitle(res.script.title);
      setDraftScenes(res.script.scenes);
      if (res.narration_changed) setNarrationChangedSinceLoad(true);
      if (res.visuals_changed) setVisualsChangedSinceLoad(true);

      const hints: string[] = [];
      if (res.narration_changed) hints.push("narración/pausas modificadas (requiere re-generar audio y video)");
      else if (res.visuals_changed) hints.push("prompts visuales actualizados");
      setSaveBanner(
        `Guión guardado en 02_script.json${hints.length ? ` · ${hints.join(" · ")}` : "."}`,
      );
      onJobUpdated?.();
      return true;
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
      return false;
    } finally {
      setSaving(false);
    }
  };

  const handleApproveScript = async () => {
    setActionError(null);
    setSaveBanner(null);
    setSubmittingPipeline("approve");
    try {
      if (dirtyState.hasChanges) {
        const ok = await handleSaveScript();
        if (!ok) {
          setSubmittingPipeline(null);
          return;
        }
      }
      await approveJobScript(jobId);
      onJobUpdated?.();
      onNavigateToMonitor?.(jobId);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmittingPipeline(null);
    }
  };

  const handleRerender = async (fromStage: "audio" | "video") => {
    setActionError(null);
    setSaveBanner(null);
    setSubmittingPipeline(fromStage);
    try {
      if (dirtyState.hasChanges) {
        const ok = await handleSaveScript();
        if (!ok) {
          setSubmittingPipeline(null);
          return;
        }
      }
      await rerenderJob(jobId, fromStage);
      onJobUpdated?.();
      onNavigateToMonitor?.(jobId);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmittingPipeline(null);
    }
  };

  const handleRegenerateSingleImage = async (scene: ScriptScene) => {
    const sid = scene.scene_id;
    setRegeneratingByScene((prev) => ({ ...prev, [sid]: true }));
    setSceneErrorByScene((prev) => ({ ...prev, [sid]: null }));
    setSceneSuccessByScene((prev) => ({ ...prev, [sid]: null }));
    try {
      const res = await regenerateSceneImage(jobId, sid, {
        visual_prompt: scene.visual_prompt,
      });

      setMediaBySceneId((prev) => ({
        ...prev,
        [sid]: {
          scene_id: sid,
          image_exists: true,
          image_url: res.image_url,
          updated_at: res.updated_at,
          relative_path: prev[sid]?.relative_path ?? `scenes/scene_${String(sid).padStart(4, "0")}.png`,
        },
      }));

      // Sincronizar visual_prompt guardado para esa escena en savedScript
      setSavedScript((prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          scenes: prev.scenes.map((sc) =>
            sc.scene_id === sid ? { ...sc, visual_prompt: res.visual_prompt } : sc,
          ),
        };
      });
      setVisualsChangedSinceLoad(true);
      setSceneSuccessByScene((prev) => ({
        ...prev,
        [sid]:
          res.cost_usd > 0
            ? `Imagen regenerada ($${res.cost_usd.toFixed(4)})`
            : "Imagen regenerada",
      }));
    } catch (err) {
      setSceneErrorByScene((prev) => ({
        ...prev,
        [sid]: err instanceof Error ? err.message : String(err),
      }));
    } finally {
      setRegeneratingByScene((prev) => ({ ...prev, [sid]: false }));
    }
  };

  // Filtrado rápido por número de escena o texto
  const filteredScenes = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return draftScenes;
    const numericMatch = q.match(/^#?(\d+)$/);
    return draftScenes.filter((sc) => {
      if (numericMatch && sc.scene_id === Number.parseInt(numericMatch[1], 10)) {
        return true;
      }
      if (String(sc.scene_id).includes(q.replace(/^#/, ""))) return true;
      if (sc.narration_text.toLowerCase().includes(q)) return true;
      if (sc.visual_prompt.toLowerCase().includes(q)) return true;
      if (sc.chapter_title && sc.chapter_title.toLowerCase().includes(q)) return true;
      if (sc.mood.toLowerCase().includes(q)) return true;
      return false;
    });
  }, [draftScenes, searchQuery]);

  if (loading) {
    return (
      <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-8 text-center text-sm text-zinc-400">
        Cargando guión y escenas de {jobId}...
      </div>
    );
  }

  if (error || !savedScript) {
    const errText = error ?? "El guión `02_script.json` todavía no fue generado para este job.";
    return (
      <div className="rounded-lg border border-amber-500/40 bg-amber-950/30 p-5 text-sm text-amber-200 space-y-2">
        <div className="font-semibold text-xs uppercase tracking-wider text-amber-300">
          Guión no disponible
        </div>
        <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-words rounded bg-zinc-950/80 p-3 font-mono text-[11px] leading-relaxed text-amber-100">
          {errText}
        </pre>
      </div>
    );
  }

  const effectiveStatus = statusFromApi || jobStatus;
  const isPausedAfterScript = effectiveStatus === "paused_after_script";

  return (
    <div className="space-y-4">
      {/* Barra superior fija (sticky) */}
      <div className="sticky top-0 z-20 rounded-lg border border-zinc-800 bg-zinc-950/95 p-4 shadow-lg backdrop-blur">
        <div className="flex flex-col gap-3">
          {/* Fila 1: Título editable + estado de guardado + botones CTA */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-2">
                <input
                  type="text"
                  value={draftTitle}
                  onChange={(e) => setDraftTitle(e.target.value)}
                  aria-label="Título del guión"
                  className="min-w-[220px] flex-1 rounded border border-transparent bg-transparent px-1.5 py-0.5 text-sm font-semibold text-zinc-100 hover:border-zinc-700 focus:border-indigo-500 focus:bg-zinc-900 focus:outline-none"
                />
                {dirtyState.hasChanges ? (
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-500/15 px-2.5 py-0.5 text-[11px] font-medium text-amber-200">
                    <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />
                    Cambios sin guardar
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300">
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                    Guardado
                  </span>
                )}
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-3 px-1.5 text-xs text-zinc-400">
                <span>
                  <strong className="font-mono text-zinc-200">{liveStats.sceneCount}</strong>{" "}
                  escenas
                </span>
                <span>
                  <strong className="font-mono text-zinc-200">
                    {liveStats.totalWords.toLocaleString()}
                  </strong>{" "}
                  palabras
                </span>
                <span>
                  Duración estimada:{" "}
                  <strong className="font-mono text-zinc-200">
                    {formatDurationHuman(liveStats.estimatedDurationSec)}
                  </strong>
                </span>
                <span className="font-mono text-[11px] uppercase text-zinc-500">
                  {savedScript.language}
                </span>
              </div>
            </div>

            {/* Acciones principales */}
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={saving || !dirtyState.hasChanges || submittingPipeline !== null}
                onClick={() => void handleSaveScript()}
                className={`rounded px-3 py-2 text-xs font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                  dirtyState.hasChanges
                    ? "bg-indigo-600 text-white hover:bg-indigo-500"
                    : "border border-zinc-700 bg-zinc-800 text-zinc-300"
                }`}
              >
                {saving ? "Guardando..." : "Guardar guión"}
              </button>

              {isPausedAfterScript && (
                <button
                  type="button"
                  disabled={saving || submittingPipeline !== null}
                  onClick={() => void handleApproveScript()}
                  className="rounded bg-emerald-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {submittingPipeline === "approve"
                    ? "Aprobando..."
                    : "Aprobar guión y producir video"}
                </button>
              )}

              {!isPausedAfterScript && (hasVideo || hasAudio) && (
                <>
                  <button
                    type="button"
                    disabled={saving || submittingPipeline !== null}
                    onClick={() => void handleRerender("video")}
                    title="Re-renderiza el video desde la etapa 03 reutilizando el audio y las imágenes intactas"
                    className={`rounded px-3 py-2 text-xs font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                      highlightVideoRerender
                        ? "bg-indigo-600 text-white ring-2 ring-indigo-400/50 hover:bg-indigo-500"
                        : "border border-zinc-700 bg-zinc-800 text-zinc-100 hover:bg-zinc-700"
                    }`}
                  >
                    {submittingPipeline === "video"
                      ? "Encolando..."
                      : "Re-renderizar solo video"}
                  </button>

                  <button
                    type="button"
                    disabled={saving || submittingPipeline !== null}
                    onClick={() => void handleRerender("audio")}
                    title="Re-genera TTS, subtítulos y video (necesario si editaste texto narrado o pausas)"
                    className={`rounded px-3 py-2 text-xs font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                      highlightAudioRerender
                        ? "bg-amber-500 text-zinc-950 ring-2 ring-amber-400/60 hover:bg-amber-400"
                        : "border border-zinc-700 bg-zinc-800 text-zinc-100 hover:bg-zinc-700"
                    }`}
                  >
                    {submittingPipeline === "audio"
                      ? "Encolando..."
                      : "Re-generar audio y video"}
                  </button>
                </>
              )}
            </div>
          </div>

          {/* Fila 2: Buscador rápido de escenas */}
          <div className="flex flex-wrap items-center gap-2.5 border-t border-zinc-800/80 pt-2.5">
            <div className="relative flex-1 min-w-[220px]">
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Buscar por #escena (ej. 12), capítulo, narración o prompt visual..."
                className="w-full rounded border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-indigo-500 focus:outline-none"
              />
              {searchQuery && (
                <button
                  type="button"
                  onClick={() => setSearchQuery("")}
                  className="absolute right-2 top-1/2 -translate-y-1/2 rounded px-1.5 py-0.5 text-[10px] text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
                >
                  Limpiar
                </button>
              )}
            </div>
            <span className="font-mono text-[11px] text-zinc-400">
              Mostrando {filteredScenes.length} / {draftScenes.length} escenas
            </span>
          </div>
        </div>
      </div>

      {/* Alertas */}
      {actionError && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-200">
          {actionError}
        </div>
      )}
      {saveBanner && (
        <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
          {saveBanner}
        </div>
      )}

      {/* Tarjetas por escena */}
      {filteredScenes.length === 0 ? (
        <div className="rounded-lg border border-zinc-800 bg-zinc-900/40 p-8 text-center text-xs text-zinc-400">
          Ninguna escena coincide con &ldquo;{searchQuery}&rdquo;.
        </div>
      ) : (
        <div className="space-y-4">
          {filteredScenes.map((scene) => {
            const media = mediaBySceneId[scene.scene_id];
            const isRegenerating = Boolean(regeneratingByScene[scene.scene_id]);
            const sceneErr = sceneErrorByScene[scene.scene_id];
            const sceneOk = sceneSuccessByScene[scene.scene_id];
            const sceneWords = countWords(scene.narration_text);

            return (
              <article
                key={scene.scene_id}
                className="rounded-lg border border-zinc-800 bg-zinc-900/60 overflow-hidden"
              >
                {/* Cabecera de la tarjeta */}
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800/80 bg-zinc-900/90 px-4 py-2.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded bg-indigo-500/20 border border-indigo-500/40 px-2 py-0.5 font-mono text-xs font-semibold text-indigo-200">
                      Escena #{scene.scene_id}
                    </span>
                    {scene.chapter_title && (
                      <span className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-xs font-medium text-zinc-200">
                        {scene.chapter_title}
                      </span>
                    )}
                    <span className="rounded border border-zinc-800 bg-zinc-950/70 px-2 py-0.5 font-mono text-[11px] text-zinc-400">
                      mood: {scene.mood}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-400">
                    <span className="font-mono text-[11px] text-zinc-300">
                      {sceneWords} {sceneWords === 1 ? "palabra" : "palabras"}
                    </span>
                    <label className="flex items-center gap-1.5 text-[11px] text-zinc-400">
                      <span>Pausa (ms):</span>
                      <input
                        type="number"
                        min={0}
                        step={100}
                        value={scene.pause_after_ms}
                        onChange={(e) => {
                          const parsed = Number.parseInt(e.target.value, 10);
                          updateScene(scene.scene_id, {
                            pause_after_ms: Number.isNaN(parsed) ? 0 : Math.max(0, parsed),
                          });
                        }}
                        className="w-20 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                      />
                    </label>
                  </div>
                </div>

                {/* Cuerpo en 2 columnas: Narración (izq) | Visual (der) */}
                <div className="grid grid-cols-1 gap-4 p-4 lg:grid-cols-12">
                  {/* Columna izquierda: Narración */}
                  <div className="space-y-1.5 lg:col-span-7">
                    <label className="block text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                      Narración
                    </label>
                    <AutoResizeTextarea
                      value={scene.narration_text}
                      onChange={(val) =>
                        updateScene(scene.scene_id, { narration_text: val })
                      }
                      minRows={5}
                      placeholder="Texto narrado de la escena..."
                      className="w-full rounded border border-zinc-700/90 bg-zinc-950 p-3 font-sans text-sm leading-relaxed text-zinc-100 focus:border-indigo-500 focus:outline-none"
                    />
                  </div>

                  {/* Columna derecha: Imagen + Visual Prompt + Regenerar */}
                  <div className="space-y-3 lg:col-span-5">
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between">
                        <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                          Imagen de escena
                        </span>
                        {media?.image_exists && media.image_url && (
                          <button
                            type="button"
                            onClick={() =>
                              setLightbox({
                                sceneId: scene.scene_id,
                                url: media.image_url!,
                                prompt: scene.visual_prompt,
                              })
                            }
                            className="text-[11px] text-indigo-300 hover:text-indigo-200"
                          >
                            Ver en grande ↗
                          </button>
                        )}
                      </div>

                      {media?.image_exists && media.image_url ? (
                        <button
                          type="button"
                          onClick={() =>
                            setLightbox({
                              sceneId: scene.scene_id,
                              url: media.image_url!,
                              prompt: scene.visual_prompt,
                            })
                          }
                          className="group relative block w-full overflow-hidden rounded border border-zinc-800 bg-zinc-950 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                        >
                          <img
                            src={media.image_url}
                            alt={`Escena #${scene.scene_id}`}
                            loading="lazy"
                            className={`aspect-video w-full object-cover transition-opacity ${
                              isRegenerating ? "opacity-40" : "group-hover:opacity-90"
                            }`}
                          />
                          {isRegenerating && (
                            <div className="absolute inset-0 flex items-center justify-center bg-zinc-950/60 text-xs font-medium text-indigo-200">
                              Regenerando escena #{scene.scene_id}...
                            </div>
                          )}
                        </button>
                      ) : (
                        <div className="relative flex aspect-video w-full items-center justify-center rounded border border-dashed border-zinc-700 bg-zinc-950/80 px-4 text-center text-xs text-zinc-500">
                          {isRegenerating
                            ? `Generando imagen para escena #${scene.scene_id}...`
                            : "Imagen aún no generada"}
                        </div>
                      )}
                    </div>

                    <div className="space-y-1.5">
                      <label className="block text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                        Visual Prompt
                      </label>
                      <AutoResizeTextarea
                        value={scene.visual_prompt}
                        onChange={(val) =>
                          updateScene(scene.scene_id, { visual_prompt: val })
                        }
                        minRows={3}
                        placeholder="Descripción visual de la escena..."
                        className="w-full rounded border border-zinc-700/90 bg-zinc-950 p-2.5 font-mono text-xs leading-relaxed text-zinc-200 focus:border-indigo-500 focus:outline-none"
                      />
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <button
                        type="button"
                        disabled={isRegenerating || !scene.visual_prompt.trim()}
                        onClick={() => void handleRegenerateSingleImage(scene)}
                        className="rounded border border-indigo-500/50 bg-indigo-500/15 px-3 py-1.5 text-xs font-semibold text-indigo-200 hover:bg-indigo-500/25 disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        {isRegenerating
                          ? "Regenerando imagen..."
                          : "Regenerar solo esta imagen"}
                      </button>

                      {sceneOk && (
                        <span className="text-[11px] font-medium text-emerald-300">
                          {sceneOk}
                        </span>
                      )}
                    </div>

                    {sceneErr && (
                      <div className="rounded border border-rose-500/40 bg-rose-950/40 px-2.5 py-1.5 text-[11px] text-rose-200">
                        {sceneErr}
                      </div>
                    )}
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}

      {/* Modal lightbox para ver imagen en grande */}
      {lightbox && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4 backdrop-blur-sm"
          onClick={() => setLightbox(null)}
        >
          <div
            className="max-h-[90vh] w-full max-w-5xl space-y-3 rounded-lg border border-zinc-700 bg-zinc-950 p-4 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <span className="font-mono text-xs font-semibold text-zinc-200">
                Escena #{lightbox.sceneId}
              </span>
              <button
                type="button"
                onClick={() => setLightbox(null)}
                className="rounded border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-xs text-zinc-200 hover:bg-zinc-700"
              >
                Cerrar (Esc)
              </button>
            </div>
            <img
              src={lightbox.url}
              alt={`Escena #${lightbox.sceneId}`}
              className="max-h-[70vh] w-full rounded border border-zinc-800 object-contain bg-black"
            />
            <p className="rounded border border-zinc-800 bg-zinc-900/70 p-2.5 font-mono text-xs text-zinc-300">
              {lightbox.prompt}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
