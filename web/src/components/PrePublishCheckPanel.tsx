import { useEffect, useMemo, useRef, useState } from "react";
import type {
  AudioManifest,
  JobListItem,
  MetadataDocument,
  ScriptBlueprint,
  ScriptQAReport,
} from "../types";

export interface PrePublishChecklistState {
  packagingOk: boolean;
  audioIntroOk: boolean;
  factsToneOk: boolean;
  overrideEnabled: boolean;
}

interface PrePublishCheckPanelProps {
  job: JobListItem;
  metadata: MetadataDocument | null;
  blueprint: ScriptBlueprint | null;
  scriptQa: ScriptQAReport | null;
  audioManifest: AudioManifest | null;
  videoSrc: string | null;
  thumbSrc: string | null;
  isBusy: boolean;
  savingPackaging: boolean;
  checklist: PrePublishChecklistState;
  onChecklistChange: (next: PrePublishChecklistState) => void;
  onQuickSavePackaging: (payload: {
    selected_title: string;
    thumbnail_eyebrow: string | null;
    thumbnail_hook: string | null;
  }) => Promise<void>;
  onRerunPackage: () => void;
  onUpload: () => void;
  onOpenThumbnailStudio?: (jobId: string) => void;
}

const INTRO_CHECK_LIMIT_SEC = 45;

function formatDurationBadge(sec: number | null): string {
  if (sec === null || !Number.isFinite(sec) || sec <= 0) return "0:45";
  const safe = Math.floor(sec);
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const rem = safe % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }
  return `${mins}:${String(rem).padStart(2, "0")}`;
}

function getQaBadgeConfig(qa: ScriptQAReport | null): {
  tone: "green" | "yellow" | "red" | "neutral";
  label: string;
  classes: string;
  dotClasses: string;
} {
  if (!qa) {
    return {
      tone: "neutral",
      label: "Sin reporte QA",
      classes: "border-zinc-700 bg-zinc-800/80 text-zinc-300",
      dotClasses: "bg-zinc-400",
    };
  }
  if (!qa.pass || qa.severity === "blocker") {
    return {
      tone: "red",
      label: `QA Bloqueante (${qa.issues.length} hallazgo${qa.issues.length === 1 ? "" : "s"})`,
      classes: "border-rose-500/50 bg-rose-500/15 text-rose-200",
      dotClasses: "bg-rose-400",
    };
  }
  if (
    qa.severity === "minor" ||
    qa.issues.length > 0 ||
    qa.blocks_to_regenerate.length > 0
  ) {
    return {
      tone: "yellow",
      label: `QA Advertencias (${qa.issues.length} · ${qa.blocks_to_regenerate.length} regen)`,
      classes: "border-amber-500/50 bg-amber-500/15 text-amber-200",
      dotClasses: "bg-amber-400",
    };
  }
  return {
    tone: "green",
    label: "QA OK · Sin alertas",
    classes: "border-emerald-500/50 bg-emerald-500/15 text-emerald-200",
    dotClasses: "bg-emerald-400",
  };
}

const ISSUE_TYPE_LABELS: Record<string, string> = {
  continuity_reset: "Reset continuidad",
  prop_contradiction: "Contradicción prop",
  fact_hallucination: "Posible alucinación",
  tone_mismatch: "Desajuste tono",
  ai_cliche: "Cliché IA",
};

export function PrePublishCheckPanel({
  job,
  metadata,
  blueprint,
  scriptQa,
  audioManifest,
  videoSrc,
  thumbSrc,
  isBusy,
  savingPackaging,
  checklist,
  onChecklistChange,
  onQuickSavePackaging,
  onRerunPackage,
  onUpload,
  onOpenThumbnailStudio,
}: PrePublishCheckPanelProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [introCheckActive, setIntroCheckActive] = useState<boolean>(false);
  const [introTimeSec, setIntroTimeSec] = useState<number>(0);

  const activeTitle = useMemo(() => {
    if (!metadata) return job.title ?? "Sin título";
    return (
      metadata.title_options[metadata.selected_title_index] ??
      metadata.title_options[0] ??
      job.title ??
      "Sin título"
    );
  }, [metadata, job.title]);

  // Editor inline rápido de packaging
  const [editingPackaging, setEditingPackaging] = useState<boolean>(false);
  const [draftTitle, setDraftTitle] = useState<string>(activeTitle);
  const [draftEyebrow, setDraftEyebrow] = useState<string>(metadata?.thumbnail_eyebrow ?? "");
  const [draftHook, setDraftHook] = useState<string>(metadata?.thumbnail_hook ?? "");

  useEffect(() => {
    setDraftTitle(activeTitle);
    setDraftEyebrow(metadata?.thumbnail_eyebrow ?? "");
    setDraftHook(metadata?.thumbnail_hook ?? "");
  }, [activeTitle, metadata?.thumbnail_eyebrow, metadata?.thumbnail_hook]);

  const effectiveLimitSec = useMemo(() => {
    const dur = job.duration_sec ?? audioManifest?.duration_sec ?? null;
    if (dur && dur > 0 && dur < INTRO_CHECK_LIMIT_SEC) {
      return Math.ceil(dur);
    }
    return INTRO_CHECK_LIMIT_SEC;
  }, [job.duration_sec, audioManifest?.duration_sec]);

  const handleToggleIntro45 = () => {
    const el = videoRef.current;
    if (!el) return;

    if (introCheckActive) {
      el.pause();
      setIntroCheckActive(false);
      return;
    }

    el.currentTime = 0;
    setIntroTimeSec(0);
    setIntroCheckActive(true);
    void el.play().catch(() => {
      setIntroCheckActive(false);
    });
  };

  const handleVideoTimeUpdate = () => {
    const el = videoRef.current;
    if (!el) return;
    const current = el.currentTime;
    setIntroTimeSec(current);
    if (introCheckActive && current >= effectiveLimitSec) {
      el.pause();
      setIntroCheckActive(false);
    }
  };

  const handleSaveInlinePackaging = async () => {
    const cleanTitle = draftTitle.trim();
    if (!cleanTitle) return;
    await onQuickSavePackaging({
      selected_title: cleanTitle,
      thumbnail_eyebrow: draftEyebrow.trim() || null,
      thumbnail_hook: draftHook.trim() || null,
    });
    setEditingPackaging(false);
  };

  const qaBadge = getQaBadgeConfig(scriptQa);
  const checkedCount =
    Number(checklist.packagingOk) +
    Number(checklist.audioIntroOk) +
    Number(checklist.factsToneOk);
  const allChecked = checkedCount === 3;
  const gateUnlocked = allChecked || checklist.overrideEnabled;
  const canUpload = gateUnlocked && !isBusy && Boolean(videoSrc) && Boolean(metadata);

  const channelInitials = job.channel_id
    .split(/[_-]/)
    .filter(Boolean)
    .slice(0, 2)
    .map((p) => p[0]?.toUpperCase() ?? "")
    .join("");

  const entities = blueprint?.fact_sheet?.entities ?? [];
  const keyDates = blueprint?.fact_sheet?.key_dates ?? [];

  return (
    <section
      aria-label="Pre-Publish Check"
      className="rounded-xl border border-indigo-500/35 bg-zinc-900/85 p-4 shadow-lg shadow-black/30 space-y-4"
    >
      {/* Cabecera compacta */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 pb-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <span className="inline-flex h-6 items-center rounded-md bg-indigo-500/20 border border-indigo-500/40 px-2 font-mono text-[11px] font-semibold text-indigo-200">
            QA GATE
          </span>
          <h3 className="text-sm font-semibold tracking-tight text-zinc-100">
            Pre-Publish Check
          </h3>
          <span className="text-xs text-zinc-400">
            Revisión rápida de 2–3 min antes de subir a YouTube
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${qaBadge.classes}`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${qaBadge.dotClasses}`} />
            {qaBadge.label}
          </span>
          <span
            className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
              allChecked
                ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-200"
                : checklist.overrideEnabled
                  ? "border-amber-500/50 bg-amber-500/15 text-amber-200"
                  : "border-zinc-700 bg-zinc-950 text-zinc-300"
            }`}
          >
            {allChecked
              ? "3/3 LISTO"
              : checklist.overrideEnabled
                ? `${checkedCount}/3 · OVERRIDE`
                : `${checkedCount}/3 CHECKS`}
          </span>
        </div>
      </div>

      {/* Grid compacto de 1 sola pantalla: Fila superior (Packaging + Primeros 45s) */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* 1. Packaging lado a lado: Grande + Simulador Móvil + Campos + Acciones */}
        <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-3.5 xl:col-span-7 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
              1. Packaging lado a lado
            </h4>
            <div className="flex flex-wrap items-center gap-1.5">
              {metadata && (
                <button
                  type="button"
                  onClick={() => setEditingPackaging((v) => !v)}
                  className="rounded border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:bg-zinc-700"
                >
                  {editingPackaging ? "Cancelar edición" : "Editar textos"}
                </button>
              )}
              {onOpenThumbnailStudio && (
                <button
                  type="button"
                  onClick={() => onOpenThumbnailStudio(job.job_id)}
                  className="rounded border border-indigo-500/50 bg-indigo-500/15 px-2.5 py-1 text-[11px] font-semibold text-indigo-200 hover:bg-indigo-500/25"
                >
                  Thumbnail Studio
                </button>
              )}
              <button
                type="button"
                disabled={isBusy}
                onClick={onRerunPackage}
                className="rounded border border-amber-500/40 bg-amber-500/10 px-2.5 py-1 text-[11px] font-semibold text-amber-200 hover:bg-amber-500/20 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Regenerar packaging
              </button>
            </div>
          </div>

          {/* Miniatura Grande + Miniatura Móvil lado a lado */}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-12 items-start">
            {/* Grande (Desktop / 1280x720) */}
            <div className="md:col-span-7 space-y-1">
              <span className="block font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                Miniatura final (1280×720)
              </span>
              {thumbSrc ? (
                <img
                  src={thumbSrc}
                  alt={`Miniatura final ${job.job_id}`}
                  className="aspect-video w-full rounded-md border border-zinc-800 object-cover bg-black"
                />
              ) : (
                <div className="flex aspect-video w-full items-center justify-center rounded-md border border-zinc-800 bg-zinc-900 text-xs text-zinc-500">
                  `06_thumbnail.png` no disponible
                </div>
              )}
            </div>

            {/* Simulador Móvil (YouTube celular) */}
            <div className="md:col-span-5 space-y-1">
              <span className="block font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                Vista móvil (YouTube)
              </span>
              <div className="mx-auto max-w-[236px] overflow-hidden rounded-xl border border-zinc-800 bg-[#0f0f0f] shadow-md">
                <div className="relative aspect-video w-full bg-zinc-950">
                  {thumbSrc ? (
                    <img
                      src={thumbSrc}
                      alt={`Vista móvil ${job.job_id}`}
                      className="h-full w-full object-cover"
                    />
                  ) : (
                    <div className="flex h-full w-full items-center justify-center text-[10px] text-zinc-600">
                      Sin miniatura
                    </div>
                  )}
                  <span className="absolute bottom-1 right-1 rounded bg-black/85 px-1 py-0.5 font-mono text-[9px] font-semibold text-white">
                    {formatDurationBadge(job.duration_sec)}
                  </span>
                </div>
                <div className="flex gap-2 p-2">
                  <div className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-indigo-600 text-[9px] font-bold text-white">
                    {channelInitials || "YT"}
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="line-clamp-2 text-[11px] font-medium leading-tight text-[#f1f1f1]">
                      {activeTitle}
                    </p>
                    <p className="mt-0.5 truncate text-[9px] text-[#aaaaaa]">
                      {job.channel_id} · recién publicado
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Datos de Packaging: title, thumbnail_eyebrow, thumbnail_hook */}
          {editingPackaging ? (
            <div className="rounded-md border border-indigo-500/30 bg-zinc-900/90 p-3 space-y-2.5">
              <div className="space-y-1">
                <label className="block text-[10px] font-mono uppercase text-zinc-400">
                  title (título activo)
                </label>
                <input
                  type="text"
                  value={draftTitle}
                  onChange={(e) => setDraftTitle(e.target.value)}
                  maxLength={100}
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <div className="space-y-1">
                  <label className="block text-[10px] font-mono uppercase text-zinc-400">
                    thumbnail_eyebrow
                  </label>
                  <input
                    type="text"
                    value={draftEyebrow}
                    onChange={(e) => setDraftEyebrow(e.target.value)}
                    placeholder="Ej. 1845 · 129 MEN VANISHED"
                    className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                  />
                </div>
                <div className="space-y-1">
                  <label className="block text-[10px] font-mono uppercase text-zinc-400">
                    thumbnail_hook
                  </label>
                  <input
                    type="text"
                    value={draftHook}
                    onChange={(e) => setDraftHook(e.target.value)}
                    placeholder="2 a 4 palabras"
                    className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                  />
                </div>
              </div>
              <div className="flex items-center justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => setEditingPackaging(false)}
                  className="rounded border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-[11px] text-zinc-300 hover:bg-zinc-700"
                >
                  Cancelar
                </button>
                <button
                  type="button"
                  disabled={savingPackaging || !draftTitle.trim()}
                  onClick={() => void handleSaveInlinePackaging()}
                  className="rounded bg-emerald-600 px-3 py-1 text-[11px] font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                >
                  {savingPackaging ? "Guardando..." : "Guardar textos"}
                </button>
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-2 rounded-md border border-zinc-800/80 bg-zinc-900/60 p-2.5 sm:grid-cols-3">
              <div className="sm:col-span-3">
                <span className="block font-mono text-[10px] uppercase text-zinc-500">title</span>
                <p className="text-xs font-semibold text-zinc-100 leading-snug">{activeTitle}</p>
              </div>
              <div className="sm:col-span-2">
                <span className="block font-mono text-[10px] uppercase text-zinc-500">
                  thumbnail_eyebrow
                </span>
                <p className="font-mono text-xs text-amber-200/90">
                  {metadata?.thumbnail_eyebrow || "—"}
                </p>
              </div>
              <div>
                <span className="block font-mono text-[10px] uppercase text-zinc-500">
                  thumbnail_hook
                </span>
                <p className="font-mono text-xs font-semibold text-indigo-200">
                  {metadata?.thumbnail_hook || "—"}
                </p>
              </div>
            </div>
          )}
        </div>

        {/* 2. Chequeo de los primeros 45 segundos */}
        <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-3.5 xl:col-span-5 flex flex-col justify-between space-y-3">
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h4 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
                2. Chequeo primeros {effectiveLimitSec}s
              </h4>
              <button
                type="button"
                disabled={!videoSrc}
                onClick={handleToggleIntro45}
                className={`rounded px-3 py-1.5 text-xs font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                  introCheckActive
                    ? "bg-amber-500 text-zinc-950 hover:bg-amber-400"
                    : "bg-indigo-600 text-white hover:bg-indigo-500"
                }`}
              >
                {introCheckActive
                  ? `Detener (${Math.min(effectiveLimitSec, Math.floor(introTimeSec))}s / ${effectiveLimitSec}s)`
                  : `▶ Escuchar primeros ${effectiveLimitSec}s`}
              </button>
            </div>

            <div className="overflow-hidden rounded-md border border-zinc-800 bg-black">
              {videoSrc ? (
                <video
                  ref={videoRef}
                  key={videoSrc}
                  src={videoSrc}
                  controls
                  preload="metadata"
                  onTimeUpdate={handleVideoTimeUpdate}
                  onPause={() => setIntroCheckActive(false)}
                  onEnded={() => setIntroCheckActive(false)}
                  className="aspect-video w-full bg-black"
                />
              ) : (
                <div className="flex aspect-video w-full items-center justify-center bg-zinc-900 text-xs text-zinc-500">
                  `05_final.mp4` todavía no disponible.
                </div>
              )}
            </div>

            {/* Barra de progreso de la ventana de 45s */}
            <div className="space-y-1">
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                <div
                  className={`h-full transition-all duration-150 ${
                    introCheckActive ? "bg-indigo-500" : "bg-zinc-600"
                  }`}
                  style={{
                    width: `${Math.min(100, (introTimeSec / Math.max(1, effectiveLimitSec)) * 100)}%`,
                  }}
                />
              </div>
              <div className="flex items-center justify-between text-[11px] text-zinc-400">
                <span>Validá gancho, voz, volumen de música y coherencia visual.</span>
                {audioManifest && (
                  <span className="font-mono text-[10px] text-zinc-300 shrink-0 ml-2">
                    {audioManifest.lufs_measured.toFixed(1)} LUFS
                  </span>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Fila inferior: 3. Resumen QA + Blueprint (izquierda) | 4. Checklist + Publicación (derecha) */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* 3. Resumen de 02b_script_qa.json + Entidades y Fechas de 02a_blueprint.json */}
        <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-3.5 xl:col-span-7 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
              3. Auditoría de guión (`02b_script_qa`) y hechos (`02a_blueprint`)
            </h4>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${qaBadge.classes}`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${qaBadge.dotClasses}`} />
              {qaBadge.label}
            </span>
          </div>

          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {/* Bloque QA */}
            <div className="rounded-md border border-zinc-800/90 bg-zinc-900/60 p-2.5 space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                  02b_script_qa.json
                </span>
                {scriptQa && (
                  <span className="font-mono text-[10px] text-zinc-400">
                    severidad: <strong className="text-zinc-200">{scriptQa.severity}</strong>
                  </span>
                )}
              </div>

              {!scriptQa ? (
                <p className="text-xs text-zinc-500">
                  No existe `02b_script_qa.json` para este job.
                </p>
              ) : (
                <>
                  {scriptQa.blocks_to_regenerate.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                      <span className="text-amber-300/90 font-medium">
                        Bloques regenerados:
                      </span>
                      {scriptQa.blocks_to_regenerate.map((bIdx) => (
                        <span
                          key={bIdx}
                          className="rounded border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[10px] text-amber-200"
                        >
                          #{bIdx}
                        </span>
                      ))}
                    </div>
                  )}

                  {scriptQa.issues.length === 0 ? (
                    <p className="text-xs text-emerald-300/90">
                      Sin advertencias de continuidad, hechos ni clichés detectados.
                    </p>
                  ) : (
                    <div className="max-h-44 space-y-2 overflow-y-auto pr-1">
                      {Object.entries(
                        scriptQa.issues.reduce<Record<string, typeof scriptQa.issues>>(
                          (acc, issue) => {
                            const key = issue.type || "other";
                            (acc[key] ??= []).push(issue);
                            return acc;
                          },
                          {},
                        ),
                      ).map(([ruleKey, ruleIssues]) => (
                        <div
                          key={ruleKey}
                          className="rounded border border-zinc-800 bg-zinc-950/80 p-2 text-[11px] space-y-1.5"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-mono text-[10px] font-semibold text-amber-300">
                              {ISSUE_TYPE_LABELS[ruleKey] ?? ruleKey}
                            </span>
                            <span className="rounded bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] text-amber-200">
                              {ruleIssues.length}
                            </span>
                          </div>
                          {ruleIssues.map((issue, idx) => (
                            <div
                              key={`${ruleKey}-${issue.block_index}-${idx}`}
                              className="border-t border-zinc-800/70 pt-1 first:border-t-0 first:pt-0"
                            >
                              <span className="font-mono text-[10px] text-zinc-400">
                                Bloque #{issue.block_index}:
                              </span>
                              <p className="text-zinc-300 line-clamp-2">
                                “{issue.quote}”
                              </p>
                              <p className="text-[10px] text-zinc-500 line-clamp-2">
                                Fix: {issue.fix_instruction}
                              </p>
                            </div>
                          ))}
                        </div>
                      ))}
                    </div>
                  )}
                </>
              )}
            </div>

            {/* Bloque Entidades y Fechas del Blueprint */}
            <div className="rounded-md border border-zinc-800/90 bg-zinc-900/60 p-2.5 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                  02a_blueprint.json
                </span>
                {blueprint && (
                  <span className="truncate font-mono text-[10px] text-zinc-400">
                    {blueprint.tone_profile}
                  </span>
                )}
              </div>

              {!blueprint ? (
                <p className="text-xs text-zinc-500">
                  No existe `02a_blueprint.json` para este job.
                </p>
              ) : (
                <div className="max-h-36 space-y-2 overflow-y-auto pr-1">
                  <p className="text-[11px] text-zinc-300 leading-snug">
                    <span className="text-zinc-500">Época:</span> {blueprint.era_and_setting}
                  </p>

                  {entities.length > 0 && (
                    <div>
                      <span className="block font-mono text-[10px] uppercase text-zinc-500 mb-1">
                        Entidades ({entities.length})
                      </span>
                      <div className="flex flex-wrap gap-1">
                        {entities.slice(0, 8).map((ent, idx) => (
                          <span
                            key={`${ent.name}-${idx}`}
                            title={`${ent.type}: ${ent.verified_role_or_detail}`}
                            className="inline-flex items-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 text-[10px] text-zinc-200"
                          >
                            <span className="font-semibold">{ent.name}</span>
                            <span className="text-zinc-500">({ent.type})</span>
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {keyDates.length > 0 && (
                    <div>
                      <span className="block font-mono text-[10px] uppercase text-zinc-500 mb-1">
                        Fechas clave ({keyDates.length})
                      </span>
                      <ul className="space-y-1">
                        {keyDates.slice(0, 6).map((kd, idx) => (
                          <li key={`${kd.date}-${idx}`} className="text-[11px] text-zinc-300 leading-snug">
                            <span className="font-mono font-semibold text-indigo-300 mr-1.5">
                              {kd.date}
                            </span>
                            <span>{kd.event}</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {entities.length === 0 && keyDates.length === 0 && (
                    <p className="text-xs text-zinc-500">
                      Sin entidades ni fechas registradas en el fact sheet.
                    </p>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* 4. Checklist manual tildable + Override + Botón de publicación */}
        <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-3.5 xl:col-span-5 flex flex-col justify-between space-y-3">
          <div className="space-y-2.5">
            <h4 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
              4. Checklist manual antes de subir
            </h4>

            <div className="space-y-1.5">
              <label
                className={`flex cursor-pointer items-center gap-2.5 rounded-md border px-3 py-2 text-xs transition-colors ${
                  checklist.packagingOk
                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-100"
                    : "border-zinc-800 bg-zinc-900/70 text-zinc-200 hover:border-zinc-700"
                }`}
              >
                <input
                  type="checkbox"
                  checked={checklist.packagingOk}
                  onChange={(e) =>
                    onChecklistChange({ ...checklist, packagingOk: e.target.checked })
                  }
                  className="h-3.5 w-3.5 accent-emerald-500"
                />
                <span>Miniatura y título coherentes</span>
              </label>

              <label
                className={`flex cursor-pointer items-center gap-2.5 rounded-md border px-3 py-2 text-xs transition-colors ${
                  checklist.audioIntroOk
                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-100"
                    : "border-zinc-800 bg-zinc-900/70 text-zinc-200 hover:border-zinc-700"
                }`}
              >
                <input
                  type="checkbox"
                  checked={checklist.audioIntroOk}
                  onChange={(e) =>
                    onChecklistChange({ ...checklist, audioIntroOk: e.target.checked })
                  }
                  className="h-3.5 w-3.5 accent-emerald-500"
                />
                <span>Audio y primeros 45s OK</span>
              </label>

              <label
                className={`flex cursor-pointer items-center gap-2.5 rounded-md border px-3 py-2 text-xs transition-colors ${
                  checklist.factsToneOk
                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-100"
                    : "border-zinc-800 bg-zinc-900/70 text-zinc-200 hover:border-zinc-700"
                }`}
              >
                <input
                  type="checkbox"
                  checked={checklist.factsToneOk}
                  onChange={(e) =>
                    onChecklistChange({ ...checklist, factsToneOk: e.target.checked })
                  }
                  className="h-3.5 w-3.5 accent-emerald-500"
                />
                <span>Hechos/tono verificados</span>
              </label>
            </div>
          </div>

          <div className="space-y-2.5 border-t border-zinc-800 pt-2.5">
            <label className="flex cursor-pointer items-center justify-between gap-2 text-[11px] text-zinc-400">
              <span>Forzar subida sin completar checklist (override)</span>
              <input
                type="checkbox"
                checked={checklist.overrideEnabled}
                onChange={(e) =>
                  onChecklistChange({ ...checklist, overrideEnabled: e.target.checked })
                }
                className="h-3.5 w-3.5 accent-amber-500"
              />
            </label>

            <button
              type="button"
              disabled={!canUpload}
              onClick={onUpload}
              title={
                gateUnlocked
                  ? "Subir video en modo privado a YouTube"
                  : "Completá los 3 checks o activá el override para habilitar la subida"
              }
              className={`w-full rounded-md px-4 py-2.5 text-xs font-semibold transition-colors ${
                canUpload
                  ? allChecked
                    ? "bg-emerald-600 text-white shadow-sm hover:bg-emerald-500"
                    : "bg-amber-600 text-white shadow-sm hover:bg-amber-500"
                  : "cursor-not-allowed border border-zinc-700 bg-zinc-800/80 text-zinc-500"
              }`}
            >
              {allChecked
                ? "✓ Subir a Borradores (Private)"
                : checklist.overrideEnabled
                  ? "⚠ Subir con Override (Private)"
                  : `Subir a Borradores (faltan ${3 - checkedCount} checks)`}
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}
