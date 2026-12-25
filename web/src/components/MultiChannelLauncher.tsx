import { useEffect, useMemo, useState } from "react";
import { ApiRequestError, runBatch } from "../api";
import type { BatchRunItemPayload, CatalogChannelItem } from "../types";

export const DEFAULT_BOARD_CHANNELS: string[] = [
  "scifi_hfy_en",
  "horror_nosleep_en",
  "relatos_nocturnos_es",
  "confesiones_venganza_es",
];

export const EXCLUDED_DEFAULT_BOARD_CHANNELS = new Set<string>([
  "demo_en",
  "misterio_es",
]);

export const DEFAULT_VISIBLE_SLOTS = 4;

export const BOARD_CHANNELS_STORAGE_KEY = "yt_story_lab_board_channels_v3";

export interface SlotAccentStyle {
  border: string;
  headerBorder: string;
  badge: string;
  dot: string;
  accentText: string;
}

export const SLOT_ACCENT_PALETTE: readonly SlotAccentStyle[] = [
  {
    // 1. Azul / violeta (Bedtime History)
    border: "border-indigo-500/40",
    headerBorder: "border-t-indigo-500/80",
    badge: "bg-indigo-500/15 text-indigo-300 border-indigo-500/35",
    dot: "bg-indigo-400",
    accentText: "text-indigo-300",
  },
  {
    // 2. Ámbar / dorado (Uncharted Archive)
    border: "border-amber-500/40",
    headerBorder: "border-t-amber-500/80",
    badge: "bg-amber-500/15 text-amber-300 border-amber-500/35",
    dot: "bg-amber-400",
    accentText: "text-amber-300",
  },
  {
    // 3. Cian / azul nocturno (Relatos Nocturnos)
    border: "border-cyan-500/40",
    headerBorder: "border-t-cyan-500/80",
    badge: "bg-cyan-500/15 text-cyan-300 border-cyan-500/35",
    dot: "bg-cyan-400",
    accentText: "text-cyan-300",
  },
  {
    // 4. Rojo / carmesí (Confesiones de Venganza)
    border: "border-rose-500/40",
    headerBorder: "border-t-rose-500/80",
    badge: "bg-rose-500/15 text-rose-300 border-rose-500/35",
    dot: "bg-rose-500",
    accentText: "text-rose-300",
  },
  {
    // 5. Esmeralda (canales adicionales)
    border: "border-emerald-500/40",
    headerBorder: "border-t-emerald-500/80",
    badge: "bg-emerald-500/15 text-emerald-300 border-emerald-500/35",
    dot: "bg-emerald-400",
    accentText: "text-emerald-300",
  },
  {
    // 6. Violeta (canales adicionales)
    border: "border-violet-500/40",
    headerBorder: "border-t-violet-500/80",
    badge: "bg-violet-500/15 text-violet-300 border-violet-500/35",
    dot: "bg-violet-400",
    accentText: "text-violet-300",
  },
] as const;

const CHANNEL_ACCENT_BY_SLUG: Record<string, SlotAccentStyle> = {
  scifi_hfy_en: SLOT_ACCENT_PALETTE[0],
  horror_nosleep_en: SLOT_ACCENT_PALETTE[1],
  relatos_nocturnos_es: SLOT_ACCENT_PALETTE[2],
  confesiones_venganza_es: SLOT_ACCENT_PALETTE[3],
};

export function getSlotAccent(slotIdx: number, slug?: string): SlotAccentStyle {
  if (slug && CHANNEL_ACCENT_BY_SLUG[slug]) {
    return CHANNEL_ACCENT_BY_SLUG[slug];
  }
  return SLOT_ACCENT_PALETTE[slotIdx % SLOT_ACCENT_PALETTE.length];
}

export function isExcludedDefaultChannel(slug: string): boolean {
  const clean = slug.trim().toLowerCase();
  return EXCLUDED_DEFAULT_BOARD_CHANNELS.has(clean) || clean.startsWith("demo_");
}

export function loadStoredBoardChannels(availableSlugs: string[]): string[] {
  let raw: string[] = [];
  try {
    const saved = window.localStorage.getItem(BOARD_CHANNELS_STORAGE_KEY);
    if (saved) {
      const parsed = JSON.parse(saved);
      if (Array.isArray(parsed)) {
        raw = parsed.filter(
          (x): x is string => typeof x === "string" && x.trim().length > 0,
        );
      }
    }
  } catch {
    // ignore storage errors
  }

  const validSet = new Set([...availableSlugs, ...DEFAULT_BOARD_CHANNELS]);
  if (raw.length > 0) {
    const validSaved =
      availableSlugs.length > 0 ? raw.filter((slug) => validSet.has(slug)) : raw;
    if (validSaved.length > 0) {
      return validSaved;
    }
  }

  return [...DEFAULT_BOARD_CHANNELS];
}

export function saveStoredBoardChannels(channels: string[]): void {
  try {
    window.localStorage.setItem(BOARD_CHANNELS_STORAGE_KEY, JSON.stringify(channels));
  } catch {
    // ignore storage errors
  }
}

interface MultiChannelLauncherProps {
  open: boolean;
  channels: CatalogChannelItem[];
  selectedChannels: string[];
  onSelectedChannelsChange: (next: string[]) => void;
  onClose: () => void;
  onBatchCreated: (batchId: string, jobIds: string[]) => void;
  onOpenAdvancedCreator: () => void;
}

interface SlotDraft {
  count: number;
  topicsText: string;
}

function formatShortVoiceName(voiceId: string): string {
  const clean = voiceId.trim();
  // Edge pattern: en-US-ChristopherNeural -> Christopher
  const edgeMatch = clean.match(/^[a-z]{2}-[A-Z]{2}-([A-Za-z]+?)(?:Multilingual)?Neural$/);
  if (edgeMatch) return edgeMatch[1];
  // Kokoro pattern: bm_george -> George
  const kokoroMatch = clean.match(/^[a-z]{2}_([a-z0-9]+)$/i);
  if (kokoroMatch) {
    return kokoroMatch[1].charAt(0).toUpperCase() + kokoroMatch[1].slice(1);
  }
  return clean;
}

function summarizeChannelVoice(info: CatalogChannelItem): { label: string; title: string } {
  const rotation = info.config.tts.voice_rotation ?? "fixed";
  const pool = (info.config.tts.voice_pool ?? []).filter((v) => v.trim().length > 0);
  if (rotation !== "fixed" && pool.length > 0) {
    const modeLabel = rotation === "round_robin" ? "Rotación" : "Aleatoria";
    return {
      label: `${modeLabel}: ${pool.length} ${pool.length === 1 ? "voz" : "voces"}`,
      title: `${modeLabel} (${info.config.tts.provider}): ${pool.join(", ")}`,
    };
  }
  return {
    label: `Voz fija: ${formatShortVoiceName(info.config.tts.voice)}`,
    title: `Voz fija (${info.config.tts.provider}): ${info.config.tts.voice}`,
  };
}

function parseTopics(raw: string): string[] {
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
}

export function MultiChannelLauncher({
  open,
  channels,
  selectedChannels,
  onSelectedChannelsChange,
  onClose,
  onBatchCreated,
  onOpenAdvancedCreator,
}: MultiChannelLauncherProps) {
  const [drafts, setDrafts] = useState<SlotDraft[]>(() =>
    selectedChannels.map(() => ({ count: 1, topicsText: "" })),
  );
  const [testMode, setTestMode] = useState<boolean>(false);
  const [roundRobin, setRoundRobin] = useState<boolean>(true);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // Sincronizar cantidad de tarjetas con los slots visibles en el Tablero
  useEffect(() => {
    setDrafts((prev) => {
      if (prev.length === selectedChannels.length) return prev;
      return selectedChannels.map((_, idx) => prev[idx] ?? { count: 1, topicsText: "" });
    });
  }, [selectedChannels]);

  // Close on Escape
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !submitting) {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, submitting, onClose]);

  const channelMap = useMemo(() => {
    const map = new Map<string, CatalogChannelItem>();
    for (const ch of channels) {
      map.set(ch.slug, ch);
    }
    return map;
  }, [channels]);

  const slotCount = selectedChannels.length;
  const effectiveDrafts = useMemo<SlotDraft[]>(
    () => selectedChannels.map((_, idx) => drafts[idx] ?? { count: 1, topicsText: "" }),
    [selectedChannels, drafts],
  );

  const totalVideos = effectiveDrafts.reduce((sum, d) => sum + d.count, 0);
  const activeChannelIndices = effectiveDrafts
    .map((d, idx) => (d.count > 0 ? idx : -1))
    .filter((idx) => idx >= 0);
  const activeChannelCount = activeChannelIndices.length;

  const roundRobinDescription = useMemo(() => {
    const targetIndices =
      activeChannelIndices.length > 0
        ? activeChannelIndices
        : selectedChannels.map((_, idx) => idx);
    if (targetIndices.length <= 1) {
      return "Con 1 canal activo los videos se encolan de forma secuencial.";
    }
    const chain = targetIndices.map((idx) => `Canal ${idx + 1}`).join(" → ");
    return `Alterna ${chain} para tener videos listos en los ${targetIndices.length} cuanto antes.`;
  }, [activeChannelIndices, selectedChannels]);

  const launcherGridClass = useMemo(() => {
    if (slotCount <= 1) return "grid-cols-1";
    if (slotCount === 2) return "grid-cols-1 sm:grid-cols-2";
    if (slotCount === 3) return "grid-cols-1 md:grid-cols-3";
    if (slotCount === 4) return "grid-cols-1 sm:grid-cols-2";
    return "grid-cols-1 sm:grid-cols-2 lg:grid-cols-3";
  }, [slotCount]);

  const updateSlotChannel = (slotIdx: number, slug: string) => {
    const next = [...selectedChannels];
    next[slotIdx] = slug;
    onSelectedChannelsChange(next);
  };

  const updateSlotCount = (slotIdx: number, nextCount: number) => {
    const clamped = Math.max(0, Math.min(10, Math.floor(nextCount)));
    setDrafts((prev) => {
      const copy = selectedChannels.map((_, idx) => ({
        ...(prev[idx] ?? { count: 1, topicsText: "" }),
      }));
      copy[slotIdx].count = clamped;
      return copy;
    });
  };

  const updateSlotTopics = (slotIdx: number, text: string) => {
    const lines = parseTopics(text);
    setDrafts((prev) => {
      const copy = selectedChannels.map((_, idx) => ({
        ...(prev[idx] ?? { count: 1, topicsText: "" }),
      }));
      copy[slotIdx].topicsText = text;
      // Si estaba en 0 y el usuario escribe temas, sube automáticamente al número de líneas (tope 10)
      if (copy[slotIdx].count === 0 && lines.length > 0) {
        copy[slotIdx].count = Math.min(10, lines.length);
      }
      return copy;
    });
  };

  const handleSubmit = async () => {
    if (totalVideos <= 0 || submitting) return;
    setSubmitting(true);
    setError(null);

    try {
      // Construir cola por slot: cada video individual respeta su tema de línea i (si existe)
      const perSlotItems: BatchRunItemPayload[][] = selectedChannels.map((slug, slotIdx) => {
        const draft = effectiveDrafts[slotIdx];
        if (!slug || !draft || draft.count <= 0) return [];
        const topics = parseTopics(draft.topicsText);
        const list: BatchRunItemPayload[] = [];
        for (let i = 0; i < draft.count; i++) {
          const topic = topics[i] ?? null;
          list.push({
            base_channel: slug,
            count: 1,
            source_mode: topic ? "original" : "channel_default",
            custom_topic: topic,
            overrides: {},
            test_mode: testMode,
            pause_after_script: false,
          });
        }
        return list;
      });

      const orderedItems: BatchRunItemPayload[] = [];
      if (roundRobin) {
        const maxLen = perSlotItems.reduce((max, list) => Math.max(max, list.length), 0);
        for (let round = 0; round < maxLen; round++) {
          for (let s = 0; s < perSlotItems.length; s++) {
            const item = perSlotItems[s][round];
            if (item) orderedItems.push(item);
          }
        }
      } else {
        for (let s = 0; s < perSlotItems.length; s++) {
          orderedItems.push(...perSlotItems[s]);
        }
      }

      if (orderedItems.length === 0) {
        setError("Seleccioná al menos 1 video en alguno de los canales.");
        setSubmitting(false);
        return;
      }

      const resp = await runBatch({ items: orderedItems, round_robin: roundRobin });
      onBatchCreated(resp.batch_id, resp.job_ids);
      onClose();
    } catch (err) {
      if (err instanceof ApiRequestError) {
        setError(err.message);
      } else {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setSubmitting(false);
    }
  };

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/70 backdrop-blur-xs"
      onClick={(e) => {
        if (e.target === e.currentTarget && !submitting) onClose();
      }}
    >
      <div
        className={`flex h-full w-full flex-col border-l border-zinc-800 bg-zinc-950 shadow-2xl ${
          slotCount >= 4 ? "max-w-4xl" : "max-w-3xl"
        }`}
      >
        {/* Header del Drawer */}
        <div className="flex items-start justify-between gap-4 border-b border-zinc-800 px-6 py-4">
          <div>
            <div className="flex items-center gap-2">
              <span className="inline-flex h-6 w-6 items-center justify-center rounded-md bg-indigo-600 text-xs font-bold text-white">
                +
              </span>
              <h2 className="text-base font-semibold tracking-tight text-zinc-100">
                Lanzador Rápido Multi-Canal
              </h2>
            </div>
            <p className="mt-1 text-xs text-zinc-400">
              Encolá videos para tus {slotCount} {slotCount === 1 ? "canal" : "canales"} en segundos. Dejá los temas vacíos para usar la configuración automática de cada canal.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={submitting}
            className="rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100 disabled:opacity-50"
          >
            Esc ✕
          </button>
        </div>

        {/* Cuerpo scrolleable con las N tarjetas */}
        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-4">
          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-xs text-rose-200">
              {error}
            </div>
          )}

          <div className={`grid gap-4 ${launcherGridClass}`}>
            {selectedChannels.map((slug, slotIdx) => {
              const info = channelMap.get(slug);
              const draft = effectiveDrafts[slotIdx];
              const accent = getSlotAccent(slotIdx, slug);
              const topics = parseTopics(draft.topicsText);

              return (
                <div
                  key={slotIdx}
                  className={`flex flex-col rounded-xl border bg-zinc-900/70 p-4 space-y-3 transition-colors ${
                    draft.count > 0 ? accent.border : "border-zinc-800 opacity-80"
                  }`}
                >
                  {/* Selector de canal */}
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
                        <span className={`h-2 w-2 rounded-full ${accent.dot}`} />
                        Canal {slotIdx + 1}
                      </span>
                      {info && (
                        <span
                          className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${accent.badge}`}
                        >
                          {info.config.language.toUpperCase()} · {info.config.visual.mode}
                        </span>
                      )}
                    </div>

                    <select
                      value={slug}
                      onChange={(e) => updateSlotChannel(slotIdx, e.target.value)}
                      className="w-full rounded-md border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs font-medium text-zinc-100 focus:border-indigo-500 focus:outline-none"
                    >
                      {channels.map((ch) => (
                        <option key={ch.slug} value={ch.slug}>
                          {ch.config.name} ({ch.slug})
                        </option>
                      ))}
                      {!channelMap.has(slug) && (
                        <option value={slug}>{slug}</option>
                      )}
                    </select>

                    {info && (() => {
                      const voiceSummary = summarizeChannelVoice(info);
                      return (
                        <div
                          title={voiceSummary.title}
                          className="truncate text-[10px] text-zinc-400"
                        >
                          🎙 {voiceSummary.label}
                        </div>
                      );
                    })()}
                  </div>

                  {/* Contador 0..10 */}
                  <div className="flex items-center justify-between rounded-lg border border-zinc-800 bg-zinc-950/80 px-3 py-2">
                    <span className="text-xs text-zinc-400">Videos</span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => updateSlotCount(slotIdx, draft.count - 1)}
                        disabled={draft.count <= 0}
                        className="flex h-7 w-7 items-center justify-center rounded border border-zinc-700 bg-zinc-900 text-sm font-semibold text-zinc-200 hover:bg-zinc-800 disabled:opacity-35"
                        aria-label={`Restar video en canal ${slotIdx + 1}`}
                      >
                        −
                      </button>
                      <span className="w-6 text-center font-mono text-sm font-bold text-zinc-100 tabular-nums">
                        {draft.count}
                      </span>
                      <button
                        type="button"
                        onClick={() => updateSlotCount(slotIdx, draft.count + 1)}
                        disabled={draft.count >= 10}
                        className="flex h-7 w-7 items-center justify-center rounded border border-zinc-700 bg-zinc-900 text-sm font-semibold text-zinc-200 hover:bg-zinc-800 disabled:opacity-35"
                        aria-label={`Sumar video en canal ${slotIdx + 1}`}
                      >
                        +
                      </button>
                    </div>
                  </div>

                  {/* Textarea opcional de temas rápidos */}
                  <div className="flex flex-1 flex-col space-y-1">
                    <div className="flex items-center justify-between">
                      <label className="text-[11px] font-medium text-zinc-400">
                        Temas / prompts (opcional)
                      </label>
                      {topics.length > 0 && (
                        <span className="font-mono text-[10px] text-indigo-300">
                          {topics.length} {topics.length === 1 ? "línea" : "líneas"}
                        </span>
                      )}
                    </div>
                    <textarea
                      value={draft.topicsText}
                      onChange={(e) => updateSlotTopics(slotIdx, e.target.value)}
                      rows={5}
                      placeholder={
                        "1 línea = 1 video.\nVacío = generación automática del canal."
                      }
                      className="w-full flex-1 resize-none rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-2 text-xs text-zinc-200 placeholder:text-zinc-600 focus:border-indigo-500 focus:outline-none"
                    />
                    {draft.count > 0 && topics.length > 0 && (
                      <p className="text-[10px] text-zinc-500">
                        {topics.length >= draft.count
                          ? `Usará las primeras ${draft.count} líneas como tema.`
                          : `${topics.length} con tema + ${draft.count - topics.length} automático(s).`}
                      </p>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Controles globales del lote */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
            <div className="grid gap-3 sm:grid-cols-2">
              <label className="flex cursor-pointer items-start gap-3 rounded-lg border border-zinc-800 bg-zinc-950/70 p-3 hover:border-zinc-700">
                <input
                  type="checkbox"
                  checked={testMode}
                  onChange={(e) => setTestMode(e.target.checked)}
                  className="mt-0.5 h-4 w-4 accent-indigo-500"
                />
                <div>
                  <div className="text-xs font-semibold text-zinc-100">
                    Test Mode (30–45s)
                  </div>
                  <div className="text-[11px] text-zinc-400">
                    Videos cortos y rápidos para validar pipeline, voces y miniaturas.
                  </div>
                </div>
              </label>

              <label className="flex cursor-pointer items-start gap-3 rounded-lg border border-zinc-800 bg-zinc-950/70 p-3 hover:border-zinc-700">
                <input
                  type="checkbox"
                  checked={roundRobin}
                  onChange={(e) => setRoundRobin(e.target.checked)}
                  className="mt-0.5 h-4 w-4 accent-indigo-500"
                />
                <div>
                  <div className="text-xs font-semibold text-zinc-100">
                    Intercalar canales (Round-Robin)
                  </div>
                  <div className="text-[11px] text-zinc-400">
                    {roundRobinDescription}
                  </div>
                </div>
              </label>
            </div>
          </div>
        </div>

        {/* Footer del Drawer */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-zinc-800 bg-zinc-900/80 px-6 py-4">
          <div className="space-y-1">
            <div className="text-xs font-medium text-zinc-200">
              Total a encolar:{" "}
              <strong className="font-mono text-indigo-300">
                {totalVideos} {totalVideos === 1 ? "video" : "videos"}
              </strong>{" "}
              <span className="text-zinc-500">
                ({effectiveDrafts.map((d) => d.count).join(" + ")} en {activeChannelCount}{" "}
                {activeChannelCount === 1 ? "canal" : "canales"})
              </span>
            </div>
            <button
              type="button"
              onClick={() => {
                onClose();
                onOpenAdvancedCreator();
              }}
              className="text-[11px] text-zinc-400 underline decoration-zinc-700 underline-offset-2 hover:text-indigo-300"
            >
              Abrir creador avanzado (overrides)
            </button>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              disabled={submitting}
              className="rounded-md border border-zinc-700 bg-zinc-900 px-3.5 py-2 text-xs font-medium text-zinc-300 hover:bg-zinc-800 disabled:opacity-50"
            >
              Cancelar
            </button>
            <button
              type="button"
              onClick={() => void handleSubmit()}
              disabled={totalVideos === 0 || submitting}
              className="rounded-md bg-indigo-600 px-5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-45"
            >
              {submitting
                ? "Encolando lote..."
                : `Generar Lote (${totalVideos})`}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
