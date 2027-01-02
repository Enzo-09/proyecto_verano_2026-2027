import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  fetchCatalog,
  fetchJobDetail,
  fetchJobScenesMedia,
  generateThumbnailBackground,
  renderThumbnailVariants,
  selectOfficialThumbnail,
  uploadThumbnailBackground,
} from "../api";
import type {
  CatalogChannelItem,
  CatalogThumbnailTemplate,
  JobDetailResponse,
  JobListItem,
  SceneMediaItem,
  ThumbnailVariantItem,
} from "../types";

interface ThumbnailStudioViewProps {
  jobs: JobListItem[];
  initialJobId?: string | null;
  onJobChange?: (jobId: string) => void;
  onThumbnailSaved?: () => void;
}

const HEX_COLOR_RE = /^#[0-9A-Fa-f]{6}$/;

const CHANNEL_COLOR_PRESETS: Array<{ label: string; color: string }> = [
  { label: "Sci-Fi Cyan", color: "#22D3EE" },
  { label: "Horror Red", color: "#DC2626" },
  { label: "Misterio Gold", color: "#F59E0B" },
  { label: "Noir Violet", color: "#A855F7" },
  { label: "Signal Green", color: "#10B981" },
];

const TEMPLATE_VISUAL_STYLES: Record<
  string,
  { accent: string; badge: string; desc: string }
> = {
  scifi_cinematic: {
    accent: "from-cyan-500/30 via-slate-900 to-amber-500/20",
    badge: "HUD · Cyan/Amber",
    desc: "Marco HUD sci-fi con barra lateral luminosa",
  },
  horror_high_contrast: {
    accent: "from-red-600/35 via-zinc-950 to-red-950/30",
    badge: "Alto Contraste",
    desc: "Fondo desaturado dramático con tipografía Impact",
  },
  mystery_editorial: {
    accent: "from-amber-500/30 via-slate-900 to-slate-950",
    badge: "Editorial",
    desc: "Encuadre documental limpio con franja vertical",
  },
};

function countWords(text: string): number {
  const cleaned = text.trim();
  if (!cleaned) return 0;
  return cleaned.split(/\s+/).filter(Boolean).length;
}

function formatDurationBadge(sec: number | null | undefined): string {
  if (!sec || sec <= 0) return "12:34";
  const total = Math.floor(sec);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) {
    return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }
  return `${m}:${String(s).padStart(2, "0")}`;
}

function appendCacheBuster(url: string, ts: number): string {
  if (!url) return url;
  if (url.includes("t=")) {
    return url.replace(/([?&])t=\d+/, `$1t=${ts}`);
  }
  return url.includes("?") ? `${url}&t=${ts}` : `${url}?t=${ts}`;
}

function fallbackHookFromTitle(title: string | null | undefined): string {
  if (!title) return "THE UNTOLD SIGNAL";
  const words = title.trim().split(/\s+/).filter(Boolean);
  if (words.length >= 2) {
    return words.slice(0, Math.min(4, words.length)).join(" ").toUpperCase();
  }
  return "THE UNTOLD SIGNAL";
}

function stripTemplateExt(templatePath: string | null | undefined): string {
  if (!templatePath) return "mystery_editorial";
  const base = templatePath.split("/").pop() ?? templatePath;
  return base.replace(/\.html$/i, "");
}

export function ThumbnailStudioView({
  jobs,
  initialJobId,
  onJobChange,
  onThumbnailSaved,
}: ThumbnailStudioViewProps) {
  const [selectedJobId, setSelectedJobId] = useState<string>(() => {
    if (initialJobId) return initialJobId;
    return jobs[0]?.job_id ?? "";
  });

  // Catálogo
  const [templates, setTemplates] = useState<CatalogThumbnailTemplate[]>([]);
  const [channels, setChannels] = useState<CatalogChannelItem[]>([]);

  // Contexto del job cargado
  const [detail, setDetail] = useState<JobDetailResponse | null>(null);
  const [backgrounds, setBackgrounds] = useState<SceneMediaItem[]>([]);
  const [loadingJob, setLoadingJob] = useState<boolean>(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  // Controles en vivo
  const [templateId, setTemplateId] = useState<string>("mystery_editorial");
  const [backgroundPath, setBackgroundPath] = useState<string>("");
  const [hookText, setHookText] = useState<string>("");
  const [subtitleBadge, setSubtitleBadge] = useState<string>("");
  const [accentColor, setAccentColor] = useState<string>("#F59E0B");
  const [hexInput, setHexInput] = useState<string>("#F59E0B");

  // Upload & Generate BG
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [uploadingBg, setUploadingBg] = useState<boolean>(false);
  const [showGenPanel, setShowGenPanel] = useState<boolean>(false);
  const [genPrompt, setGenPrompt] = useState<string>("");
  const [genStyle, setGenStyle] = useState<string>("cinematic atmospheric 16:9");
  const [generatingBg, setGeneratingBg] = useState<boolean>(false);

  // Render & Variantes
  const [rendering, setRendering] = useState<boolean>(false);
  const [variants, setVariants] = useState<ThumbnailVariantItem[]>([]);
  const [activeVariantIdx, setActiveVariantIdx] = useState<number>(0);

  // Guardar oficial
  const [savingOfficial, setSavingOfficial] = useState<boolean>(false);
  const [officialThumbUrl, setOfficialThumbUrl] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [cacheTs, setCacheTs] = useState<number>(() => Date.now());

  // Sincronizar si cambia initialJobId o se cargan los jobs por primera vez
  useEffect(() => {
    if (initialJobId && initialJobId !== selectedJobId) {
      setSelectedJobId(initialJobId);
    } else if (!selectedJobId && jobs.length > 0) {
      setSelectedJobId(jobs[0].job_id);
    }
  }, [initialJobId, jobs, selectedJobId]);

  // Cargar catálogo (plantillas y canales)
  useEffect(() => {
    void (async () => {
      try {
        const cat = await fetchCatalog();
        setTemplates(cat.thumbnail_templates);
        setChannels(cat.channels);
      } catch {
        // fallback silencioso
      }
    })();
  }, []);

  const channelInfo = useMemo(() => {
    if (!detail) return null;
    return channels.find((c) => c.slug === detail.job.channel_id) ?? null;
  }, [channels, detail]);

  const loadJobContext = useCallback(
    async (jobId: string) => {
      if (!jobId) return;
      setLoadingJob(true);
      setLoadError(null);
      setActionError(null);
      setStatusMessage(null);
      setVariants([]);
      setActiveVariantIdx(0);

      try {
        const [jobDetail, scenesRes] = await Promise.all([
          fetchJobDetail(jobId),
          fetchJobScenesMedia(jobId),
        ]);
        setDetail(jobDetail);
        setBackgrounds(scenesRes.items);

        const now = Date.now();
        setCacheTs(now);
        setOfficialThumbUrl(
          jobDetail.media.thumbnail_url
            ? appendCacheBuster(jobDetail.media.thumbnail_url, now)
            : null,
        );

        const matchedChannel = channels.find(
          (c) => c.slug === jobDetail.job.channel_id,
        );
        const savedParams = jobDetail.metadata?.thumbnail_params;

        const defaultTpl = savedParams?.template_id
          ? stripTemplateExt(savedParams.template_id)
          : stripTemplateExt(matchedChannel?.config.packaging.thumbnail_template);
        setTemplateId(defaultTpl);

        const initialHook =
          jobDetail.metadata?.thumbnail_hook?.trim() ||
          fallbackHookFromTitle(
            jobDetail.metadata?.title_options?.[
              jobDetail.metadata.selected_title_index
            ] ?? jobDetail.script?.title,
          );
        setHookText(initialHook);

        const isSleepChannel =
          defaultTpl.toLowerCase() === "sleep_history" ||
          matchedChannel?.config.channel_mode === "sleep_history";
        const initialBadge =
          savedParams?.subtitle_badge !== undefined
            ? savedParams.subtitle_badge
            : (jobDetail.metadata?.thumbnail_eyebrow?.trim() ||
              (isSleepChannel
                ? ""
                : (matchedChannel?.config.niche ?? "").replace(/_/g, " ").toUpperCase()));
        setSubtitleBadge(initialBadge);

        const brandColors = matchedChannel?.config.packaging.brand_colors ?? [];
        const initialAccent = (
          savedParams?.accent_color ||
          brandColors[1] ||
          brandColors[0] ||
          "#F59E0B"
        ).toUpperCase();
        setAccentColor(initialAccent);
        setHexInput(initialAccent);

        const initialBg =
          savedParams?.background_path ||
          scenesRes.items[0]?.relative_path ||
          "";
        setBackgroundPath(initialBg);

        const firstPrompt =
          scenesRes.recommended_bg_prompt?.trim() ||
          jobDetail.metadata?.thumbnail_bg_prompt?.trim() ||
          scenesRes.items.find((it) => it.visual_prompt)?.visual_prompt ||
          jobDetail.script?.scenes?.[0]?.visual_prompt ||
          "";
        setGenPrompt(firstPrompt);
      } catch (err) {
        setLoadError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoadingJob(false);
      }
    },
    [channels],
  );

  useEffect(() => {
    if (selectedJobId) {
      void loadJobContext(selectedJobId);
    }
  }, [selectedJobId, loadJobContext]);

  const handleSelectJob = (nextJobId: string) => {
    setSelectedJobId(nextJobId);
    onJobChange?.(nextJobId);
  };

  const wordCount = countWords(hookText);
  // Mismo rango que `resolve_hook_word_limits` en `src/metadata_gen.py`
  const [minHookWords, maxHookWords] =
    channelInfo?.config.channel_mode === "confesiones_venganza" ? [4, 7] : [2, 4];
  const isHookValid = wordCount >= minHookWords && wordCount <= maxHookWords;
  const isHexValid = HEX_COLOR_RE.test(accentColor);
  const canRender =
    Boolean(selectedJobId) &&
    Boolean(templateId) &&
    Boolean(backgroundPath) &&
    isHookValid &&
    isHexValid &&
    !rendering;

  const activeVariant = variants[activeVariantIdx] ?? null;

  const previewUrl = activeVariant
    ? appendCacheBuster(activeVariant.url, cacheTs)
    : officialThumbUrl;

  const realVideoTitle =
    detail?.metadata?.title_options?.[detail.metadata.selected_title_index] ||
    detail?.script?.title ||
    detail?.job.title ||
    "Título del video en YouTube";

  const channelDisplayName =
    channelInfo?.config.name || detail?.job.channel_id || "yt-story-lab";

  const channelInitials = channelDisplayName
    .split(/\s+/)
    .slice(0, 2)
    .map((w) => w[0]?.toUpperCase() ?? "")
    .join("");

  const durationText = formatDurationBadge(detail?.job.duration_sec);

  // Presets dinámicos combinando colores del canal + presets estándar
  const colorPresets = useMemo(() => {
    const seen = new Set<string>();
    const list: Array<{ label: string; color: string; isChannel?: boolean }> = [];
    const brandColors = channelInfo?.config.packaging.brand_colors ?? [];
    brandColors.forEach((col, idx) => {
      const upper = col.toUpperCase();
      if (!seen.has(upper)) {
        seen.add(upper);
        list.push({
          label: `Canal #${idx + 1}`,
          color: upper,
          isChannel: true,
        });
      }
    });
    for (const preset of CHANNEL_COLOR_PRESETS) {
      const upper = preset.color.toUpperCase();
      if (!seen.has(upper)) {
        seen.add(upper);
        list.push({ label: preset.label, color: upper });
      }
    }
    return list;
  }, [channelInfo]);

  const handleHexChange = (val: string) => {
    const formatted = val.startsWith("#") ? val.toUpperCase() : `#${val.toUpperCase()}`;
    setHexInput(formatted);
    if (HEX_COLOR_RE.test(formatted)) {
      setAccentColor(formatted);
    }
  };

  const applyAccentPreset = (color: string) => {
    const upper = color.toUpperCase();
    setAccentColor(upper);
    setHexInput(upper);
  };

  const handleUploadFile = async (file: File | null) => {
    if (!file || !selectedJobId) return;
    setUploadingBg(true);
    setActionError(null);
    setStatusMessage(null);
    try {
      const uploaded = await uploadThumbnailBackground(selectedJobId, file);
      setBackgrounds((prev) => [uploaded, ...prev]);
      setBackgroundPath(uploaded.relative_path);
      setStatusMessage(`Imagen subida: ${uploaded.filename}`);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploadingBg(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  const handleGenerateBg = async () => {
    if (!selectedJobId || !genPrompt.trim()) return;
    setGeneratingBg(true);
    setActionError(null);
    setStatusMessage(null);
    try {
      const generated = await generateThumbnailBackground(selectedJobId, {
        prompt: genPrompt.trim(),
        style: genStyle.trim() || undefined,
      });
      setBackgrounds((prev) => [generated, ...prev]);
      setBackgroundPath(generated.relative_path);
      setShowGenPanel(false);
      setStatusMessage(
        `Fondo generado: ${generated.filename} (costo: $${generated.cost_usd.toFixed(4)})`,
      );
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setGeneratingBg(false);
    }
  };

  const handleRender = async (count: 1 | 3) => {
    if (!canRender) return;
    setRendering(true);
    setActionError(null);
    setStatusMessage(null);
    try {
      const res = await renderThumbnailVariants(selectedJobId, {
        template_id: templateId,
        hook_text: hookText.trim(),
        subtitle_badge: subtitleBadge.trim(),
        accent_color: accentColor,
        background_path: backgroundPath,
        variants: count,
      });
      setVariants(res.variants);
      setActiveVariantIdx(0);
      setCacheTs(Date.now());
      setStatusMessage(
        count === 3
          ? "Se generaron 3 variantes (A / B / C). Hacé clic en cada una para comparar CTR."
          : "Vista previa renderizada en 1280×720.",
      );
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setRendering(false);
    }
  };

  const handleSaveOfficial = async () => {
    if (!selectedJobId || !activeVariant) return;
    setSavingOfficial(true);
    setActionError(null);
    setStatusMessage(null);
    try {
      const res = await selectOfficialThumbnail(selectedJobId, {
        variant_path: activeVariant.path,
        template_id: activeVariant.template_id,
        hook_text: activeVariant.hook_text,
        subtitle_badge: activeVariant.subtitle_badge,
        accent_color: activeVariant.accent_color,
        background_path: activeVariant.background_path,
      });
      const now = Date.now();
      setCacheTs(now);
      setOfficialThumbUrl(appendCacheBuster(res.thumbnail_url, now));
      setStatusMessage(
        "Miniatura oficial guardada en 06_thumbnail.png y sincronizada con 06_metadata.json.",
      );
      onThumbnailSaved?.();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingOfficial(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Encabezado y selector de job */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-lg border border-zinc-800 bg-zinc-900/70 px-4 py-3">
        <div>
          <h2 className="text-base font-semibold text-zinc-100">
            Thumbnail Studio Interactivo
          </h2>
          <p className="text-xs text-zinc-400">
            Editá plantillas HTML/CSS 1280×720 en vivo, compará variantes y validá el CTR en YouTube.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <label
            htmlFor="thumb-studio-job-select"
            className="text-xs font-medium text-zinc-400"
          >
            Job:
          </label>
          <select
            id="thumb-studio-job-select"
            value={selectedJobId}
            onChange={(e) => handleSelectJob(e.target.value)}
            className="min-w-[260px] rounded border border-zinc-700 bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
          >
            {jobs.length === 0 && <option value="">Sin jobs disponibles</option>}
            {jobs.map((job) => (
              <option key={job.job_id} value={job.job_id}>
                {job.job_id} · {job.channel_id}
                {job.title ? ` — ${job.title.slice(0, 32)}` : ""}
              </option>
            ))}
          </select>
        </div>
      </div>

      {loadError && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-xs text-rose-200">
          Error al cargar el job: {loadError}
        </div>
      )}

      {actionError && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-xs text-rose-200">
          {actionError}
        </div>
      )}

      {statusMessage && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200">
          {statusMessage}
        </div>
      )}

      {loadingJob ? (
        <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-10 text-center text-sm text-zinc-400">
          Cargando escenas y metadatos de {selectedJobId}...
        </div>
      ) : !selectedJobId ? (
        <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-10 text-center text-sm text-zinc-400">
          Creá o ejecutá un job primero para editar su miniatura en Thumbnail Studio.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* PANEL IZQUIERDO — CONTROLES EN VIVO */}
          <div className="space-y-4 lg:col-span-5">
            {/* 1. Selector de plantilla */}
            <section className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
                  1. Plantilla HTML/CSS
                </h3>
                <span className="font-mono text-[11px] text-zinc-500">
                  {templates.length} disponibles
                </span>
              </div>

              <div className="grid grid-cols-1 gap-2 sm:grid-cols-3 lg:grid-cols-1 xl:grid-cols-3">
                {templates.map((tpl) => {
                  const isSelected = templateId === tpl.id;
                  const meta = TEMPLATE_VISUAL_STYLES[tpl.id] ?? {
                    accent: "from-indigo-500/25 via-zinc-900 to-zinc-950",
                    badge: "Custom HTML",
                    desc: tpl.filename,
                  };
                  return (
                    <button
                      key={tpl.id}
                      type="button"
                      onClick={() => setTemplateId(tpl.id)}
                      className={`group rounded-md border p-2.5 text-left transition-all ${
                        isSelected
                          ? "border-indigo-500 bg-indigo-500/15 ring-1 ring-indigo-500/50"
                          : "border-zinc-800 bg-zinc-950/70 hover:border-zinc-700"
                      }`}
                    >
                      <div
                        className={`mb-2 flex h-10 items-end rounded bg-gradient-to-br ${meta.accent} p-1.5 border border-white/5`}
                      >
                        <span className="rounded bg-black/60 px-1.5 py-0.5 font-mono text-[9px] text-zinc-200">
                          {meta.badge}
                        </span>
                      </div>
                      <div className="text-xs font-semibold text-zinc-100 leading-tight">
                        {tpl.label}
                      </div>
                      <div className="mt-0.5 line-clamp-2 text-[10px] text-zinc-400">
                        {meta.desc}
                      </div>
                    </button>
                  );
                })}
              </div>
            </section>

            {/* 2. Selector de fondo */}
            <section className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
                  2. Imagen de fondo ({backgrounds.length})
                </h3>
                <div className="flex items-center gap-1.5">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/png,image/jpeg,image/webp"
                    className="hidden"
                    onChange={(e) => void handleUploadFile(e.target.files?.[0] ?? null)}
                  />
                  <button
                    type="button"
                    disabled={uploadingBg}
                    onClick={() => fileInputRef.current?.click()}
                    className="rounded border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:bg-zinc-700 disabled:opacity-50"
                  >
                    {uploadingBg ? "Subiendo..." : "Subir imagen propia"}
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowGenPanel((v) => !v)}
                    className={`rounded border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                      showGenPanel
                        ? "border-indigo-500 bg-indigo-500/20 text-indigo-200"
                        : "border-zinc-700 bg-zinc-800 text-zinc-200 hover:bg-zinc-700"
                    }`}
                  >
                    Generar fondo nuevo con prompt
                  </button>
                </div>
              </div>

              {/* Panel desplegable para generar fondo con IA */}
              {showGenPanel && (
                <div className="rounded-md border border-indigo-500/30 bg-zinc-950/90 p-3 space-y-2.5">
                  <div>
                    <label className="mb-1 block text-[11px] text-zinc-400">
                      Prompt visual (16:9)
                    </label>
                    <textarea
                      rows={3}
                      value={genPrompt}
                      onChange={(e) => setGenPrompt(e.target.value)}
                      placeholder="Ej: Lone astronaut standing before a glowing monolith in deep fog, dramatic chiaroscuro lighting"
                      className="w-full rounded border border-zinc-700 bg-zinc-900 p-2 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                    />
                  </div>
                  <div className="flex items-center gap-2">
                    <input
                      type="text"
                      value={genStyle}
                      onChange={(e) => setGenStyle(e.target.value)}
                      placeholder="Estilo opcional (ej. noir film still)"
                      className="flex-1 rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                    />
                    <button
                      type="button"
                      disabled={generatingBg || !genPrompt.trim()}
                      onClick={() => void handleGenerateBg()}
                      className="inline-flex items-center gap-1.5 rounded bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                    >
                      {generatingBg && (
                        <span className="h-3 w-3 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                      )}
                      {generatingBg ? "Generando..." : "Generar 16:9"}
                    </button>
                  </div>
                </div>
              )}

              {/* Grilla deslizable de fondos */}
              {backgrounds.length === 0 ? (
                <div className="rounded border border-dashed border-zinc-700 bg-zinc-950/60 p-5 text-center text-xs text-zinc-500">
                  Este job no tiene imágenes de escenas aún. Subí una imagen propia o generá un fondo nuevo arriba.
                </div>
              ) : (
                <div className="grid max-h-56 grid-cols-3 gap-2 overflow-y-auto pr-1">
                  {backgrounds.map((bg) => {
                    const isSelected = backgroundPath === bg.relative_path;
                    const badgeLabel =
                      bg.source === "scene" && bg.scene_index !== null
                        ? `Escena #${bg.scene_index}`
                        : bg.source === "uploaded"
                          ? "Subida"
                          : "IA";
                    return (
                      <button
                        key={bg.relative_path}
                        type="button"
                        title={
                          bg.visual_prompt
                            ? `${badgeLabel}: ${bg.visual_prompt}`
                            : bg.filename
                        }
                        onClick={() => setBackgroundPath(bg.relative_path)}
                        className={`group relative overflow-hidden rounded border text-left transition-all ${
                          isSelected
                            ? "border-indigo-400 ring-2 ring-indigo-500/50"
                            : "border-zinc-800 hover:border-zinc-600"
                        }`}
                      >
                        <img
                          src={bg.url}
                          alt={bg.filename}
                          loading="lazy"
                          className="aspect-video w-full object-cover bg-zinc-950"
                        />
                        <span className="absolute left-1 top-1 rounded bg-black/75 px-1.5 py-0.5 font-mono text-[9px] font-medium text-zinc-200">
                          {badgeLabel}
                        </span>
                      </button>
                    );
                  })}
                </div>
              )}

              {backgroundPath && (
                <p className="truncate font-mono text-[10px] text-zinc-500">
                  Fondo activo: {backgroundPath}
                </p>
              )}
            </section>

            {/* 3. Texto y estilo */}
            <section className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4 space-y-3.5">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
                3. Texto gancho y estilo
              </h3>

              {/* Hook text con contador estricto de palabras según el canal */}
              <div className="space-y-1">
                <div className="flex items-center justify-between">
                  <label
                    htmlFor="thumb-hook-input"
                    className="text-xs font-medium text-zinc-300"
                  >
                    Texto gancho (`hook_text`)
                  </label>
                  <span
                    className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                      isHookValid
                        ? "border border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                        : "border border-rose-500/40 bg-rose-500/15 text-rose-300"
                    }`}
                  >
                    {wordCount} / {minHookWords}–{maxHookWords} palabras
                  </span>
                </div>
                <input
                  id="thumb-hook-input"
                  type="text"
                  value={hookText}
                  onChange={(e) => setHookText(e.target.value)}
                  placeholder="Ej: IT NEVER STOPPED"
                  className={`w-full rounded border bg-zinc-950 px-3 py-2 text-sm font-semibold uppercase tracking-wide text-zinc-100 focus:outline-none ${
                    isHookValid
                      ? "border-zinc-700 focus:border-emerald-500"
                      : "border-rose-500/70 focus:border-rose-400"
                  }`}
                />
                {!isHookValid && (
                  <p className="text-[11px] text-rose-300">
                    El contrato exige estrictamente entre {minHookWords} y {maxHookWords} palabras (tenés {wordCount}).
                  </p>
                )}
              </div>

              {/* Subtitle badge */}
              <div className="space-y-1">
                <label
                  htmlFor="thumb-badge-input"
                  className="block text-xs font-medium text-zinc-300"
                >
                  Badge secundario (`subtitle_badge`)
                </label>
                <input
                  id="thumb-badge-input"
                  type="text"
                  value={subtitleBadge}
                  onChange={(e) => setSubtitleBadge(e.target.value)}
                  placeholder="Ej: TRUE HORROR · CASE #04 (opcional)"
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                />
              </div>

              {/* Accent color + presets */}
              <div className="space-y-2">
                <label className="block text-xs font-medium text-zinc-300">
                  Color de acento (`accent_color`)
                </label>
                <div className="flex items-center gap-2">
                  <input
                    type="color"
                    value={isHexValid ? accentColor : "#F59E0B"}
                    onChange={(e) => applyAccentPreset(e.target.value)}
                    className="h-9 w-12 cursor-pointer rounded border border-zinc-700 bg-zinc-950 p-0.5"
                  />
                  <input
                    type="text"
                    value={hexInput}
                    onChange={(e) => handleHexChange(e.target.value)}
                    maxLength={7}
                    className={`w-28 rounded border bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100 focus:outline-none ${
                      isHexValid
                        ? "border-zinc-700 focus:border-indigo-500"
                        : "border-rose-500"
                    }`}
                  />
                  <div className="flex flex-wrap gap-1">
                    {colorPresets.map((preset) => (
                      <button
                        key={`${preset.label}-${preset.color}`}
                        type="button"
                        title={`${preset.label} (${preset.color})`}
                        onClick={() => applyAccentPreset(preset.color)}
                        className={`flex items-center gap-1 rounded border px-1.5 py-1 text-[10px] transition-colors ${
                          accentColor.toUpperCase() === preset.color.toUpperCase()
                            ? "border-white/70 bg-zinc-800 text-zinc-100"
                            : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-600"
                        }`}
                      >
                        <span
                          className="h-2.5 w-2.5 rounded-full border border-white/20"
                          style={{ backgroundColor: preset.color }}
                        />
                        <span className="hidden sm:inline">{preset.label}</span>
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {/* Botones de render */}
              <div className="flex flex-wrap gap-2 pt-1">
                <button
                  type="button"
                  disabled={!canRender}
                  onClick={() => void handleRender(1)}
                  className="flex-1 rounded bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-45"
                >
                  {rendering ? "Renderizando..." : "Renderizar vista previa"}
                </button>
                <button
                  type="button"
                  disabled={!canRender}
                  onClick={() => void handleRender(3)}
                  className="flex-1 rounded border border-indigo-500/50 bg-indigo-500/15 px-3 py-2 text-xs font-semibold text-indigo-200 hover:bg-indigo-500/25 disabled:cursor-not-allowed disabled:opacity-45"
                >
                  {rendering ? "Generando..." : "Generar 3 variantes"}
                </button>
              </div>
            </section>
          </div>

          {/* PANEL DERECHO — SIMULADOR DE CTR */}
          <div className="space-y-4 lg:col-span-7">
            {/* Vista completa 1280x720 */}
            <section className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
                    Vista completa (1280×720)
                  </h3>
                  <p className="text-[11px] text-zinc-500">
                    {activeVariant
                      ? `${activeVariant.label ?? "Variante"} · ${activeVariant.template_id} · ${activeVariant.accent_color}`
                      : "Miniatura oficial actual (`06_thumbnail.png`)"}
                  </p>
                </div>

                <button
                  type="button"
                  disabled={!activeVariant || savingOfficial}
                  onClick={() => void handleSaveOfficial()}
                  className="rounded bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-45"
                >
                  {savingOfficial
                    ? "Guardando..."
                    : "Guardar como miniatura oficial (06_thumbnail.png)"}
                </button>
              </div>

              <div className="overflow-hidden rounded-md border border-zinc-800 bg-black">
                {previewUrl ? (
                  <img
                    key={previewUrl}
                    src={previewUrl}
                    alt="Vista previa 1280x720"
                    className="aspect-video w-full object-cover"
                  />
                ) : (
                  <div className="flex aspect-video w-full items-center justify-center bg-zinc-950 text-xs text-zinc-500">
                    Elegí un fondo y hacé clic en “Renderizar vista previa”.
                  </div>
                )}
              </div>

              {/* Comparador A / B / C */}
              {variants.length > 1 && (
                <div className="space-y-2 pt-1">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                      Comparador de variantes ({variants.length})
                    </span>
                    <span className="text-[10px] text-zinc-500">
                      Hacé clic para alternar vista grande y simuladores CTR
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-2.5">
                    {variants.map((variant, idx) => {
                      const isSelected = idx === activeVariantIdx;
                      const letter = String.fromCharCode(65 + idx);
                      return (
                        <button
                          key={variant.id}
                          type="button"
                          onClick={() => setActiveVariantIdx(idx)}
                          className={`overflow-hidden rounded-md border p-1.5 text-left transition-all ${
                            isSelected
                              ? "border-emerald-400 bg-emerald-500/10 ring-1 ring-emerald-500/40"
                              : "border-zinc-800 bg-zinc-950/70 hover:border-zinc-600"
                          }`}
                        >
                          <img
                            src={appendCacheBuster(variant.url, cacheTs)}
                            alt={variant.label ?? `Variante ${letter}`}
                            className="aspect-video w-full rounded object-cover"
                          />
                          <div className="mt-1.5 flex items-center justify-between gap-1">
                            <span className="truncate text-[11px] font-semibold text-zinc-200">
                              {variant.label ?? `Variante ${letter}`}
                            </span>
                            <span
                              className="h-2.5 w-2.5 shrink-0 rounded-full border border-white/20"
                              style={{ backgroundColor: variant.accent_color }}
                            />
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </section>

            {/* Simulador de CTR en YouTube */}
            <section className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-4 space-y-4">
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
                  Simulador de CTR en YouTube
                </h3>
                <p className="text-[11px] text-zinc-500">
                  Verificá si el texto gancho se lee en medio segundo en mobile y barra lateral.
                </p>
              </div>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
                {/* Feed Mobile (tarjeta oscura de YouTube) */}
                <div className="md:col-span-6 space-y-1.5">
                  <span className="block font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                    Feed Mobile (Dark Mode)
                  </span>
                  <div className="mx-auto max-w-[300px] overflow-hidden rounded-xl border border-zinc-800 bg-[#0f0f0f] shadow-lg">
                    <div className="relative aspect-video w-full bg-zinc-950">
                      {previewUrl ? (
                        <img
                          src={previewUrl}
                          alt="YouTube Mobile preview"
                          className="h-full w-full object-cover"
                        />
                      ) : (
                        <div className="flex h-full w-full items-center justify-center text-[10px] text-zinc-600">
                          Sin vista previa
                        </div>
                      )}
                      <span className="absolute bottom-1.5 right-1.5 rounded bg-black/85 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white">
                        {durationText}
                      </span>
                    </div>
                    <div className="flex gap-2.5 p-2.5">
                      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-indigo-600 text-[11px] font-bold text-white">
                        {channelInitials || "YT"}
                      </div>
                      <div className="min-w-0 flex-1">
                        <p className="line-clamp-2 text-xs font-medium leading-snug text-[#f1f1f1]">
                          {realVideoTitle}
                        </p>
                        <p className="mt-1 truncate text-[10px] text-[#aaaaaa]">
                          {channelDisplayName} · 12 K vistas · hace 2 horas
                        </p>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Desktop Sidebar (~168px de ancho) */}
                <div className="md:col-span-6 space-y-1.5">
                  <span className="block font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                    Desktop Sidebar (168 px)
                  </span>
                  <div className="rounded-xl border border-zinc-800 bg-[#0f0f0f] p-3">
                    <div className="flex items-start gap-2.5">
                      <div className="relative w-[168px] shrink-0 overflow-hidden rounded-lg bg-zinc-950 aspect-video">
                        {previewUrl ? (
                          <img
                            src={previewUrl}
                            alt="YouTube Sidebar preview"
                            className="h-full w-full object-cover"
                          />
                        ) : (
                          <div className="flex h-full w-full items-center justify-center text-[9px] text-zinc-600">
                            Sin vista previa
                          </div>
                        )}
                        <span className="absolute bottom-1 right-1 rounded bg-black/85 px-1 py-0.5 font-mono text-[9px] font-semibold text-white">
                          {durationText}
                        </span>
                      </div>
                      <div className="min-w-0 flex-1">
                        <p className="line-clamp-2 text-xs font-semibold leading-snug text-[#f1f1f1]">
                          {realVideoTitle}
                        </p>
                        <p className="mt-1 truncate text-[10px] text-[#aaaaaa]">
                          {channelDisplayName}
                        </p>
                        <p className="truncate text-[10px] text-[#aaaaaa]">
                          12 K vistas · hace 2 horas
                        </p>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </section>
          </div>
        </div>
      )}
    </div>
  );
}
