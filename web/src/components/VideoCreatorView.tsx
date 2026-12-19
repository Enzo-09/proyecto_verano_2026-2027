import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiRequestError,
  createJob,
  fetchCatalog,
  requestTtsPreview,
  searchRedditPostsApi,
} from "../api";
import type {
  CatalogChannelItem,
  CatalogTTSVoice,
  RedditPostItem,
  StudioCatalogResponse,
  ValidationIssue,
} from "../types";

interface VideoCreatorViewProps {
  onJobCreated: (jobId: string) => void;
}

interface FormState {
  sourceMode: "original" | "reddit";
  customTopic: string;
  customTone: string;
  targetDurationMinutes: number;
  subreddit: string;
  language: string;
  ttsProvider: string;
  ttsVoice: string;
  visualMode: "scenes" | "atmosphere";
  imageProvider: string;
  enableSubtitles: boolean;
  subtitleStyle: string;
  ambientTrack: string;
  ambientDb: number;
  visualLoop: string;
  thumbnailTemplate: string;
  testMode: boolean;
  pauseAfterScript: boolean;
}

const WORDS_PER_MINUTE = 150;

function normalizeMusicOption(trackPath: string | null): string {
  if (!trackPath) return "";
  const parts = trackPath.split("/");
  return parts[parts.length - 1] ?? "";
}

function normalizeTemplateOption(templatePath: string | null): string {
  if (!templatePath) return "";
  const parts = templatePath.split("/");
  return parts[parts.length - 1] ?? "";
}

function buildFormFromChannel(
  channel: CatalogChannelItem,
  catalog: StudioCatalogResponse,
): FormState {
  const cfg = channel.config;
  const defaultDurationMin = cfg.script?.target_duration_sec
    ? Math.max(1, Math.round(cfg.script.target_duration_sec / 60))
    : 12;
  const firstLoop = catalog.loops[0]?.filename ?? "";
  const musicName = normalizeMusicOption(cfg.audio.ambient_track);
  const templateName = normalizeTemplateOption(cfg.packaging.thumbnail_template);
  const matchedTemplate = catalog.thumbnail_templates.find(
    (t) => t.filename === templateName || t.id === templateName,
  );

  return {
    sourceMode: cfg.source.type === "reddit" ? "reddit" : "original",
    customTopic: "",
    customTone: "",
    targetDurationMinutes: defaultDurationMin,
    subreddit: cfg.source.subreddits[0] ?? "",
    language: cfg.language,
    ttsProvider: cfg.tts.provider,
    ttsVoice: cfg.tts.voice,
    visualMode: cfg.visual.mode,
    imageProvider: cfg.visual.image_provider ?? "",
    enableSubtitles: cfg.visual.enable_subtitles,
    subtitleStyle: cfg.visual.subtitle_style ?? "",
    ambientTrack: musicName,
    ambientDb: Math.min(-16, Math.max(-30, cfg.audio.ambient_db)),
    visualLoop: firstLoop,
    thumbnailTemplate: matchedTemplate
      ? `templates/thumbnails/${matchedTemplate.filename}`
      : cfg.packaging.thumbnail_template,
    testMode: false,
    pauseAfterScript: false,
  };
}

function OverrideBadge() {
  return (
    <span className="ml-2 inline-flex items-center rounded border border-indigo-500/40 bg-indigo-500/15 px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wider text-indigo-300">
      Override
    </span>
  );
}

function FieldError({ message }: { message?: string }) {
  if (!message) return null;
  return <p className="mt-1 text-xs text-rose-400">{message}</p>;
}

export function VideoCreatorView({ onJobCreated }: VideoCreatorViewProps) {
  const [catalog, setCatalog] = useState<StudioCatalogResponse | null>(null);
  const [catalogLoading, setCatalogLoading] = useState<boolean>(true);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  const [selectedChannelSlug, setSelectedChannelSlug] = useState<string>("");
  const [baseline, setBaseline] = useState<FormState | null>(null);
  const [form, setForm] = useState<FormState | null>(null);

  // Reddit explorer state
  const [redditSort, setRedditSort] = useState<"top" | "hot" | "new">("top");
  const [redditTimeFilter, setRedditTimeFilter] = useState<
    "day" | "week" | "month" | "year" | "all"
  >("week");
  const [hideUsedReddit, setHideUsedReddit] = useState<boolean>(false);
  const [redditLoading, setRedditLoading] = useState<boolean>(false);
  const [redditError, setRedditError] = useState<string | null>(null);
  const [redditPosts, setRedditPosts] = useState<RedditPostItem[]>([]);
  const [pinnedPost, setPinnedPost] = useState<RedditPostItem | null>(null);
  const [expandedPostId, setExpandedPostId] = useState<string | null>(null);

  // Voice preview state
  const [previewLoading, setPreviewLoading] = useState<boolean>(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewAudioUrl, setPreviewAudioUrl] = useState<string | null>(null);
  const [previewCached, setPreviewCached] = useState<boolean | null>(null);
  const audioPreviewRef = useRef<HTMLAudioElement | null>(null);

  // Submit state
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});

  const loadCatalog = useCallback(async () => {
    setCatalogLoading(true);
    try {
      const data = await fetchCatalog();
      setCatalog(data);
      setCatalogError(null);
      if (data.channels.length > 0) {
        const defaultCh =
          data.channels.find((c) => c.slug === "demo_en") ?? data.channels[0];
        setSelectedChannelSlug(defaultCh.slug);
        const initial = buildFormFromChannel(defaultCh, data);
        setBaseline(initial);
        setForm(initial);
      }
    } catch (err) {
      setCatalogError(err instanceof Error ? err.message : String(err));
    } finally {
      setCatalogLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadCatalog();
  }, [loadCatalog]);

  const selectedChannel = useMemo(() => {
    if (!catalog) return null;
    return catalog.channels.find((c) => c.slug === selectedChannelSlug) ?? null;
  }, [catalog, selectedChannelSlug]);

  const handleChannelChange = (slug: string) => {
    if (!catalog) return;
    const ch = catalog.channels.find((c) => c.slug === slug);
    if (!ch) return;
    setSelectedChannelSlug(slug);
    const nextState = buildFormFromChannel(ch, catalog);
    setBaseline(nextState);
    setForm(nextState);
    setRedditPosts([]);
    setPinnedPost(null);
    setExpandedPostId(null);
    setRedditError(null);
    setPreviewAudioUrl(null);
    setPreviewError(null);
    setFieldErrors({});
    setSubmitError(null);
  };

  const handleRestoreDefaults = () => {
    if (!baseline) return;
    setForm({ ...baseline });
    setPinnedPost(null);
    setFieldErrors({});
    setSubmitError(null);
  };

  const availableLanguages = useMemo(() => {
    const langs = new Set<string>(["es", "en"]);
    if (catalog) {
      for (const ch of catalog.channels) {
        langs.add(ch.config.language.split("-")[0].toLowerCase());
      }
      for (const prov of Object.values(catalog.tts_providers)) {
        for (const langKey of Object.keys(prov.voices)) {
          langs.add(langKey);
        }
      }
    }
    return Array.from(langs).sort();
  }, [catalog]);

  const compatibleVoices: CatalogTTSVoice[] = useMemo(() => {
    if (!catalog || !form) return [];
    const providerInfo = catalog.tts_providers[form.ttsProvider];
    if (!providerInfo) return [];
    const langBase = form.language.split("-")[0].toLowerCase();
    return providerInfo.voices[langBase] ?? providerInfo.voices[form.language] ?? [];
  }, [catalog, form]);

  const handleLanguageChange = (newLang: string) => {
    if (!form || !catalog) return;
    const providerInfo = catalog.tts_providers[form.ttsProvider];
    const langBase = newLang.split("-")[0].toLowerCase();
    const voices = providerInfo?.voices[langBase] ?? [];
    const voiceStillValid = voices.some((v) => v.id === form.ttsVoice);
    const nextVoice = voiceStillValid ? form.ttsVoice : (voices[0]?.id ?? form.ttsVoice);
    setForm({ ...form, language: newLang, ttsVoice: nextVoice });
    setPreviewAudioUrl(null);
  };

  const handleProviderChange = (newProvider: string) => {
    if (!form || !catalog) return;
    const providerInfo = catalog.tts_providers[newProvider];
    const langBase = form.language.split("-")[0].toLowerCase();
    const voices = providerInfo?.voices[langBase] ?? [];
    const voiceStillValid = voices.some((v) => v.id === form.ttsVoice);
    const nextVoice = voiceStillValid ? form.ttsVoice : (voices[0]?.id ?? "");
    setForm({ ...form, ttsProvider: newProvider, ttsVoice: nextVoice });
    setPreviewAudioUrl(null);
  };

  const handlePlayVoicePreview = async () => {
    if (!form || !form.ttsVoice.trim()) return;
    setPreviewLoading(true);
    setPreviewError(null);
    try {
      const res = await requestTtsPreview({
        provider: form.ttsProvider,
        voice: form.ttsVoice,
        language: form.language,
      });
      setPreviewAudioUrl(`${res.url}?t=${Date.now()}`);
      setPreviewCached(res.cached);
      setTimeout(() => {
        if (audioPreviewRef.current) {
          audioPreviewRef.current.currentTime = 0;
          void audioPreviewRef.current.play().catch(() => {});
        }
      }, 60);
    } catch (err) {
      setPreviewError(err instanceof Error ? err.message : String(err));
    } finally {
      setPreviewLoading(false);
    }
  };

  const handleSearchReddit = async () => {
    if (!form || !form.subreddit.trim()) {
      setRedditError("Ingresá un subreddit antes de buscar.");
      return;
    }
    setRedditLoading(true);
    setRedditError(null);
    try {
      const res = await searchRedditPostsApi({
        subreddit: form.subreddit.trim(),
        sort: redditSort,
        time_filter: redditTimeFilter,
        limit: 15,
      });
      setRedditPosts(res.posts);
      if (res.posts.length === 0) {
        setRedditError("No se encontraron posts de texto con esos filtros.");
      }
    } catch (err) {
      setRedditError(err instanceof Error ? err.message : String(err));
      setRedditPosts([]);
    } finally {
      setRedditLoading(false);
    }
  };

  const visibleRedditPosts = useMemo(() => {
    return hideUsedReddit ? redditPosts.filter((p) => !p.already_used) : redditPosts;
  }, [redditPosts, hideUsedReddit]);

  const overrideFlags = useMemo(() => {
    if (!form || !baseline) {
      return {
        sourceMode: false,
        targetDurationMinutes: false,
        language: false,
        ttsProvider: false,
        ttsVoice: false,
        visualMode: false,
        imageProvider: false,
        enableSubtitles: false,
        subtitleStyle: false,
        ambientTrack: false,
        ambientDb: false,
        visualLoop: false,
        thumbnailTemplate: false,
        subreddit: false,
        any: false,
      };
    }
    const flags = {
      sourceMode: form.sourceMode !== baseline.sourceMode,
      targetDurationMinutes: form.targetDurationMinutes !== baseline.targetDurationMinutes,
      language: form.language !== baseline.language,
      ttsProvider: form.ttsProvider !== baseline.ttsProvider,
      ttsVoice: form.ttsVoice !== baseline.ttsVoice,
      visualMode: form.visualMode !== baseline.visualMode,
      imageProvider: form.imageProvider !== baseline.imageProvider,
      enableSubtitles: form.enableSubtitles !== baseline.enableSubtitles,
      subtitleStyle: form.subtitleStyle !== baseline.subtitleStyle,
      ambientTrack: form.ambientTrack !== baseline.ambientTrack,
      ambientDb: form.ambientDb !== baseline.ambientDb,
      visualLoop: form.visualLoop !== baseline.visualLoop,
      thumbnailTemplate: form.thumbnailTemplate !== baseline.thumbnailTemplate,
      subreddit: form.subreddit !== baseline.subreddit,
    };
    const any = Object.values(flags).some(Boolean);
    return { ...flags, any };
  }, [form, baseline]);

  const mapValidationIssues = (issues: ValidationIssue[]): Record<string, string> => {
    const mapped: Record<string, string> = {};
    for (const issue of issues) {
      const loc = issue.loc.map(String);
      const joined = loc.join(".");
      if (joined.includes("tts") && joined.includes("voice")) mapped.ttsVoice = issue.msg;
      else if (joined.includes("tts") && joined.includes("provider")) mapped.ttsProvider = issue.msg;
      else if (joined.includes("language")) mapped.language = issue.msg;
      else if (joined.includes("ambient_db")) mapped.ambientDb = issue.msg;
      else if (joined.includes("ambient_track")) mapped.ambientTrack = issue.msg;
      else if (joined.includes("image_provider") || joined === "visual") mapped.visualMode = issue.msg;
      else if (joined.includes("subreddits") || joined === "source") mapped.subreddit = issue.msg;
      else if (joined.includes("thumbnail_template")) mapped.thumbnailTemplate = issue.msg;
      else if (joined.includes("target_duration")) mapped.targetDurationMinutes = issue.msg;
      else if (joined.includes("custom_topic")) mapped.customTopic = issue.msg;
      else mapped._general = mapped._general ? `${mapped._general} | ${issue.msg}` : issue.msg;
    }
    return mapped;
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!form || !selectedChannel || !baseline) return;

    setSubmitting(true);
    setSubmitError(null);
    setFieldErrors({});

    const overrides: Record<string, unknown> = {};
    if (overrideFlags.language) overrides.language = form.language;
    if (overrideFlags.ttsProvider) overrides.tts_provider = form.ttsProvider;
    if (overrideFlags.ttsVoice || overrideFlags.ttsProvider || overrideFlags.language) {
      overrides.tts_voice = form.ttsVoice;
    }
    if (overrideFlags.visualMode) overrides.visual_mode = form.visualMode;
    if (form.visualMode === "scenes" && form.imageProvider.trim()) {
      overrides.image_provider = form.imageProvider.trim();
    } else if (overrideFlags.imageProvider) {
      overrides.image_provider = form.imageProvider.trim() || null;
    }
    if (overrideFlags.enableSubtitles) overrides.enable_subtitles = form.enableSubtitles;
    if (overrideFlags.subtitleStyle) {
      overrides.subtitle_style = form.subtitleStyle.trim() || null;
    }
    if (overrideFlags.ambientTrack) {
      overrides.ambient_track = form.ambientTrack ? `assets/music/${form.ambientTrack}` : null;
    }
    if (overrideFlags.ambientDb) overrides.ambient_db = form.ambientDb;
    if (form.visualMode === "atmosphere" && form.visualLoop) {
      overrides.visual_loop = form.visualLoop;
    }
    if (overrideFlags.thumbnailTemplate && form.thumbnailTemplate) {
      overrides.thumbnail_template = form.thumbnailTemplate;
    }
    if (form.sourceMode === "reddit" && form.subreddit.trim()) {
      overrides.subreddit = form.subreddit.trim();
    }

    try {
      const result = await createJob({
        base_channel: selectedChannel.slug,
        source_mode: form.sourceMode,
        custom_topic: form.sourceMode === "original" ? form.customTopic.trim() || null : null,
        custom_tone: form.sourceMode === "original" ? form.customTone.trim() || null : null,
        target_duration_minutes: form.targetDurationMinutes,
        pinned_reddit_post_id:
          form.sourceMode === "reddit" && pinnedPost ? pinnedPost.id : null,
        pinned_reddit_post:
          form.sourceMode === "reddit" && pinnedPost
            ? {
                id: pinnedPost.id,
                subreddit: pinnedPost.subreddit,
                title: pinnedPost.title,
                selftext: pinnedPost.selftext,
                score: pinnedPost.score,
                url: pinnedPost.url,
                word_count: pinnedPost.word_count,
              }
            : null,
        overrides,
        test_mode: form.testMode,
        pause_after_script: form.pauseAfterScript,
      });

      onJobCreated(result.job_id);
    } catch (err) {
      if (err instanceof ApiRequestError && err.validationIssues.length > 0) {
        const mapped = mapValidationIssues(err.validationIssues);
        setFieldErrors(mapped);
        setSubmitError(
          mapped._general ?? "Revisá los campos marcados: la configuración no pasó validación.",
        );
      } else {
        setSubmitError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setSubmitting(false);
    }
  };

  if (catalogLoading) {
    return (
      <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-10 text-center text-sm text-zinc-400">
        Cargando catálogo del Studio...
      </div>
    );
  }

  if (catalogError || !catalog || !form || !selectedChannel) {
    return (
      <div className="space-y-3 rounded-lg border border-rose-500/40 bg-rose-950/30 p-6 text-sm text-rose-200">
        <p>Error cargando catálogo: {catalogError ?? "No se encontraron canales en `channels/`."}</p>
        <button
          type="button"
          onClick={() => void loadCatalog()}
          className="rounded border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-100 hover:bg-zinc-700"
        >
          Reintentar
        </button>
      </div>
    );
  }

  const selectedMusicItem = catalog.music.find((m) => m.filename === form.ambientTrack);
  const selectedLoopItem = catalog.loops.find((l) => l.filename === form.visualLoop);
  const estimatedWords = Math.round(form.targetDurationMinutes * WORDS_PER_MINUTE);
  const subtitleStyles = catalog.subtitle_styles ?? ["clean_bottom", "subtle_bottom"];

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-zinc-100">
            Nuevo Video
          </h2>
          <p className="text-xs text-zinc-400">
            Partí de un canal base y personalizá temática, voz, música o modo visual para esta corrida.
          </p>
        </div>
        {overrideFlags.any && (
          <button
            type="button"
            onClick={handleRestoreDefaults}
            className="rounded border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-800"
          >
            Restaurar valores del canal
          </button>
        )}
      </div>

      {submitError && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          {submitError}
        </div>
      )}

      {/* 1. Canal base */}
      <section className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-5 space-y-4">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            1. Canal base
          </h3>
          <span className="font-mono text-[11px] text-zinc-500">
            channels/{selectedChannel.filename}
          </span>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          <div>
            <label className="block text-xs font-medium text-zinc-300 mb-1.5">
              Perfil de canal
            </label>
            <select
              value={selectedChannelSlug}
              onChange={(e) => handleChannelChange(e.target.value)}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
            >
              {catalog.channels.map((ch) => (
                <option key={ch.slug} value={ch.slug}>
                  {ch.slug} — {ch.config.name} ({ch.config.language.toUpperCase()})
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col justify-center rounded border border-zinc-800/80 bg-zinc-950/60 px-3.5 py-2.5 text-xs text-zinc-400">
            <div className="flex flex-wrap gap-x-4 gap-y-1">
              <span>
                Nicho: <strong className="text-zinc-200">{selectedChannel.config.niche}</strong>
              </span>
              <span>
                Fuente:{" "}
                <strong className="text-zinc-200">{selectedChannel.config.source.type}</strong>
              </span>
              <span>
                TTS:{" "}
                <strong className="text-zinc-200">
                  {selectedChannel.config.tts.provider} / {selectedChannel.config.tts.voice}
                </strong>
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* 2. Fuente y Temática */}
      <section className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            2. Fuente y Temática
            {overrideFlags.sourceMode && <OverrideBadge />}
          </h3>

          <div className="inline-flex rounded-md border border-zinc-800 bg-zinc-950 p-1">
            <button
              type="button"
              onClick={() => setForm({ ...form, sourceMode: "original" })}
              className={`rounded px-3 py-1 text-xs font-medium transition-colors ${
                form.sourceMode === "original"
                  ? "bg-indigo-600 text-white"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              Historia original
            </button>
            <button
              type="button"
              onClick={() => setForm({ ...form, sourceMode: "reddit" })}
              className={`rounded px-3 py-1 text-xs font-medium transition-colors ${
                form.sourceMode === "reddit"
                  ? "bg-indigo-600 text-white"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              Reddit
            </button>
          </div>
        </div>

        {form.sourceMode === "original" ? (
          <div className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-zinc-300 mb-1.5">
                Premisa / temática exacta
              </label>
              <textarea
                rows={3}
                value={form.customTopic}
                onChange={(e) => setForm({ ...form, customTopic: e.target.value })}
                placeholder="Ej: Un tren subterráneo que se detiene cada medianoche en una estación clausurada en 1924..."
                className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 placeholder-zinc-600 focus:border-indigo-500 focus:outline-none"
              />
              <FieldError message={fieldErrors.customTopic} />
            </div>

            <div className="grid gap-4 md:grid-cols-2">
              <div>
                <label className="block text-xs font-medium text-zinc-300 mb-1.5">
                  Tono / estilo narrativo (opcional)
                </label>
                <input
                  type="text"
                  value={form.customTone}
                  onChange={(e) => setForm({ ...form, customTone: e.target.value })}
                  placeholder="Ej: suspenso documental pausado, noir melancólico"
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 placeholder-zinc-600 focus:border-indigo-500 focus:outline-none"
                />
              </div>

              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label className="text-xs font-medium text-zinc-300">
                    Duración objetivo: <strong className="font-mono text-zinc-100">{form.targetDurationMinutes} min</strong>
                    {overrideFlags.targetDurationMinutes && <OverrideBadge />}
                  </label>
                  <span className="font-mono text-[11px] text-indigo-300">
                    ~{estimatedWords.toLocaleString()} palabras
                  </span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={45}
                  step={1}
                  value={form.targetDurationMinutes}
                  onChange={(e) =>
                    setForm({ ...form, targetDurationMinutes: Number(e.target.value) })
                  }
                  className="w-full accent-indigo-500"
                />
                <div className="flex justify-between font-mono text-[10px] text-zinc-500">
                  <span>1 min</span>
                  <span>15 min</span>
                  <span>30 min</span>
                  <span>45 min</span>
                </div>
                <FieldError message={fieldErrors.targetDurationMinutes} />
              </div>
            </div>
          </div>
        ) : (
          <div className="space-y-4">
            <div className="grid gap-3 md:grid-cols-12 items-end">
              <div className="md:col-span-4">
                <label className="block text-xs font-medium text-zinc-300 mb-1.5">
                  Subreddit
                  {overrideFlags.subreddit && <OverrideBadge />}
                </label>
                <div className="flex items-center rounded border border-zinc-700 bg-zinc-950 focus-within:border-indigo-500">
                  <span className="pl-3 font-mono text-xs text-zinc-500">r/</span>
                  <input
                    type="text"
                    value={form.subreddit}
                    onChange={(e) => setForm({ ...form, subreddit: e.target.value })}
                    placeholder="nosleep"
                    className="w-full bg-transparent px-2 py-2 text-sm text-zinc-100 focus:outline-none"
                  />
                </div>
                <FieldError message={fieldErrors.subreddit} />
              </div>

              <div className="md:col-span-2">
                <label className="block text-xs font-medium text-zinc-300 mb-1.5">
                  Orden
                </label>
                <select
                  value={redditSort}
                  onChange={(e) => setRedditSort(e.target.value as "top" | "hot" | "new")}
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                >
                  <option value="top">Top</option>
                  <option value="hot">Hot</option>
                  <option value="new">New</option>
                </select>
              </div>

              <div className="md:col-span-3">
                <label className="block text-xs font-medium text-zinc-300 mb-1.5">
                  Período
                </label>
                <select
                  value={redditTimeFilter}
                  disabled={redditSort !== "top"}
                  onChange={(e) =>
                    setRedditTimeFilter(
                      e.target.value as "day" | "week" | "month" | "year" | "all",
                    )
                  }
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none disabled:opacity-50"
                >
                  <option value="day">Hoy (day)</option>
                  <option value="week">Semana (week)</option>
                  <option value="month">Mes (month)</option>
                  <option value="year">Año (year)</option>
                  <option value="all">Todos (all)</option>
                </select>
              </div>

              <div className="md:col-span-3">
                <button
                  type="button"
                  onClick={() => void handleSearchReddit()}
                  disabled={redditLoading}
                  className="w-full rounded bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                >
                  {redditLoading ? "Buscando..." : "Buscar posts"}
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <label className="inline-flex items-center gap-2 text-zinc-400 cursor-pointer">
                <input
                  type="checkbox"
                  checked={hideUsedReddit}
                  onChange={(e) => setHideUsedReddit(e.target.checked)}
                  className="rounded border-zinc-700 bg-zinc-950 accent-indigo-500"
                />
                Ocultar ya usados
              </label>

              {pinnedPost && (
                <div className="flex items-center gap-2 rounded border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-1 text-emerald-300">
                  <span>
                    Historia fijada: <strong>{pinnedPost.title.slice(0, 55)}</strong>
                    {pinnedPost.title.length > 55 ? "…" : ""}
                  </span>
                  <button
                    type="button"
                    onClick={() => setPinnedPost(null)}
                    className="text-emerald-200 underline hover:text-white"
                  >
                    Quitar
                  </button>
                </div>
              )}
            </div>

            {redditError && (
              <div className="rounded border border-rose-500/40 bg-rose-950/30 px-3 py-2 text-xs text-rose-200">
                {redditError}
              </div>
            )}

            {visibleRedditPosts.length > 0 && (
              <div className="grid max-h-[420px] gap-2.5 overflow-y-auto pr-1 md:grid-cols-2">
                {visibleRedditPosts.map((post) => {
                  const isSelected = pinnedPost?.id === post.id;
                  const isExpanded = expandedPostId === post.id;
                  return (
                    <div
                      key={post.id}
                      onClick={() => setPinnedPost(post)}
                      className={`cursor-pointer rounded-lg border p-3 transition-colors ${
                        isSelected
                          ? "border-indigo-500 bg-indigo-950/30"
                          : "border-zinc-800 bg-zinc-950/70 hover:border-zinc-700"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <h4 className="text-xs font-semibold text-zinc-100 line-clamp-2">
                          {post.title}
                        </h4>
                        {post.already_used && (
                          <span className="shrink-0 rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-300">
                            Ya usado
                          </span>
                        )}
                      </div>

                      <div className="mt-1.5 flex flex-wrap items-center gap-3 font-mono text-[11px] text-zinc-400">
                        <span>▲ {post.score.toLocaleString()}</span>
                        <span>{post.word_count.toLocaleString()} palabras</span>
                        <span>u/{post.author}</span>
                      </div>

                      <p className="mt-2 text-xs text-zinc-400 leading-relaxed whitespace-pre-line">
                        {isExpanded
                          ? post.selftext
                          : `${post.preview_text}${post.selftext.length > 300 ? "…" : ""}`}
                      </p>

                      <div className="mt-2 flex items-center justify-between text-[11px]">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            setExpandedPostId(isExpanded ? null : post.id);
                          }}
                          className="text-indigo-400 hover:text-indigo-300"
                        >
                          {isExpanded ? "Ocultar texto completo" : "Ver texto completo"}
                        </button>
                        {isSelected && (
                          <span className="font-medium text-indigo-300">✓ Seleccionada</span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </section>

      {/* 3. Idioma, Voz y Ambiente dinámicos */}
      <section className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-5 space-y-5">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
          3. Idioma, Voz y Ambiente
        </h3>

        {/* Idioma + Proveedor TTS + Voz + Play */}
        <div className="grid gap-4 md:grid-cols-12">
          <div className="md:col-span-2">
            <label className="block text-xs font-medium text-zinc-300 mb-1.5">
              Idioma
              {overrideFlags.language && <OverrideBadge />}
            </label>
            <select
              value={form.language}
              onChange={(e) => handleLanguageChange(e.target.value)}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
            >
              {availableLanguages.map((lang) => (
                <option key={lang} value={lang}>
                  {lang.toUpperCase()}
                </option>
              ))}
            </select>
            <FieldError message={fieldErrors.language} />
          </div>

          <div className="md:col-span-4">
            <label className="block text-xs font-medium text-zinc-300 mb-1.5">
              Proveedor TTS
              {overrideFlags.ttsProvider && <OverrideBadge />}
            </label>
            <select
              value={form.ttsProvider}
              onChange={(e) => handleProviderChange(e.target.value)}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
            >
              {Object.entries(catalog.tts_providers).map(([key, info]) => (
                <option key={key} value={key}>
                  {info.label} {info.available ? "" : "(no disponible)"}
                </option>
              ))}
            </select>
            <FieldError message={fieldErrors.ttsProvider} />
          </div>

          <div className="md:col-span-6">
            <label className="block text-xs font-medium text-zinc-300 mb-1.5">
              Voz compatible ({form.language.toUpperCase()})
              {overrideFlags.ttsVoice && <OverrideBadge />}
            </label>
            <div className="flex gap-2">
              {compatibleVoices.length > 0 ? (
                <select
                  value={form.ttsVoice}
                  onChange={(e) => {
                    setForm({ ...form, ttsVoice: e.target.value });
                    setPreviewAudioUrl(null);
                  }}
                  className="flex-1 rounded border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
                >
                  {!compatibleVoices.some((v) => v.id === form.ttsVoice) && form.ttsVoice && (
                    <option value={form.ttsVoice}>{form.ttsVoice}</option>
                  )}
                  {compatibleVoices.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label} — {v.style} ({v.id})
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  type="text"
                  value={form.ttsVoice}
                  onChange={(e) => setForm({ ...form, ttsVoice: e.target.value })}
                  placeholder="ID de voz"
                  className="flex-1 rounded border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
                />
              )}

              <button
                type="button"
                onClick={() => void handlePlayVoicePreview()}
                disabled={previewLoading || !form.ttsVoice.trim()}
                className="inline-flex shrink-0 items-center gap-1.5 rounded border border-indigo-500/40 bg-indigo-600/20 px-3 py-2 text-xs font-medium text-indigo-200 hover:bg-indigo-600/30 disabled:opacity-50"
              >
                {previewLoading ? (
                  <>
                    <span className="h-3 w-3 animate-spin rounded-full border-2 border-indigo-300 border-t-transparent" />
                    Generando…
                  </>
                ) : (
                  <>▶ Probar voz</>
                )}
              </button>
            </div>
            <FieldError message={fieldErrors.ttsVoice} />
            {previewError && <p className="mt-1 text-xs text-rose-400">{previewError}</p>}
            {previewAudioUrl && (
              <div className="mt-2 flex items-center gap-2 rounded border border-zinc-800 bg-zinc-950 px-2.5 py-1.5">
                <audio
                  ref={audioPreviewRef}
                  controls
                  src={previewAudioUrl}
                  className="h-7 flex-1"
                />
                {previewCached !== null && (
                  <span className="font-mono text-[10px] text-zinc-500">
                    {previewCached ? "cache" : "nuevo"}
                  </span>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Modo visual + Subtítulos + Plantilla de miniatura */}
        <div className="grid gap-4 md:grid-cols-3">
          <div>
            <label className="block text-xs font-medium text-zinc-300 mb-1.5">
              Modo visual
              {overrideFlags.visualMode && <OverrideBadge />}
            </label>
            <select
              value={form.visualMode}
              onChange={(e) =>
                setForm({
                  ...form,
                  visualMode: e.target.value as "scenes" | "atmosphere",
                })
              }
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
            >
              {catalog.visual_modes.map((mode) => (
                <option key={mode} value={mode}>
                  {mode === "atmosphere" ? "Atmosphere (Loops)" : "Scenes (Imágenes por escena)"}
                </option>
              ))}
            </select>
            <FieldError message={fieldErrors.visualMode} />

            {form.visualMode === "scenes" && (
              <div className="mt-2">
                <label className="block text-[11px] text-zinc-400 mb-1">
                  Proveedor de imágenes
                  {overrideFlags.imageProvider && <OverrideBadge />}
                </label>
                <input
                  type="text"
                  value={form.imageProvider}
                  onChange={(e) => setForm({ ...form, imageProvider: e.target.value })}
                  placeholder="mock / openai / local"
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                />
              </div>
            )}
          </div>

          <div>
            <label className="block text-xs font-medium text-zinc-300 mb-1.5">
              Subtítulos
              {(overrideFlags.enableSubtitles || overrideFlags.subtitleStyle) && <OverrideBadge />}
            </label>
            <div className="space-y-2">
              <label className="flex items-center gap-2 rounded border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-zinc-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={form.enableSubtitles}
                  onChange={(e) => setForm({ ...form, enableSubtitles: e.target.checked })}
                  className="accent-indigo-500"
                />
                Activar subtítulos quemados (ASS)
              </label>
              {form.enableSubtitles && (
                <select
                  value={form.subtitleStyle}
                  onChange={(e) => setForm({ ...form, subtitleStyle: e.target.value })}
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                >
                  <option value="">Estilo por defecto</option>
                  {subtitleStyles.map((st) => (
                    <option key={st} value={st}>
                      {st}
                    </option>
                  ))}
                </select>
              )}
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-zinc-300 mb-1.5">
              Plantilla de miniatura
              {overrideFlags.thumbnailTemplate && <OverrideBadge />}
            </label>
            <select
              value={form.thumbnailTemplate}
              onChange={(e) => setForm({ ...form, thumbnailTemplate: e.target.value })}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
            >
              {!catalog.thumbnail_templates.some(
                (t) => `templates/thumbnails/${t.filename}` === form.thumbnailTemplate,
              ) &&
                form.thumbnailTemplate && (
                  <option value={form.thumbnailTemplate}>{form.thumbnailTemplate}</option>
                )}
              {catalog.thumbnail_templates.map((tpl) => (
                <option key={tpl.id} value={`templates/thumbnails/${tpl.filename}`}>
                  {tpl.label} ({tpl.filename})
                </option>
              ))}
            </select>
            <FieldError message={fieldErrors.thumbnailTemplate} />
          </div>
        </div>

        {/* Música ambiente + Volumen dB */}
        <div className="grid gap-4 md:grid-cols-12 items-start border-t border-zinc-800/80 pt-4">
          <div className="md:col-span-7">
            <label className="block text-xs font-medium text-zinc-300 mb-1.5">
              Música ambiente (`assets/music/`)
              {overrideFlags.ambientTrack && <OverrideBadge />}
            </label>
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={form.ambientTrack}
                onChange={(e) => setForm({ ...form, ambientTrack: e.target.value })}
                className="min-w-[200px] flex-1 rounded border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
              >
                <option value="">Sin música ambiente</option>
                {catalog.music.map((m) => (
                  <option key={m.filename} value={m.filename}>
                    {m.filename}
                  </option>
                ))}
              </select>
              {selectedMusicItem && (
                <audio
                  controls
                  src={selectedMusicItem.url}
                  className="h-9 max-w-[240px]"
                />
              )}
            </div>
            <FieldError message={fieldErrors.ambientTrack} />
          </div>

          <div className="md:col-span-5">
            <div className="flex items-center justify-between mb-1.5">
              <label className="text-xs font-medium text-zinc-300">
                Volumen de fondo
                {overrideFlags.ambientDb && <OverrideBadge />}
              </label>
              <span className="font-mono text-xs font-semibold text-indigo-300">
                {form.ambientDb.toFixed(1)} dB
              </span>
            </div>
            <input
              type="range"
              min={-30}
              max={-16}
              step={0.5}
              value={form.ambientDb}
              disabled={!form.ambientTrack}
              onChange={(e) => setForm({ ...form, ambientDb: Number(e.target.value) })}
              className="w-full accent-indigo-500 disabled:opacity-40"
            />
            <div className="flex justify-between font-mono text-[10px] text-zinc-500">
              <span>-30 dB (sutil)</span>
              <span>-23 dB</span>
              <span>-16 dB (presente)</span>
            </div>
            <FieldError message={fieldErrors.ambientDb} />
          </div>
        </div>

        {/* Loop visual (solo cuando modo visual usa atmosphere/loops) */}
        {form.visualMode === "atmosphere" && (
          <div className="grid gap-4 md:grid-cols-12 items-center border-t border-zinc-800/80 pt-4">
            <div className="md:col-span-7">
              <label className="block text-xs font-medium text-zinc-300 mb-1.5">
                Loop visual (`assets/loops/`)
                {overrideFlags.visualLoop && <OverrideBadge />}
              </label>
              <select
                value={form.visualLoop}
                onChange={(e) => setForm({ ...form, visualLoop: e.target.value })}
                className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
              >
                <option value="">Automático (rotación de loops)</option>
                {catalog.loops.map((loop) => (
                  <option key={loop.filename} value={loop.filename}>
                    {loop.filename}
                  </option>
                ))}
              </select>
            </div>

            <div className="md:col-span-5">
              {selectedLoopItem ? (
                <div className="overflow-hidden rounded-lg border border-zinc-800 bg-zinc-950">
                  {selectedLoopItem.media_type.startsWith("image/") ? (
                    <img
                      src={selectedLoopItem.url}
                      alt={selectedLoopItem.filename}
                      className="h-28 w-full object-cover"
                    />
                  ) : (
                    <video
                      src={selectedLoopItem.url}
                      muted
                      loop
                      autoPlay
                      playsInline
                      className="h-28 w-full object-cover"
                    />
                  )}
                </div>
              ) : (
                <div className="flex h-28 items-center justify-center rounded-lg border border-dashed border-zinc-800 bg-zinc-950/60 text-xs text-zinc-500">
                  Sin vista previa de loop
                </div>
              )}
            </div>
          </div>
        )}
      </section>

      {/* 4. Control de ejecución */}
      <section className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-5 space-y-4">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
          4. Control de ejecución
        </h3>

        <div className="grid gap-3 md:grid-cols-2">
          <label className="flex items-start gap-3 rounded-lg border border-zinc-800 bg-zinc-950/80 p-3.5 cursor-pointer hover:border-zinc-700">
            <input
              type="checkbox"
              checked={form.testMode}
              onChange={(e) => setForm({ ...form, testMode: e.target.checked })}
              className="mt-0.5 accent-indigo-500"
            />
            <div>
              <span className="block text-sm font-medium text-zinc-100">
                Modo prueba (<code className="font-mono text-xs text-indigo-300">--test-mode</code>)
              </span>
              <span className="mt-0.5 block text-xs text-zinc-400">
                Usa una corrida rápida y económica de ~30–45 segundos para validar el flujo completo.
              </span>
            </div>
          </label>

          <label className="flex items-start gap-3 rounded-lg border border-amber-500/30 bg-amber-950/15 p-3.5 cursor-pointer hover:border-amber-500/50">
            <input
              type="checkbox"
              checked={form.pauseAfterScript}
              onChange={(e) => setForm({ ...form, pauseAfterScript: e.target.checked })}
              className="mt-0.5 accent-amber-500"
            />
            <div>
              <span className="block text-sm font-medium text-amber-200">
                Pausar tras el guión
              </span>
              <span className="mt-0.5 block text-xs text-amber-300/80">
                Frena tras generar 02_script.json para revisar antes de gastar TTS/GPU
              </span>
            </div>
          </label>
        </div>

        <div className="flex items-center justify-end pt-2">
          <button
            type="submit"
            disabled={submitting}
            className="inline-flex items-center gap-2 rounded-md bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-500 disabled:opacity-50"
          >
            {submitting ? "Creando y encolando..." : "Crear y Encolar Video"}
          </button>
        </div>
      </section>
    </form>
  );
}
