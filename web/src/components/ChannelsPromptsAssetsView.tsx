import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiRequestError,
  cloneChannel,
  createChannel,
  deleteChannel,
  fetchCatalog,
  fetchChannels,
  fetchPromptDetail,
  fetchPrompts,
  fetchTtsVoices,
  requestTtsPreview,
  updateChannel,
  updatePrompt,
  uploadLoopAsset,
  uploadMusicAsset,
} from "../api";
import type {
  ChannelConfig,
  ChannelRecord,
  CuratedTTSVoice,
  PromptDetailResponse,
  PromptListItem,
  StudioCatalogResponse,
  ValidationIssue,
} from "../types";

type AdminSubTab = "channels" | "prompts" | "assets";

const PROMPT_VAR_REGEX = /\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}|\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}/g;

function extractVarsClient(content: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const match of content.matchAll(PROMPT_VAR_REGEX)) {
    const name = match[1] || match[2];
    if (name && !seen.has(name)) {
      seen.add(name);
      out.push(name);
    }
  }
  return out;
}

function makeDefaultChannelConfig(slug: string): ChannelConfig {
  return {
    channel_id: slug || "nuevo_canal",
    name: "Nuevo Canal",
    language: "es",
    niche: "misterio_narrado",
    source: {
      type: "original",
      subreddits: [],
      min_score: 0,
      min_words: 1500,
      max_age_days: null,
    },
    script: {
      target_duration_sec: 900,
      min_words: 2000,
      max_words: 2600,
      min_scenes: 20,
      max_scenes: 36,
    },
    llm: {
      provider: "openai",
      model: null,
      temperature: 0.7,
      max_tokens: 4096,
    },
    tts: {
      provider: "edge",
      voice: "es-MX-JorgeNeural",
      speed: 1.0,
      voice_pool: [],
      voice_rotation: "fixed",
    },
    audio: {
      ambient_track: null,
      ambient_db: -24.0,
      target_lufs: -16.0,
    },
    visual: {
      mode: "scenes",
      resolution: "1920x1080",
      fps: 30,
      enable_subtitles: true,
      subtitle_style: "clean_bottom",
      image_provider: "mock",
      loop_asset: null,
    },
    packaging: {
      thumbnail_template: "templates/thumbnails/mystery_editorial.html",
      brand_colors: ["#0B1120", "#F59E0B"],
      default_tags: ["storytelling", "misterio"],
    },
  };
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function toYamlPreview(obj: unknown, indent = 0): string {
  const pad = "  ".repeat(indent);
  if (obj === null || obj === undefined) return "null";
  if (typeof obj === "boolean" || typeof obj === "number") return String(obj);
  if (typeof obj === "string") {
    if (obj === "" || /[:#\n\r"']/.test(obj) || /^\s|\s$/.test(obj)) {
      return JSON.stringify(obj);
    }
    return obj;
  }
  if (Array.isArray(obj)) {
    if (obj.length === 0) return "[]";
    return obj
      .map((item) => {
        if (item !== null && typeof item === "object") {
          return `${pad}- ${toYamlPreview(item, indent + 1).trimStart()}`;
        }
        return `${pad}- ${toYamlPreview(item, indent + 1)}`;
      })
      .join("\n");
  }
  const entries = Object.entries(obj as Record<string, unknown>);
  return entries
    .map(([k, v]) => {
      if (v !== null && typeof v === "object" && !Array.isArray(v)) {
        return `${pad}${k}:\n${toYamlPreview(v, indent + 1)}`;
      }
      if (Array.isArray(v) && v.length > 0) {
        return `${pad}${k}:\n${toYamlPreview(v, indent + 1)}`;
      }
      return `${pad}${k}: ${toYamlPreview(v, indent + 1)}`;
    })
    .join("\n");
}

function findFieldError(issues: ValidationIssue[], pathPrefix: string): string | null {
  for (const issue of issues) {
    const joined = issue.loc
      .filter((seg) => seg !== "body" && seg !== "config")
      .join(".");
    if (joined === pathPrefix || joined.endsWith(`.${pathPrefix}`)) {
      return issue.msg;
    }
  }
  return null;
}

export function ChannelsPromptsAssetsView() {
  const [subTab, setSubTab] = useState<AdminSubTab>("channels");
  const [catalog, setCatalog] = useState<StudioCatalogResponse | null>(null);

  // ---------------- Channels state ----------------
  const [channels, setChannels] = useState<ChannelRecord[]>([]);
  const [channelsLoading, setChannelsLoading] = useState<boolean>(true);
  const [selectedSlug, setSelectedSlug] = useState<string | null>(null);
  const [isCreatingNew, setIsCreatingNew] = useState<boolean>(false);
  const [newSlugInput, setNewSlugInput] = useState<string>("");
  const [draftConfig, setDraftConfig] = useState<ChannelConfig | null>(null);
  const [subredditsText, setSubredditsText] = useState<string>("");
  const [tagsText, setTagsText] = useState<string>("");
  const [channelSaving, setChannelSaving] = useState<boolean>(false);
  const [channelMsg, setChannelMsg] = useState<string | null>(null);
  const [channelError, setChannelError] = useState<string | null>(null);
  const [channelIssues, setChannelIssues] = useState<ValidationIssue[]>([]);
  const [showYamlPreview, setShowYamlPreview] = useState<boolean>(false);
  const [confirmDeleteSlug, setConfirmDeleteSlug] = useState<string | null>(null);
  const [cloningFrom, setCloningFrom] = useState<string | null>(null);
  const [cloneSlugInput, setCloneSlugInput] = useState<string>("");

  // TTS catalog & preview in channel form
  const [curatedVoices, setCuratedVoices] = useState<CuratedTTSVoice[]>([]);
  const [customVoiceMode, setCustomVoiceMode] = useState<boolean>(false);
  const [poolVoiceToAdd, setPoolVoiceToAdd] = useState<string>("");
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [previewLabel, setPreviewLabel] = useState<string | null>(null);
  const [previewingVoiceId, setPreviewingVoiceId] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState<boolean>(false);
  const [previewError, setPreviewError] = useState<string | null>(null);

  // ---------------- Prompts state ----------------
  const [prompts, setPrompts] = useState<PromptListItem[]>([]);
  const [promptsLoading, setPromptsLoading] = useState<boolean>(false);
  const [selectedPromptPath, setSelectedPromptPath] = useState<string | null>(null);
  const [promptDetail, setPromptDetail] = useState<PromptDetailResponse | null>(null);
  const [promptDraft, setPromptDraft] = useState<string>("");
  const [promptSaving, setPromptSaving] = useState<boolean>(false);
  const [promptMsg, setPromptMsg] = useState<string | null>(null);
  const [promptError, setPromptError] = useState<string | null>(null);

  // ---------------- Assets state ----------------
  const [uploadingMusic, setUploadingMusic] = useState<boolean>(false);
  const [uploadingLoop, setUploadingLoop] = useState<boolean>(false);
  const [assetMsg, setAssetMsg] = useState<string | null>(null);
  const [assetError, setAssetError] = useState<string | null>(null);
  const musicInputRef = useRef<HTMLInputElement | null>(null);
  const loopInputRef = useRef<HTMLInputElement | null>(null);

  const loadCatalogAndChannels = useCallback(async (keepSlug?: string | null) => {
    setChannelsLoading(true);
    try {
      const [cat, chList, voicesList] = await Promise.all([
        fetchCatalog(),
        fetchChannels(),
        fetchTtsVoices(),
      ]);
      setCatalog(cat);
      setChannels(chList);
      setCuratedVoices(voicesList);

      const targetSlug = keepSlug ?? selectedSlug;
      const found = chList.find((c) => c.slug === targetSlug) ?? chList[0] ?? null;
      if (found && !isCreatingNew) {
        const cloned = structuredClone(found.config);
        cloned.tts.voice_pool = cloned.tts.voice_pool ?? [];
        cloned.tts.voice_rotation = cloned.tts.voice_rotation ?? "fixed";
        setSelectedSlug(found.slug);
        setDraftConfig(cloned);
        setCustomVoiceMode(false);
        setSubredditsText((found.config.source.subreddits ?? []).join(", "));
        setTagsText((found.config.packaging.default_tags ?? []).join(", "));
      }
      setChannelError(null);
    } catch (err) {
      setChannelError(err instanceof Error ? err.message : String(err));
    } finally {
      setChannelsLoading(false);
    }
  }, [selectedSlug, isCreatingNew]);

  const loadPromptsList = useCallback(async (selectPath?: string | null) => {
    setPromptsLoading(true);
    try {
      const list = await fetchPrompts();
      setPrompts(list);
      const target = selectPath ?? selectedPromptPath ?? list[0]?.path ?? null;
      if (target) {
        setSelectedPromptPath(target);
        const detail = await fetchPromptDetail(target);
        setPromptDetail(detail);
        setPromptDraft(detail.content);
      }
      setPromptError(null);
    } catch (err) {
      setPromptError(err instanceof Error ? err.message : String(err));
    } finally {
      setPromptsLoading(false);
    }
  }, [selectedPromptPath]);

  useEffect(() => {
    void loadCatalogAndChannels();
  }, []);

  useEffect(() => {
    if (subTab === "prompts" && prompts.length === 0) {
      void loadPromptsList();
    }
  }, [subTab, prompts.length, loadPromptsList]);

  const selectChannel = (rec: ChannelRecord) => {
    setIsCreatingNew(false);
    setCloningFrom(null);
    setConfirmDeleteSlug(null);
    setSelectedSlug(rec.slug);
    const cloned = structuredClone(rec.config);
    cloned.tts.voice_pool = cloned.tts.voice_pool ?? [];
    cloned.tts.voice_rotation = cloned.tts.voice_rotation ?? "fixed";
    setDraftConfig(cloned);
    setCustomVoiceMode(false);
    setPoolVoiceToAdd("");
    setSubredditsText((rec.config.source.subreddits ?? []).join(", "));
    setTagsText((rec.config.packaging.default_tags ?? []).join(", "));
    setChannelMsg(null);
    setChannelError(null);
    setChannelIssues([]);
    setPreviewUrl(null);
    setPreviewLabel(null);
    setPreviewError(null);
  };

  const startCreateChannel = () => {
    setIsCreatingNew(true);
    setCloningFrom(null);
    setConfirmDeleteSlug(null);
    setSelectedSlug(null);
    setNewSlugInput("");
    const fresh = makeDefaultChannelConfig("nuevo_canal");
    setDraftConfig(fresh);
    setCustomVoiceMode(false);
    setPoolVoiceToAdd("");
    setSubredditsText("");
    setTagsText(fresh.packaging.default_tags.join(", "));
    setChannelMsg(null);
    setChannelError(null);
    setChannelIssues([]);
    setPreviewUrl(null);
    setPreviewLabel(null);
  };

  const handleSaveChannel = async () => {
    if (!draftConfig) return;
    setChannelSaving(true);
    setChannelMsg(null);
    setChannelError(null);
    setChannelIssues([]);

    const payloadCfg: ChannelConfig = {
      ...draftConfig,
      source: {
        ...draftConfig.source,
        subreddits: subredditsText
          .split(",")
          .map((s) => s.trim().replace(/^r\//i, ""))
          .filter(Boolean),
      },
      packaging: {
        ...draftConfig.packaging,
        default_tags: tagsText
          .split(",")
          .map((t) => t.trim())
          .filter(Boolean),
      },
    };

    try {
      if (isCreatingNew) {
        const slug = newSlugInput.trim().toLowerCase();
        const created = await createChannel(slug, { ...payloadCfg, channel_id: slug });
        setIsCreatingNew(false);
        setSelectedSlug(created.slug);
        setDraftConfig(structuredClone(created.config));
        setChannelMsg(`Canal "${created.slug}" creado en channels/${created.filename}.`);
        await loadCatalogAndChannels(created.slug);
      } else if (selectedSlug) {
        const updated = await updateChannel(selectedSlug, {
          ...payloadCfg,
          channel_id: selectedSlug,
        });
        setDraftConfig(structuredClone(updated.config));
        setChannelMsg(`Cambios guardados en channels/${updated.filename}.`);
        await loadCatalogAndChannels(updated.slug);
      }
    } catch (err) {
      if (err instanceof ApiRequestError) {
        setChannelError(err.message);
        setChannelIssues(err.validationIssues);
      } else {
        setChannelError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setChannelSaving(false);
    }
  };

  const handleCloneChannel = async (sourceSlug: string) => {
    const targetSlug = cloneSlugInput.trim().toLowerCase();
    if (!targetSlug) return;
    setChannelSaving(true);
    setChannelError(null);
    setChannelIssues([]);
    try {
      const cloned = await cloneChannel(sourceSlug, targetSlug);
      setCloningFrom(null);
      setCloneSlugInput("");
      setIsCreatingNew(false);
      setSelectedSlug(cloned.slug);
      setDraftConfig(structuredClone(cloned.config));
      setChannelMsg(`Canal clonado a channels/${cloned.filename}.`);
      await loadCatalogAndChannels(cloned.slug);
    } catch (err) {
      if (err instanceof ApiRequestError) {
        setChannelError(err.message);
        setChannelIssues(err.validationIssues);
      } else {
        setChannelError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setChannelSaving(false);
    }
  };

  const handleDeleteChannel = async (slug: string) => {
    setChannelSaving(true);
    setChannelError(null);
    setChannelMsg(null);
    try {
      await deleteChannel(slug);
      setConfirmDeleteSlug(null);
      setChannelMsg(`Canal "${slug}" eliminado.`);
      const remaining = channels.filter((c) => c.slug !== slug);
      await loadCatalogAndChannels(remaining[0]?.slug ?? null);
    } catch (err) {
      setChannelError(err instanceof Error ? err.message : String(err));
    } finally {
      setChannelSaving(false);
    }
  };

  const handleTestVoice = async (voiceOverride?: string) => {
    if (!draftConfig) return;
    const targetVoice = (voiceOverride ?? draftConfig.tts.voice).trim();
    if (!targetVoice) {
      setPreviewError("Seleccioná o ingresá una voz antes de probar.");
      return;
    }
    setPreviewLoading(true);
    setPreviewingVoiceId(targetVoice);
    setPreviewError(null);
    try {
      const res = await requestTtsPreview({
        provider: draftConfig.tts.provider,
        voice: targetVoice,
        language: draftConfig.language,
        speed: draftConfig.tts.speed,
      });
      const meta = curatedVoices.find(
        (v) => v.id === targetVoice && v.provider === draftConfig.tts.provider,
      );
      setPreviewLabel(
        meta
          ? `${meta.label} (${meta.accent}) · ${draftConfig.tts.speed.toFixed(2)}x`
          : `${targetVoice} · ${draftConfig.tts.speed.toFixed(2)}x`,
      );
      setPreviewUrl(`${res.url}?t=${Date.now()}`);
    } catch (err) {
      setPreviewError(err instanceof Error ? err.message : String(err));
    } finally {
      setPreviewLoading(false);
      setPreviewingVoiceId(null);
    }
  };

  // ---------------- Prompts handlers ----------------
  const handleSelectPrompt = async (path: string) => {
    setSelectedPromptPath(path);
    setPromptMsg(null);
    setPromptError(null);
    try {
      const detail = await fetchPromptDetail(path);
      setPromptDetail(detail);
      setPromptDraft(detail.content);
    } catch (err) {
      setPromptError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSavePrompt = async () => {
    if (!selectedPromptPath) return;
    setPromptSaving(true);
    setPromptMsg(null);
    setPromptError(null);
    try {
      const updated = await updatePrompt(selectedPromptPath, promptDraft);
      setPromptDetail(updated);
      setPromptDraft(updated.content);
      setPromptMsg(`Prompt guardado en prompts/${updated.path}.`);
      const list = await fetchPrompts();
      setPrompts(list);
    } catch (err) {
      setPromptError(err instanceof Error ? err.message : String(err));
    } finally {
      setPromptSaving(false);
    }
  };

  const promptVarsNow = useMemo(() => extractVarsClient(promptDraft), [promptDraft]);
  const missingOriginalVars = useMemo(() => {
    if (!promptDetail) return [];
    const currentSet = new Set(promptVarsNow);
    return promptDetail.variables.filter((v) => !currentSet.has(v));
  }, [promptDetail, promptVarsNow]);

  const promptDirty = promptDetail !== null && promptDraft !== promptDetail.content;

  // ---------------- Assets handlers ----------------
  const handleUploadMusic = async (file: File) => {
    setUploadingMusic(true);
    setAssetError(null);
    setAssetMsg(null);
    try {
      const res = await uploadMusicAsset(file);
      setAssetMsg(`Audio subido: ${res.filename}`);
      const cat = await fetchCatalog();
      setCatalog(cat);
    } catch (err) {
      setAssetError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploadingMusic(false);
    }
  };

  const handleUploadLoop = async (file: File) => {
    setUploadingLoop(true);
    setAssetError(null);
    setAssetMsg(null);
    try {
      const res = await uploadLoopAsset(file);
      setAssetMsg(`Loop subido: ${res.filename}`);
      const cat = await fetchCatalog();
      setCatalog(cat);
    } catch (err) {
      setAssetError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploadingLoop(false);
    }
  };

  // Available curated voices for selected TTS provider & language
  const availableVoices = useMemo(() => {
    if (!draftConfig) return [];
    const provider = draftConfig.tts.provider;
    const langBase = draftConfig.language.trim().toLowerCase().split("-")[0];

    const fromEndpoint = curatedVoices.filter((v) => v.provider === provider);
    if (fromEndpoint.length > 0) {
      const byLang = fromEndpoint.filter((v) => v.language === langBase);
      return byLang.length > 0 ? byLang : fromEndpoint;
    }

    if (!catalog) return [];
    const providerInfo = catalog.tts_providers[provider];
    if (!providerInfo) return [];
    const fallback =
      providerInfo.voices[draftConfig.language] ??
      providerInfo.voices[langBase] ??
      Object.values(providerInfo.voices).flat();
    return fallback.map((v) => ({
      id: v.id,
      label: v.label,
      provider,
      language: v.language ?? langBase,
      accent: v.accent ?? "",
      gender: v.gender,
      style: v.style,
    }));
  }, [curatedVoices, catalog, draftConfig]);

  const voiceById = useMemo(() => {
    const map = new Map<string, CuratedTTSVoice>();
    for (const v of curatedVoices) {
      map.set(`${v.provider}:${v.id}`, v);
    }
    return map;
  }, [curatedVoices]);

  const isCurrentVoiceInCatalog = useMemo(() => {
    if (!draftConfig) return false;
    return availableVoices.some((v) => v.id === draftConfig.tts.voice);
  }, [availableVoices, draftConfig]);

  const currentVoicePool = draftConfig?.tts.voice_pool ?? [];
  const currentVoiceRotation = draftConfig?.tts.voice_rotation ?? "fixed";

  const addablePoolVoices = useMemo(() => {
    const existing = new Set(currentVoicePool);
    return availableVoices.filter((v) => !existing.has(v.id));
  }, [availableVoices, currentVoicePool]);

  const selectedMusicUrl = useMemo(() => {
    if (!draftConfig?.audio.ambient_track || !catalog) return null;
    const fname = draftConfig.audio.ambient_track.split("/").pop();
    const found = catalog.music.find((m) => m.filename === fname);
    return found?.url ?? null;
  }, [draftConfig, catalog]);

  const selectedLoopItem = useMemo(() => {
    if (!draftConfig?.visual.loop_asset || !catalog) return null;
    const fname = draftConfig.visual.loop_asset.split("/").pop();
    return catalog.loops.find((l) => l.filename === fname) ?? null;
  }, [draftConfig, catalog]);

  const yamlPreviewText = useMemo(() => {
    if (!draftConfig) return "";
    const previewObj: ChannelConfig = {
      ...draftConfig,
      channel_id: isCreatingNew ? newSlugInput.trim() || "nuevo_canal" : draftConfig.channel_id,
      source: {
        ...draftConfig.source,
        subreddits: subredditsText
          .split(",")
          .map((s) => s.trim().replace(/^r\//i, ""))
          .filter(Boolean),
      },
      packaging: {
        ...draftConfig.packaging,
        default_tags: tagsText
          .split(",")
          .map((t) => t.trim())
          .filter(Boolean),
      },
    };
    return toYamlPreview(previewObj);
  }, [draftConfig, isCreatingNew, newSlugInput, subredditsText, tagsText]);

  return (
    <div className="space-y-5">
      {/* Cabecera */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-zinc-100">
            Canales, Prompts y Assets
          </h2>
          <p className="text-xs text-zinc-400">
            Administrá perfiles YAML, plantillas narrativas Markdown y biblioteca multimedia sin tocar archivos a mano.
          </p>
        </div>

        {/* Sub-pestañas */}
        <div className="flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900/70 p-1">
          {(
            [
              { id: "channels", label: `Canales (${channels.length})` },
              { id: "prompts", label: `Prompts (${prompts.length || catalog?.prompts.length || 0})` },
              {
                id: "assets",
                label: `Assets (${(catalog?.music.length ?? 0) + (catalog?.loops.length ?? 0)})`,
              },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setSubTab(tab.id)}
              className={`rounded-md px-3 py-1.5 text-xs font-semibold transition-colors ${
                subTab === tab.id
                  ? "bg-indigo-600 text-white"
                  : "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {/* ================================================================= */}
      {/* SUB-PESTAÑA 1: CANALES                                            */}
      {/* ================================================================= */}
      {subTab === "channels" && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Panel izquierdo: Lista de canales */}
          <div className="space-y-3 lg:col-span-4">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                Perfiles (`channels/*.yaml`)
              </h3>
              <button
                type="button"
                onClick={startCreateChannel}
                className="rounded bg-indigo-600 px-2.5 py-1 text-xs font-semibold text-white hover:bg-indigo-500"
              >
                + Nuevo canal
              </button>
            </div>

            {channelsLoading ? (
              <div className="rounded-lg border border-zinc-800 bg-zinc-900/40 p-4 text-xs text-zinc-400">
                Cargando canales...
              </div>
            ) : (
              <div className="space-y-2">
                {channels.map((ch) => {
                  const isSelected = !isCreatingNew && selectedSlug === ch.slug;
                  return (
                    <div
                      key={ch.slug}
                      className={`rounded-lg border p-3 transition-colors ${
                        isSelected
                          ? "border-indigo-500/60 bg-indigo-500/10"
                          : "border-zinc-800 bg-zinc-900/60 hover:border-zinc-700"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => selectChannel(ch)}
                        className="w-full text-left"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-semibold text-zinc-100">
                            {ch.config.name}
                          </span>
                          <span className="rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 font-mono text-[10px] uppercase text-zinc-300">
                            {ch.config.language}
                          </span>
                        </div>
                        <div className="mt-1 flex items-center gap-2 font-mono text-[11px] text-zinc-400">
                          <span>{ch.slug}</span>
                          <span>·</span>
                          <span>{ch.config.tts.provider}</span>
                          <span>·</span>
                          <span>{ch.config.visual.mode}</span>
                        </div>
                      </button>

                      <div className="mt-2 flex items-center justify-end gap-2 border-t border-zinc-800/70 pt-2">
                        <button
                          type="button"
                          onClick={() => {
                            setCloningFrom(cloningFrom === ch.slug ? null : ch.slug);
                            setCloneSlugInput(`${ch.slug}_v2`);
                          }}
                          className="rounded border border-zinc-700 bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-300 hover:bg-zinc-700"
                        >
                          Clonar
                        </button>
                      </div>

                      {cloningFrom === ch.slug && (
                        <div className="mt-2 flex items-center gap-1.5">
                          <input
                            type="text"
                            value={cloneSlugInput}
                            onChange={(e) => setCloneSlugInput(e.target.value)}
                            placeholder="nuevo_slug"
                            className="flex-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                          />
                          <button
                            type="button"
                            disabled={channelSaving || !cloneSlugInput.trim()}
                            onClick={() => void handleCloneChannel(ch.slug)}
                            className="rounded bg-emerald-600 px-2.5 py-1 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                          >
                            OK
                          </button>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Panel derecho: Formulario estructurado */}
          <div className="space-y-4 lg:col-span-8">
            {channelError && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-200">
                {channelError}
              </div>
            )}
            {channelMsg && (
              <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
                {channelMsg}
              </div>
            )}

            {!draftConfig ? (
              <div className="rounded-lg border border-zinc-800 bg-zinc-900/40 p-8 text-center text-xs text-zinc-500">
                Seleccioná un canal o creá uno nuevo.
              </div>
            ) : (
              <div className="space-y-4 rounded-lg border border-zinc-800 bg-zinc-900/60 p-5">
                {/* Encabezado del editor */}
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 pb-3">
                  <div>
                    <h3 className="text-sm font-semibold text-zinc-100">
                      {isCreatingNew ? "Crear nuevo canal" : `Editando: ${selectedSlug}.yaml`}
                    </h3>
                    <p className="text-[11px] text-zinc-400">
                      Validado en vivo contra `ChannelConfig` (Pydantic v2).
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    {!isCreatingNew && selectedSlug && (
                      confirmDeleteSlug === selectedSlug ? (
                        <div className="flex items-center gap-1.5">
                          <span className="text-[11px] text-rose-300">¿Eliminar?</span>
                          <button
                            type="button"
                            disabled={channelSaving}
                            onClick={() => void handleDeleteChannel(selectedSlug)}
                            className="rounded bg-rose-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-rose-500"
                          >
                            Sí, borrar
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmDeleteSlug(null)}
                            className="rounded border border-zinc-700 bg-zinc-800 px-2 py-1.5 text-xs text-zinc-300"
                          >
                            Cancelar
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          disabled={channels.length <= 1 || channelSaving}
                          title={
                            channels.length <= 1
                              ? "No se puede borrar el último canal restante"
                              : "Eliminar canal"
                          }
                          onClick={() => setConfirmDeleteSlug(selectedSlug)}
                          className="rounded border border-rose-500/40 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 disabled:cursor-not-allowed disabled:opacity-40"
                        >
                          Eliminar canal
                        </button>
                      )
                    )}
                    <button
                      type="button"
                      disabled={channelSaving}
                      onClick={() => void handleSaveChannel()}
                      className="rounded bg-emerald-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                    >
                      {channelSaving
                        ? "Guardando..."
                        : isCreatingNew
                          ? "Crear canal"
                          : "Guardar cambios"}
                    </button>
                  </div>
                </div>

                {/* Sección 1: Identidad e idioma */}
                <section className="space-y-3">
                  <h4 className="text-[11px] font-semibold uppercase tracking-wider text-indigo-300">
                    1. Identidad e idioma
                  </h4>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    {isCreatingNew && (
                      <div>
                        <label className="mb-1 block text-xs text-zinc-300">
                          Slug del archivo (`channels/slug.yaml`)
                        </label>
                        <input
                          type="text"
                          value={newSlugInput}
                          onChange={(e) => setNewSlugInput(e.target.value)}
                          placeholder="ej: terror_latam_es"
                          className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                        />
                        {findFieldError(channelIssues, "slug") && (
                          <p className="mt-1 text-[11px] text-rose-400">
                            {findFieldError(channelIssues, "slug")}
                          </p>
                        )}
                      </div>
                    )}
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Nombre visible</label>
                      <input
                        type="text"
                        value={draftConfig.name}
                        onChange={(e) =>
                          setDraftConfig({ ...draftConfig, name: e.target.value })
                        }
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                      />
                      {findFieldError(channelIssues, "name") && (
                        <p className="mt-1 text-[11px] text-rose-400">
                          {findFieldError(channelIssues, "name")}
                        </p>
                      )}
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Idioma (ej. es, en)</label>
                      <input
                        type="text"
                        value={draftConfig.language}
                        onChange={(e) =>
                          setDraftConfig({ ...draftConfig, language: e.target.value })
                        }
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                      />
                      {findFieldError(channelIssues, "language") && (
                        <p className="mt-1 text-[11px] text-rose-400">
                          {findFieldError(channelIssues, "language")}
                        </p>
                      )}
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Nicho</label>
                      <input
                        type="text"
                        value={draftConfig.niche}
                        onChange={(e) =>
                          setDraftConfig({ ...draftConfig, niche: e.target.value })
                        }
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                      />
                    </div>
                  </div>
                </section>

                {/* Sección 2: Fuente / Reddit */}
                <section className="space-y-3 border-t border-zinc-800/80 pt-3">
                  <h4 className="text-[11px] font-semibold uppercase tracking-wider text-indigo-300">
                    2. Fuente de historias
                  </h4>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Tipo</label>
                      <select
                        value={draftConfig.source.type}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            source: {
                              ...draftConfig.source,
                              type: e.target.value as "original" | "reddit",
                            },
                          })
                        }
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
                      >
                        <option value="original">Historia original (LLM)</option>
                        <option value="reddit">Reddit</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Mín. palabras</label>
                      <input
                        type="number"
                        min={0}
                        value={draftConfig.source.min_words}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            source: {
                              ...draftConfig.source,
                              min_words: Math.max(0, Number(e.target.value) || 0),
                            },
                          })
                        }
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Mín. score Reddit</label>
                      <input
                        type="number"
                        min={0}
                        value={draftConfig.source.min_score}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            source: {
                              ...draftConfig.source,
                              min_score: Math.max(0, Number(e.target.value) || 0),
                            },
                          })
                        }
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                      />
                    </div>
                  </div>
                  {draftConfig.source.type === "reddit" && (
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">
                        Subreddits (separados por coma)
                      </label>
                      <input
                        type="text"
                        value={subredditsText}
                        onChange={(e) => setSubredditsText(e.target.value)}
                        placeholder="nosleep, HFY, shortstories"
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-100"
                      />
                      {findFieldError(channelIssues, "source.subreddits") && (
                        <p className="mt-1 text-[11px] text-rose-400">
                          {findFieldError(channelIssues, "source.subreddits")}
                        </p>
                      )}
                    </div>
                  )}
                </section>

                {/* Sección 3: LLM */}
                <section className="space-y-3 border-t border-zinc-800/80 pt-3">
                  <h4 className="text-[11px] font-semibold uppercase tracking-wider text-indigo-300">
                    3. LLM
                  </h4>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Proveedor</label>
                      <input
                        type="text"
                        value={draftConfig.llm.provider}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            llm: { ...draftConfig.llm, provider: e.target.value },
                          })
                        }
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Modelo (vacío = .env)</label>
                      <input
                        type="text"
                        value={draftConfig.llm.model ?? ""}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            llm: {
                              ...draftConfig.llm,
                              model: e.target.value.trim() ? e.target.value : null,
                            },
                          })
                        }
                        placeholder="LLM_DEFAULT_MODEL"
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Temperatura</label>
                      <input
                        type="number"
                        step={0.05}
                        min={0}
                        max={2}
                        value={draftConfig.llm.temperature}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            llm: {
                              ...draftConfig.llm,
                              temperature: Number(e.target.value) || 0,
                            },
                          })
                        }
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Max tokens</label>
                      <input
                        type="number"
                        min={1}
                        value={draftConfig.llm.max_tokens ?? ""}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            llm: {
                              ...draftConfig.llm,
                              max_tokens: e.target.value ? Number(e.target.value) : null,
                            },
                          })
                        }
                        placeholder="4096"
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                      />
                    </div>
                  </div>
                </section>

                {/* Sección 4: Voz y TTS */}
                <section className="space-y-3 border-t border-zinc-800/80 pt-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h4 className="text-[11px] font-semibold uppercase tracking-wider text-indigo-300">
                      4. Voz y TTS
                    </h4>
                    <button
                      type="button"
                      disabled={previewLoading || !draftConfig.tts.voice.trim()}
                      onClick={() => void handleTestVoice()}
                      className="rounded border border-indigo-500/50 bg-indigo-500/15 px-2.5 py-1 text-[11px] font-semibold text-indigo-200 hover:bg-indigo-500/25 disabled:opacity-50"
                    >
                      {previewLoading && previewingVoiceId === draftConfig.tts.voice.trim()
                        ? "Generando preview..."
                        : "▶ Probar voz"}
                    </button>
                  </div>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-12">
                    <div className="sm:col-span-3">
                      <label className="mb-1 block text-xs text-zinc-300">Proveedor TTS</label>
                      <select
                        value={draftConfig.tts.provider}
                        onChange={(e) => {
                          const nextProvider = e.target.value as ChannelConfig["tts"]["provider"];
                          const langBase = draftConfig.language.trim().toLowerCase().split("-")[0];
                          const providerVoices = curatedVoices.filter(
                            (v) => v.provider === nextProvider,
                          );
                          const langVoices = providerVoices.filter((v) => v.language === langBase);
                          const candidates = langVoices.length > 0 ? langVoices : providerVoices;

                          const otherProviderIds = new Set(
                            curatedVoices
                              .filter((v) => v.provider !== nextProvider)
                              .map((v) => v.id),
                          );
                          const nextPool = (draftConfig.tts.voice_pool ?? []).filter(
                            (id) => !otherProviderIds.has(id),
                          );

                          let nextVoice = draftConfig.tts.voice;
                          const matchesNewProvider = candidates.some((v) => v.id === nextVoice);
                          if (!matchesNewProvider && candidates.length > 0) {
                            nextVoice = candidates[0].id;
                            setCustomVoiceMode(false);
                          }
                          setPreviewUrl(null);
                          setPreviewLabel(null);
                          setDraftConfig((prev) =>
                            prev
                              ? {
                                  ...prev,
                                  tts: {
                                    ...prev.tts,
                                    provider: nextProvider,
                                    voice: nextVoice,
                                    voice_pool: nextPool,
                                  },
                                }
                              : prev,
                          );
                        }}
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
                      >
                        <option value="edge">edge (Microsoft)</option>
                        <option value="kokoro">kokoro (ONNX local)</option>
                        <option value="elevenlabs">elevenlabs</option>
                        <option value="openai">openai</option>
                      </select>
                    </div>
                    <div className="sm:col-span-6">
                      <label className="mb-1 block text-xs text-zinc-300">Voz principal</label>
                      <select
                        value={
                          customVoiceMode || !isCurrentVoiceInCatalog
                            ? "__custom__"
                            : draftConfig.tts.voice
                        }
                        onChange={(e) => {
                          const selected = e.target.value;
                          if (selected === "__custom__") {
                            setCustomVoiceMode(true);
                            return;
                          }
                          setCustomVoiceMode(false);
                          setDraftConfig((prev) =>
                            prev
                              ? {
                                  ...prev,
                                  tts: { ...prev.tts, voice: selected },
                                }
                              : prev,
                          );
                        }}
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                      >
                        {availableVoices.map((v) => (
                          <option key={v.id} value={v.id}>
                            {v.label}
                            {v.accent ? ` (${v.accent})` : ""} — {v.style}
                          </option>
                        ))}
                        <option value="__custom__">Otra voz (ID manual)...</option>
                      </select>
                      {(customVoiceMode || !isCurrentVoiceInCatalog) && (
                        <input
                          type="text"
                          value={draftConfig.tts.voice}
                          onChange={(e) => {
                            const val = e.target.value;
                            setDraftConfig((prev) =>
                              prev
                                ? {
                                    ...prev,
                                    tts: { ...prev.tts, voice: val },
                                  }
                                : prev,
                            );
                          }}
                          placeholder="Ej: en-US-ChristopherNeural o bm_george"
                          className="mt-1.5 w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                        />
                      )}
                      {findFieldError(channelIssues, "tts.voice") && (
                        <p className="mt-1 text-[11px] text-rose-400">
                          {findFieldError(channelIssues, "tts.voice")}
                        </p>
                      )}
                    </div>
                    <div className="sm:col-span-3">
                      <label className="mb-1 block text-xs text-zinc-300">Velocidad</label>
                      <input
                        type="number"
                        step={0.05}
                        min={0.3}
                        max={4}
                        value={draftConfig.tts.speed}
                        onChange={(e) => {
                          const parsed = parseFloat(e.target.value);
                          if (!Number.isNaN(parsed)) {
                            setDraftConfig((prev) =>
                              prev
                                ? {
                                    ...prev,
                                    tts: { ...prev.tts, speed: parsed },
                                  }
                                : prev,
                            );
                          }
                        }}
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                      />
                    </div>
                  </div>

                  {/* Pool opcional de 2–3 narradores */}
                  <div className="rounded-md border border-zinc-800 bg-zinc-950/60 p-3 space-y-2.5">
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-12 sm:items-center">
                      <div className="sm:col-span-5">
                        <label className="mb-1 block text-xs font-medium text-zinc-300">
                          Modo de narrador
                        </label>
                        <select
                          value={currentVoiceRotation}
                          onChange={(e) => {
                            const nextMode = e.target.value as
                              | "fixed"
                              | "round_robin"
                              | "random";
                            setDraftConfig((prev) => {
                              if (!prev) return prev;
                              const existingPool = prev.tts.voice_pool ?? [];
                              const seededPool =
                                nextMode !== "fixed" &&
                                existingPool.length === 0 &&
                                prev.tts.voice.trim()
                                  ? [prev.tts.voice.trim()]
                                  : existingPool;
                              return {
                                ...prev,
                                tts: {
                                  ...prev.tts,
                                  voice_rotation: nextMode,
                                  voice_pool: seededPool,
                                },
                              };
                            });
                          }}
                          className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
                        >
                          <option value="fixed">Voz fija (principal)</option>
                          <option value="round_robin">Rotar en orden (Round-Robin)</option>
                          <option value="random">Aleatoria del pool</option>
                        </select>
                      </div>
                      <div className="sm:col-span-7 text-[11px] text-zinc-400">
                        {currentVoiceRotation === "fixed" ? (
                          <span>
                            Todos los videos de este canal usarán siempre la voz principal{" "}
                            <span className="font-mono text-zinc-200">{draftConfig.tts.voice}</span>.
                          </span>
                        ) : (
                          <span>
                            Elegí 2 o 3 narradores. Al crear cada job se fija la voz concreta en{" "}
                            <span className="font-mono text-zinc-300">00_job_config.json</span> para mantener la idempotencia.
                          </span>
                        )}
                      </div>
                    </div>

                    {currentVoiceRotation !== "fixed" && (
                      <div className="space-y-2 border-t border-zinc-800/80 pt-2.5">
                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-medium text-zinc-300">
                            Pool de narradores ({currentVoicePool.length}/3)
                          </span>
                          {currentVoicePool.length < 2 && (
                            <span className="text-[10px] text-amber-300">
                              Recomendado: 2 o 3 voces distintas
                            </span>
                          )}
                        </div>

                        {currentVoicePool.length > 0 && (
                          <div className="space-y-1.5">
                            {currentVoicePool.map((voiceId, idx) => {
                              const info = voiceById.get(
                                `${draftConfig.tts.provider}:${voiceId}`,
                              );
                              const isPreviewing =
                                previewLoading && previewingVoiceId === voiceId;
                              return (
                                <div
                                  key={voiceId}
                                  className="flex items-center justify-between gap-2 rounded border border-zinc-800 bg-zinc-900/80 px-2.5 py-1.5"
                                >
                                  <div className="min-w-0 flex items-center gap-2">
                                    <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                                      #{idx + 1}
                                    </span>
                                    <span className="truncate text-xs font-medium text-zinc-100">
                                      {info
                                        ? `${info.label}${info.accent ? ` (${info.accent})` : ""}`
                                        : voiceId}
                                    </span>
                                    {info && (
                                      <span className="hidden truncate text-[11px] text-zinc-400 sm:inline">
                                        · {info.style}
                                      </span>
                                    )}
                                  </div>
                                  <div className="flex shrink-0 items-center gap-1.5">
                                    <button
                                      type="button"
                                      disabled={previewLoading}
                                      onClick={() => void handleTestVoice(voiceId)}
                                      title={`Probar ${voiceId}`}
                                      className="rounded border border-indigo-500/40 bg-indigo-500/15 px-2 py-0.5 text-[11px] font-semibold text-indigo-200 hover:bg-indigo-500/25 disabled:opacity-50"
                                    >
                                      {isPreviewing ? "..." : "▶"}
                                    </button>
                                    <button
                                      type="button"
                                      onClick={() =>
                                        setDraftConfig((prev) =>
                                          prev
                                            ? {
                                                ...prev,
                                                tts: {
                                                  ...prev.tts,
                                                  voice_pool: (prev.tts.voice_pool ?? []).filter(
                                                    (v) => v !== voiceId,
                                                  ),
                                                },
                                              }
                                            : prev,
                                        )
                                      }
                                      title="Quitar del pool"
                                      className="rounded border border-zinc-700 bg-zinc-800 px-1.5 py-0.5 text-[11px] text-zinc-300 hover:border-rose-500/40 hover:text-rose-300"
                                    >
                                      ✕
                                    </button>
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        )}

                        {currentVoicePool.length < 3 && (
                          <div className="flex flex-wrap items-center gap-2">
                            <select
                              value={poolVoiceToAdd}
                              onChange={(e) => setPoolVoiceToAdd(e.target.value)}
                              className="min-w-0 flex-1 rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
                            >
                              <option value="">Elegir voz para agregar al pool...</option>
                              {addablePoolVoices.map((v) => (
                                <option key={v.id} value={v.id}>
                                  {v.label}
                                  {v.accent ? ` (${v.accent})` : ""} — {v.style}
                                </option>
                              ))}
                            </select>
                            <button
                              type="button"
                              disabled={!poolVoiceToAdd || currentVoicePool.length >= 3}
                              onClick={() => {
                                if (!poolVoiceToAdd) return;
                                setDraftConfig((prev) => {
                                  if (!prev) return prev;
                                  const pool = prev.tts.voice_pool ?? [];
                                  if (pool.includes(poolVoiceToAdd) || pool.length >= 3) {
                                    return prev;
                                  }
                                  return {
                                    ...prev,
                                    tts: {
                                      ...prev.tts,
                                      voice_pool: [...pool, poolVoiceToAdd],
                                    },
                                  };
                                });
                                setPoolVoiceToAdd("");
                              }}
                              className="rounded bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-40"
                            >
                              + Agregar
                            </button>
                          </div>
                        )}

                        {findFieldError(channelIssues, "tts.voice_pool") && (
                          <p className="text-[11px] text-rose-400">
                            {findFieldError(channelIssues, "tts.voice_pool")}
                          </p>
                        )}
                      </div>
                    )}
                  </div>

                  {previewError && <p className="text-xs text-rose-400">{previewError}</p>}
                  {previewUrl && (
                    <div className="space-y-1 rounded-md border border-zinc-800 bg-zinc-950/70 p-2">
                      {previewLabel && (
                        <div className="text-[11px] text-indigo-300">
                          Reproduciendo preview: <span className="font-mono">{previewLabel}</span>
                        </div>
                      )}
                      <audio
                        key={previewUrl}
                        src={previewUrl}
                        controls
                        autoPlay
                        className="h-9 w-full"
                      />
                    </div>
                  )}
                </section>

                {/* Sección 5: Visuales y Subtítulos */}
                <section className="space-y-3 border-t border-zinc-800/80 pt-3">
                  <h4 className="text-[11px] font-semibold uppercase tracking-wider text-indigo-300">
                    5. Visuales y Subtítulos
                  </h4>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Modo visual</label>
                      <select
                        value={draftConfig.visual.mode}
                        onChange={(e) => {
                          const mode = e.target.value as "scenes" | "atmosphere";
                          setDraftConfig({
                            ...draftConfig,
                            visual: {
                              ...draftConfig.visual,
                              mode,
                              image_provider:
                                mode === "scenes"
                                  ? draftConfig.visual.image_provider || "mock"
                                  : draftConfig.visual.image_provider,
                            },
                          });
                        }}
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
                      >
                        <option value="scenes">scenes (imágenes IA)</option>
                        <option value="atmosphere">atmosphere (loops)</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Resolución</label>
                      <input
                        type="text"
                        value={draftConfig.visual.resolution}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            visual: { ...draftConfig.visual, resolution: e.target.value },
                          })
                        }
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">FPS</label>
                      <input
                        type="number"
                        min={1}
                        max={120}
                        value={draftConfig.visual.fps}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            visual: { ...draftConfig.visual, fps: Number(e.target.value) || 30 },
                          })
                        }
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Proveedor imágenes</label>
                      <input
                        type="text"
                        value={draftConfig.visual.image_provider ?? ""}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            visual: {
                              ...draftConfig.visual,
                              image_provider: e.target.value.trim() ? e.target.value : null,
                            },
                          })
                        }
                        placeholder="mock / openai / local"
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                      />
                    </div>
                  </div>
                  <div className="space-y-2">
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      <div>
                        <label className="mb-1 block text-xs text-zinc-300">
                          Loop visual (`assets/loops/`)
                        </label>
                        <select
                          disabled={draftConfig.visual.mode !== "atmosphere"}
                          value={draftConfig.visual.loop_asset ?? ""}
                          onChange={(e) =>
                            setDraftConfig({
                              ...draftConfig,
                              visual: {
                                ...draftConfig.visual,
                                loop_asset: e.target.value ? e.target.value : null,
                              },
                            })
                          }
                          className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 disabled:cursor-not-allowed disabled:opacity-50"
                        >
                          <option value="">Automático / Aleatorio</option>
                          {(catalog?.loops ?? []).map((loop) => (
                            <option key={loop.filename} value={`assets/loops/${loop.filename}`}>
                              {loop.filename}
                            </option>
                          ))}
                          {draftConfig.visual.loop_asset && !selectedLoopItem && (
                            <option value={draftConfig.visual.loop_asset}>
                              {draftConfig.visual.loop_asset} (no encontrado en assets/loops/)
                            </option>
                          )}
                        </select>
                        {draftConfig.visual.mode !== "atmosphere" ? (
                          <p className="mt-1 text-[11px] text-zinc-500">
                            Solo aplica cuando Modo visual es <span className="font-mono">atmosphere (loops)</span>.
                          </p>
                        ) : (
                          <p className="mt-1 text-[11px] text-zinc-400">
                            Elegí un loop fijo para este canal o dejalo en Automático / Aleatorio.
                          </p>
                        )}
                        {findFieldError(channelIssues, "visual.loop_asset") && (
                          <p className="mt-1 text-[11px] text-rose-400">
                            {findFieldError(channelIssues, "visual.loop_asset")}
                          </p>
                        )}
                      </div>
                    </div>

                    {draftConfig.visual.mode === "atmosphere" && selectedLoopItem && (
                      <div className="flex flex-wrap items-center gap-3 rounded-md border border-zinc-800 bg-zinc-950/70 p-2.5">
                        {selectedLoopItem.media_type.startsWith("video/") ? (
                          <video
                            key={selectedLoopItem.url}
                            src={selectedLoopItem.url}
                            muted
                            loop
                            playsInline
                            controls
                            className="aspect-video max-h-36 w-full max-w-xs rounded border border-zinc-800 bg-black object-cover"
                          />
                        ) : (
                          <img
                            key={selectedLoopItem.url}
                            src={selectedLoopItem.url}
                            alt={selectedLoopItem.filename}
                            className="aspect-video max-h-36 w-full max-w-xs rounded border border-zinc-800 bg-black object-cover"
                          />
                        )}
                        <div className="min-w-0 space-y-1 text-[11px]">
                          <div className="truncate font-mono text-zinc-200">
                            {selectedLoopItem.filename}
                          </div>
                          <div className="font-mono text-zinc-500">
                            {selectedLoopItem.media_type} · {formatBytes(selectedLoopItem.size_bytes)}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center gap-4">
                    <label className="flex items-center gap-2 text-xs text-zinc-300">
                      <input
                        type="checkbox"
                        checked={draftConfig.visual.enable_subtitles}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            visual: { ...draftConfig.visual, enable_subtitles: e.target.checked },
                          })
                        }
                        className="accent-indigo-500"
                      />
                      Quemar subtítulos ASS
                    </label>
                    <input
                      type="text"
                      value={draftConfig.visual.subtitle_style ?? ""}
                      onChange={(e) =>
                        setDraftConfig({
                          ...draftConfig,
                          visual: {
                            ...draftConfig.visual,
                            subtitle_style: e.target.value.trim() ? e.target.value : null,
                          },
                        })
                      }
                      placeholder="clean_bottom"
                      className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1 font-mono text-xs text-zinc-100"
                    />
                  </div>
                </section>

                {/* Sección 6: Música ambiente y Audio */}
                <section className="space-y-3 border-t border-zinc-800/80 pt-3">
                  <h4 className="text-[11px] font-semibold uppercase tracking-wider text-indigo-300">
                    6. Música ambiente y Audio
                  </h4>
                  {(() => {
                    const activeRec = channels.find((c) => c.slug === selectedSlug);
                    const st = activeRec?.assets_status;
                    if (!st || (!st.gameplay_backgrounds_dir && !st.music_dir)) return null;
                    return (
                      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                        {st.gameplay_backgrounds_dir && (
                          <div
                            className={`rounded-lg border px-3 py-2 text-xs ${
                              st.gameplay_backgrounds_count > 0
                                ? "border-emerald-500/40 bg-emerald-950/30 text-emerald-200"
                                : "border-amber-500/40 bg-amber-950/30 text-amber-200"
                            }`}
                          >
                            <div className="font-semibold">
                              Fondos de gameplay ({st.gameplay_backgrounds_count})
                            </div>
                            <div className="mt-0.5 font-mono text-[11px] opacity-85">
                              {st.gameplay_backgrounds_dir}
                              {st.gameplay_backgrounds_count === 0
                                ? " — vacía (usando fallback oscuro)"
                                : " — listos para loop aleatorio"}
                            </div>
                          </div>
                        )}
                        {st.music_dir && (
                          <div
                            className={`rounded-lg border px-3 py-2 text-xs ${
                              st.music_dir_tracks_count > 0
                                ? "border-emerald-500/40 bg-emerald-950/30 text-emerald-200"
                                : "border-amber-500/40 bg-amber-950/30 text-amber-200"
                            }`}
                          >
                            <div className="font-semibold">
                              Música Lo-Fi del canal ({st.music_dir_tracks_count})
                            </div>
                            <div className="mt-0.5 font-mono text-[11px] opacity-85">
                              {st.music_dir}
                              {st.music_dir_tracks_count === 0
                                ? " — vacía (usando pista ambiente fallback)"
                                : " — pistas cargadas"}
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  })()}
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Pista ambiente</label>
                      <select
                        value={draftConfig.audio.ambient_track ?? ""}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            audio: {
                              ...draftConfig.audio,
                              ambient_track: e.target.value ? e.target.value : null,
                            },
                          })
                        }
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
                      >
                        <option value="">Sin música ambiente</option>
                        {(catalog?.music ?? []).map((m) => (
                          <option key={m.filename} value={`assets/music/${m.filename}`}>
                            {m.filename}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">
                        Volumen ambiente: <strong className="font-mono">{draftConfig.audio.ambient_db} dB</strong>
                      </label>
                      <input
                        type="range"
                        min={-40}
                        max={0}
                        step={1}
                        value={draftConfig.audio.ambient_db}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            audio: { ...draftConfig.audio, ambient_db: Number(e.target.value) },
                          })
                        }
                        className="w-full accent-indigo-500"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Target LUFS</label>
                      <input
                        type="number"
                        step={0.5}
                        min={-36}
                        max={0}
                        value={draftConfig.audio.target_lufs}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            audio: {
                              ...draftConfig.audio,
                              target_lufs: Number(e.target.value) || -16,
                            },
                          })
                        }
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                      />
                    </div>
                  </div>
                  {selectedMusicUrl && (
                    <audio key={selectedMusicUrl} src={selectedMusicUrl} controls className="h-9 w-full" />
                  )}
                </section>

                {/* Sección 7: Empaquetado y Miniatura */}
                <section className="space-y-3 border-t border-zinc-800/80 pt-3">
                  <h4 className="text-[11px] font-semibold uppercase tracking-wider text-indigo-300">
                    7. Plantilla de miniatura y Metadatos YouTube
                  </h4>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Plantilla miniatura</label>
                      <input
                        type="text"
                        list="admin-thumb-templates"
                        value={draftConfig.packaging.thumbnail_template}
                        onChange={(e) =>
                          setDraftConfig({
                            ...draftConfig,
                            packaging: {
                              ...draftConfig.packaging,
                              thumbnail_template: e.target.value,
                            },
                          })
                        }
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                      />
                      <datalist id="admin-thumb-templates">
                        {(catalog?.thumbnail_templates ?? []).map((tpl) => (
                          <option
                            key={tpl.id}
                            value={`templates/thumbnails/${tpl.filename}`}
                          >
                            {tpl.label}
                          </option>
                        ))}
                      </datalist>
                    </div>

                    <div>
                      <label className="mb-1 block text-xs text-zinc-300">Colores de marca</label>
                      <div className="flex flex-wrap items-center gap-2">
                        {draftConfig.packaging.brand_colors.map((hex, idx) => (
                          <label
                            key={idx}
                            className="flex items-center gap-1.5 rounded border border-zinc-700 bg-zinc-950 px-2 py-1"
                          >
                            <input
                              type="color"
                              value={/^#[0-9A-Fa-f]{6}$/.test(hex) ? hex : "#F59E0B"}
                              onChange={(e) => {
                                const next = [...draftConfig.packaging.brand_colors];
                                next[idx] = e.target.value.toUpperCase();
                                setDraftConfig({
                                  ...draftConfig,
                                  packaging: { ...draftConfig.packaging, brand_colors: next },
                                });
                              }}
                              className="h-5 w-5 cursor-pointer bg-transparent"
                            />
                            <span className="font-mono text-[11px] text-zinc-300">{hex}</span>
                          </label>
                        ))}
                      </div>
                    </div>
                  </div>

                  <div>
                    <label className="mb-1 block text-xs text-zinc-300">
                      Tags por defecto (separados por coma)
                    </label>
                    <input
                      type="text"
                      value={tagsText}
                      onChange={(e) => setTagsText(e.target.value)}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100"
                    />
                  </div>
                </section>

                {/* Acordeón opcional: Ver YAML resultante */}
                <div className="border-t border-zinc-800/80 pt-3">
                  <button
                    type="button"
                    onClick={() => setShowYamlPreview((v) => !v)}
                    className="text-xs font-medium text-zinc-400 hover:text-zinc-200"
                  >
                    {showYamlPreview ? "▾ Ocultar YAML resultante" : "▸ Ver YAML resultante (solo lectura)"}
                  </button>
                  {showYamlPreview && (
                    <pre className="mt-2 max-h-72 overflow-auto rounded border border-zinc-800 bg-zinc-950 p-3 font-mono text-[11px] text-zinc-300">
                      {yamlPreviewText}
                    </pre>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* ================================================================= */}
      {/* SUB-PESTAÑA 2: PROMPTS                                            */}
      {/* ================================================================= */}
      {subTab === "prompts" && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Lista de prompts */}
          <div className="space-y-2 lg:col-span-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              Plantillas (`prompts/*.md`)
            </h3>
            {promptsLoading && prompts.length === 0 ? (
              <div className="rounded-lg border border-zinc-800 bg-zinc-900/40 p-4 text-xs text-zinc-400">
                Cargando prompts...
              </div>
            ) : (
              prompts.map((item) => (
                <button
                  key={item.path}
                  type="button"
                  onClick={() => void handleSelectPrompt(item.path)}
                  className={`flex w-full items-center justify-between rounded-lg border px-3 py-2.5 text-left transition-colors ${
                    selectedPromptPath === item.path
                      ? "border-indigo-500/60 bg-indigo-500/10 text-zinc-100"
                      : "border-zinc-800 bg-zinc-900/60 text-zinc-300 hover:border-zinc-700"
                  }`}
                >
                  <div className="min-w-0">
                    <div className="truncate font-mono text-xs font-medium">{item.path}</div>
                    <div className="text-[10px] text-zinc-500">{formatBytes(item.size_bytes)}</div>
                  </div>
                </button>
              ))
            )}
          </div>

          {/* Editor de prompt */}
          <div className="space-y-3 lg:col-span-8">
            {promptError && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-200">
                {promptError}
              </div>
            )}
            {promptMsg && (
              <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
                {promptMsg}
              </div>
            )}

            {promptDetail && (
              <div className="space-y-3 rounded-lg border border-zinc-800 bg-zinc-900/60 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="font-mono text-sm font-semibold text-zinc-100">
                      prompts/{promptDetail.path}
                    </h3>
                    <p className="text-[11px] text-zinc-400">
                      {promptDraft.split("\n").length} líneas · {promptDraft.length} caracteres
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={!promptDirty || promptSaving}
                      onClick={() => setPromptDraft(promptDetail.content)}
                      className="rounded border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-700 disabled:opacity-40"
                    >
                      Descartar cambios
                    </button>
                    <button
                      type="button"
                      disabled={!promptDirty || promptSaving}
                      onClick={() => void handleSavePrompt()}
                      className="rounded bg-emerald-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
                    >
                      {promptSaving ? "Guardando..." : "Guardar"}
                    </button>
                  </div>
                </div>

                {/* Chips de variables detectadas */}
                <div className="space-y-1.5">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-[11px] text-zinc-400">Variables detectadas:</span>
                    {promptVarsNow.length === 0 ? (
                      <span className="text-[11px] text-zinc-500">ninguna</span>
                    ) : (
                      promptVarsNow.map((v) => (
                        <span
                          key={v}
                          className="rounded border border-indigo-500/40 bg-indigo-500/15 px-2 py-0.5 font-mono text-[11px] text-indigo-200"
                        >
                          {`{{${v}}}`}
                        </span>
                      ))
                    )}
                  </div>
                  {missingOriginalVars.length > 0 && (
                    <div className="rounded border border-amber-500/40 bg-amber-500/10 px-3 py-1.5 text-xs text-amber-200">
                      Atención: se eliminaron variables presentes en el prompt original:{" "}
                      <span className="font-mono font-semibold">
                        {missingOriginalVars.map((v) => `{{${v}}}`).join(", ")}
                      </span>
                    </div>
                  )}
                </div>

                <textarea
                  rows={20}
                  value={promptDraft}
                  onChange={(e) => setPromptDraft(e.target.value)}
                  spellCheck={false}
                  className="w-full rounded border border-zinc-700 bg-zinc-950 p-3 font-mono text-xs leading-relaxed text-zinc-100 focus:border-indigo-500 focus:outline-none"
                />
              </div>
            )}
          </div>
        </div>
      )}

      {/* ================================================================= */}
      {/* SUB-PESTAÑA 3: ASSETS (MÚSICA Y LOOPS)                            */}
      {/* ================================================================= */}
      {subTab === "assets" && (
        <div className="space-y-6">
          {assetError && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-200">
              {assetError}
            </div>
          )}
          {assetMsg && (
            <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
              {assetMsg}
            </div>
          )}

          {/* Galería de Música */}
          <section className="space-y-3 rounded-lg border border-zinc-800 bg-zinc-900/60 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-zinc-100">
                  Música ambiente (`assets/music/`)
                </h3>
                <p className="text-[11px] text-zinc-400">
                  MP3, WAV, OGG o M4A (máx. 30 MB).
                </p>
              </div>
              <div>
                <input
                  ref={musicInputRef}
                  type="file"
                  accept=".mp3,.wav,.ogg,.m4a"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) void handleUploadMusic(file);
                    e.target.value = "";
                  }}
                />
                <button
                  type="button"
                  disabled={uploadingMusic}
                  onClick={() => musicInputRef.current?.click()}
                  className="rounded bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                >
                  {uploadingMusic ? "Subiendo..." : "+ Subir audio"}
                </button>
              </div>
            </div>

            {(catalog?.music ?? []).length === 0 ? (
              <p className="text-xs text-zinc-500">No hay pistas en `assets/music/`.</p>
            ) : (
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {(catalog?.music ?? []).map((item) => (
                  <div
                    key={item.filename}
                    className="rounded border border-zinc-800 bg-zinc-950/70 p-3 space-y-2"
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className="truncate font-mono text-zinc-200">{item.filename}</span>
                      <span className="shrink-0 font-mono text-[10px] text-zinc-500">
                        {formatBytes(item.size_bytes)}
                      </span>
                    </div>
                    <audio src={item.url} controls preload="none" className="h-8 w-full" />
                  </div>
                ))}
              </div>
            )}
          </section>

          {/* Galería de Loops */}
          <section className="space-y-3 rounded-lg border border-zinc-800 bg-zinc-900/60 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-zinc-100">
                  Loops visuales (`assets/loops/`)
                </h3>
                <p className="text-[11px] text-zinc-400">
                  MP4, WebM, MOV, PNG o JPG (máx. 100 MB).
                </p>
              </div>
              <div>
                <input
                  ref={loopInputRef}
                  type="file"
                  accept=".mp4,.webm,.mov,.png,.jpg,.jpeg"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) void handleUploadLoop(file);
                    e.target.value = "";
                  }}
                />
                <button
                  type="button"
                  disabled={uploadingLoop}
                  onClick={() => loopInputRef.current?.click()}
                  className="rounded bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                >
                  {uploadingLoop ? "Subiendo..." : "+ Subir loop"}
                </button>
              </div>
            </div>

            {(catalog?.loops ?? []).length === 0 ? (
              <p className="text-xs text-zinc-500">No hay loops en `assets/loops/`.</p>
            ) : (
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {(catalog?.loops ?? []).map((item) => {
                  const isVideo = item.media_type.startsWith("video/");
                  return (
                    <div
                      key={item.filename}
                      className="overflow-hidden rounded border border-zinc-800 bg-zinc-950/70"
                    >
                      {isVideo ? (
                        <video
                          src={item.url}
                          muted
                          loop
                          playsInline
                          controls
                          onMouseEnter={(e) => void e.currentTarget.play().catch(() => undefined)}
                          onMouseLeave={(e) => e.currentTarget.pause()}
                          className="aspect-video w-full bg-black object-cover"
                        />
                      ) : (
                        <img
                          src={item.url}
                          alt={item.filename}
                          className="aspect-video w-full object-cover"
                        />
                      )}
                      <div className="flex items-center justify-between px-2.5 py-2 text-[11px]">
                        <span className="truncate font-mono text-zinc-200">{item.filename}</span>
                        <span className="shrink-0 font-mono text-zinc-500">
                          {formatBytes(item.size_bytes)}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
