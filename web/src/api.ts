import type {
  BackgroundTask,
  BatchQueueItemSpec,
  BatchTemplateItem,
  BatchUploadPayload,
  BatchUploadResponse,
  BulkDeleteJobsResponse,
  CatalogLoopItem,
  CatalogMusicItem,
  ChannelConfig,
  ChannelRecord,
  ChannelsAuthStatusResponse,
  CleanAllIntermediatesResponse,
  CleanIntermediatesResponse,
  CreateJobPayload,
  CreateJobResponse,
  CuratedTTSVoice,
  DeleteJobResponse,
  DisconnectChannelAuthResponse,
  ExperimentsResponse,
  JobDetailResponse,
  JobListItem,
  JobScriptResponse,
  JobsOverviewResponse,
  MetadataDocument,
  MetadataPatchPayload,
  PromptDetailResponse,
  PromptListItem,
  PruneOrphansResponse,
  QueueSnapshotResponse,
  RedditSearchResponse,
  RegenerateSceneImagePayload,
  RegenerateSceneImageResponse,
  RerenderJobResponse,
  RunBatchPayload,
  RunBatchResponse,
  SceneMediaItem,
  ScenesMediaResponse,
  ScriptPatchPayload,
  ScriptPatchResponse,
  StartChannelAuthResponse,
  StudioCatalogResponse,
  TTSPreviewResponse,
  TTSVoicesResponse,
  ThumbnailGenerateBgResponse,
  ThumbnailPickResponse,
  ThumbnailRenderPayload,
  ThumbnailRenderResponse,
  ThumbnailSelectPayload,
  ThumbnailSelectResponse,
  UploadsStatusResponse,
  ValidationIssue,
} from "./types";

export class ApiRequestError extends Error {
  status: number;
  validationIssues: ValidationIssue[];

  constructor(message: string, status: number, validationIssues: ValidationIssue[] = []) {
    super(message);
    this.name = "ApiRequestError";
    this.status = status;
    this.validationIssues = validationIssues;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    let issues: ValidationIssue[] = [];
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (Array.isArray(body.detail)) {
        issues = body.detail as ValidationIssue[];
        detail = issues
          .map((item) => {
            const path = Array.isArray(item.loc) ? item.loc.join(".") : "";
            return path ? `${path}: ${item.msg}` : item.msg;
          })
          .join(" | ");
      } else if (body.detail !== undefined) {
        detail = JSON.stringify(body.detail);
      }
    } catch {
      // ignore non-JSON body
    }
    throw new ApiRequestError(detail, response.status, issues);
  }

  return (await response.json()) as T;
}

export async function fetchJobs(): Promise<JobListItem[]> {
  const data = await requestJson<{ jobs: JobListItem[] }>("/api/jobs");
  return data.jobs;
}

export async function fetchJobsOverview(): Promise<JobsOverviewResponse> {
  return requestJson<JobsOverviewResponse>("/api/jobs");
}

export async function pruneOrphanJobs(): Promise<PruneOrphansResponse> {
  return requestJson<PruneOrphansResponse>("/api/jobs/prune-orphans", {
    method: "POST",
  });
}

export async function cleanJobIntermediates(
  jobId: string,
  options?: { include_final_video?: boolean },
): Promise<CleanIntermediatesResponse> {
  return requestJson<CleanIntermediatesResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/clean-intermediates`,
    {
      method: "POST",
      body: JSON.stringify({
        include_final_video: Boolean(options?.include_final_video),
      }),
    },
  );
}

export async function cleanAllJobIntermediates(options?: {
  include_final_video?: boolean;
}): Promise<CleanAllIntermediatesResponse> {
  return requestJson<CleanAllIntermediatesResponse>("/api/jobs/clean-all-intermediates", {
    method: "POST",
    body: JSON.stringify({
      include_final_video: Boolean(options?.include_final_video),
    }),
  });
}

export async function deleteJob(jobId: string): Promise<DeleteJobResponse> {
  return requestJson<DeleteJobResponse>(`/api/jobs/${encodeURIComponent(jobId)}`, {
    method: "DELETE",
  });
}

export async function bulkDeleteJobs(jobIds: string[]): Promise<BulkDeleteJobsResponse> {
  return requestJson<BulkDeleteJobsResponse>("/api/jobs/bulk-delete", {
    method: "POST",
    body: JSON.stringify({ job_ids: jobIds }),
  });
}

export async function fetchJobDetail(jobId: string): Promise<JobDetailResponse> {
  return requestJson<JobDetailResponse>(`/api/jobs/${encodeURIComponent(jobId)}`);
}

export async function fetchJobTask(jobId: string): Promise<BackgroundTask | null> {
  const data = await requestJson<{ task: BackgroundTask | null }>(
    `/api/jobs/${encodeURIComponent(jobId)}/task`,
  );
  return data.task;
}

export async function patchJobMetadata(
  jobId: string,
  payload: MetadataPatchPayload,
): Promise<MetadataDocument> {
  const data = await requestJson<{ metadata: MetadataDocument }>(
    `/api/jobs/${encodeURIComponent(jobId)}/metadata`,
    {
      method: "PATCH",
      body: JSON.stringify(payload),
    },
  );
  return data.metadata;
}

export async function rerunJobStage(
  jobId: string,
  stage: "audio" | "video" | "package",
): Promise<BackgroundTask> {
  const data = await requestJson<{ task: BackgroundTask }>(
    `/api/jobs/${encodeURIComponent(jobId)}/rerun/${stage}`,
    { method: "POST" },
  );
  return data.task;
}

export async function uploadJobToYouTube(
  jobId: string,
  titleIndex?: number,
): Promise<BackgroundTask> {
  const data = await requestJson<{ task: BackgroundTask }>(
    `/api/jobs/${encodeURIComponent(jobId)}/upload`,
    {
      method: "POST",
      body: JSON.stringify(titleIndex !== undefined ? { title_index: titleIndex } : {}),
    },
  );
  return data.task;
}

export async function fetchExperiments(): Promise<ExperimentsResponse> {
  return requestJson<ExperimentsResponse>("/api/experiments");
}

export async function fetchCatalog(): Promise<StudioCatalogResponse> {
  return requestJson<StudioCatalogResponse>("/api/catalog");
}

export async function createJob(payload: CreateJobPayload): Promise<CreateJobResponse> {
  return requestJson<CreateJobResponse>("/api/jobs/create", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function searchRedditPostsApi(params: {
  subreddit: string;
  sort?: "hot" | "top" | "new";
  time_filter?: "day" | "week" | "month" | "year" | "all";
  limit?: number;
  min_words?: number;
}): Promise<RedditSearchResponse> {
  const qs = new URLSearchParams();
  qs.set("subreddit", params.subreddit);
  if (params.sort) qs.set("sort", params.sort);
  if (params.time_filter) qs.set("time_filter", params.time_filter);
  if (params.limit !== undefined) qs.set("limit", String(params.limit));
  if (params.min_words !== undefined) qs.set("min_words", String(params.min_words));
  return requestJson<RedditSearchResponse>(`/api/sources/reddit/search?${qs.toString()}`);
}

export async function fetchTtsVoices(params?: {
  provider?: string;
  language?: string;
}): Promise<CuratedTTSVoice[]> {
  const qs = new URLSearchParams();
  if (params?.provider) qs.set("provider", params.provider);
  if (params?.language) qs.set("language", params.language);
  const query = qs.toString();
  const data = await requestJson<TTSVoicesResponse>(
    query ? `/api/tts/voices?${query}` : "/api/tts/voices",
  );
  return data.voices;
}

export async function requestTtsPreview(payload: {
  provider: string;
  voice: string;
  language: string;
  speed?: number;
  text?: string;
}): Promise<TTSPreviewResponse> {
  return requestJson<TTSPreviewResponse>("/api/tts/preview", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function fetchQueueStatus(): Promise<QueueSnapshotResponse> {
  return requestJson<QueueSnapshotResponse>("/api/queue");
}

export async function pauseQueue(): Promise<QueueSnapshotResponse> {
  return requestJson<QueueSnapshotResponse>("/api/queue/pause", { method: "POST" });
}

export async function resumeQueue(): Promise<QueueSnapshotResponse> {
  return requestJson<QueueSnapshotResponse>("/api/queue/resume", { method: "POST" });
}

export async function cancelQueueJob(jobId: string): Promise<{
  job_id: string;
  cancelled: boolean;
  was_state: string | null;
}> {
  return requestJson(`/api/queue/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
}

export async function approveJobScript(jobId: string): Promise<{
  job_id: string;
  status: string;
  from_stage: string;
}> {
  return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/approve-script`, {
    method: "POST",
  });
}

export async function retryJob(jobId: string): Promise<{
  job_id: string;
  status: string;
  from_stage: string;
}> {
  return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/retry`, {
    method: "POST",
  });
}

export async function fetchJobStageLog(
  jobId: string,
  stage: string,
): Promise<{
  job_id: string;
  stage: string;
  content: string;
  line_count: number;
}> {
  return requestJson(
    `/api/jobs/${encodeURIComponent(jobId)}/logs/${encodeURIComponent(stage)}`,
  );
}

// ---------------------------------------------------------------------------
// Fase C — Thumbnail Studio Interactivo
// ---------------------------------------------------------------------------

export async function fetchJobScenesMedia(jobId: string): Promise<ScenesMediaResponse> {
  return requestJson<ScenesMediaResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/scenes-media`,
  );
}

export async function uploadThumbnailBackground(
  jobId: string,
  file: File,
): Promise<SceneMediaItem> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(
    `/api/jobs/${encodeURIComponent(jobId)}/thumbnail/upload-bg`,
    {
      method: "POST",
      body: formData,
    },
  );

  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (body.detail !== undefined) {
        detail = JSON.stringify(body.detail);
      }
    } catch {
      // ignore non-JSON body
    }
    throw new ApiRequestError(detail, response.status);
  }

  return (await response.json()) as SceneMediaItem;
}

export async function generateThumbnailBackground(
  jobId: string,
  payload: { prompt: string; style?: string },
): Promise<ThumbnailGenerateBgResponse> {
  return requestJson<ThumbnailGenerateBgResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/thumbnail/generate-bg`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
  );
}

export async function renderThumbnailVariants(
  jobId: string,
  payload: ThumbnailRenderPayload,
): Promise<ThumbnailRenderResponse> {
  return requestJson<ThumbnailRenderResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/thumbnail/render`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
  );
}

export async function selectOfficialThumbnail(
  jobId: string,
  payload: ThumbnailSelectPayload,
): Promise<ThumbnailSelectResponse> {
  return requestJson<ThumbnailSelectResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/thumbnail/select`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
  );
}

// ---------------------------------------------------------------------------
// Fase D — Inspector del Job (Guión, Escenas, Regeneración Puntual y Re-render)
// ---------------------------------------------------------------------------

export async function fetchJobScript(jobId: string): Promise<JobScriptResponse> {
  return requestJson<JobScriptResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/script`,
  );
}

export async function patchJobScript(
  jobId: string,
  payload: ScriptPatchPayload,
): Promise<ScriptPatchResponse> {
  return requestJson<ScriptPatchResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/script`,
    {
      method: "PATCH",
      body: JSON.stringify(payload),
    },
  );
}

export async function regenerateSceneImage(
  jobId: string,
  sceneId: number,
  payload?: RegenerateSceneImagePayload,
): Promise<RegenerateSceneImageResponse> {
  return requestJson<RegenerateSceneImageResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/scenes/${sceneId}/regenerate-image`,
    {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    },
  );
}

export async function rerenderJob(
  jobId: string,
  fromStage: "audio" | "video" | "package",
  ignoreStaleCheckpoint = false,
): Promise<RerenderJobResponse> {
  return requestJson<RerenderJobResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/rerender`,
    {
      method: "POST",
      body: JSON.stringify({
        from_stage: fromStage,
        ignore_stale_checkpoint: ignoreStaleCheckpoint,
      }),
    },
  );
}

// ---------------------------------------------------------------------------
// Fase E — Canales, Prompts, Assets y Armador Visual de Batch
// ---------------------------------------------------------------------------

export async function fetchChannels(): Promise<ChannelRecord[]> {
  const data = await requestJson<{ channels: ChannelRecord[] }>("/api/channels");
  return data.channels;
}

export async function createChannel(
  slug: string,
  config: ChannelConfig,
): Promise<ChannelRecord> {
  return requestJson<ChannelRecord>("/api/channels", {
    method: "POST",
    body: JSON.stringify({ slug, config }),
  });
}

export async function updateChannel(
  slug: string,
  config: ChannelConfig,
): Promise<ChannelRecord> {
  return requestJson<ChannelRecord>(`/api/channels/${encodeURIComponent(slug)}`, {
    method: "PUT",
    body: JSON.stringify({ config }),
  });
}

export async function cloneChannel(
  slug: string,
  newSlug: string,
  newName?: string,
): Promise<ChannelRecord> {
  return requestJson<ChannelRecord>(
    `/api/channels/${encodeURIComponent(slug)}/clone`,
    {
      method: "POST",
      body: JSON.stringify({ new_slug: newSlug, new_name: newName }),
    },
  );
}

export async function deleteChannel(slug: string): Promise<{ deleted: boolean; slug: string }> {
  return requestJson(`/api/channels/${encodeURIComponent(slug)}`, {
    method: "DELETE",
  });
}

export async function fetchPrompts(): Promise<PromptListItem[]> {
  const data = await requestJson<{ prompts: PromptListItem[] }>("/api/prompts");
  return data.prompts;
}

export async function fetchPromptDetail(promptPath: string): Promise<PromptDetailResponse> {
  const encoded = promptPath
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
  return requestJson<PromptDetailResponse>(`/api/prompts/${encoded}`);
}

export async function updatePrompt(
  promptPath: string,
  content: string,
): Promise<PromptDetailResponse> {
  const encoded = promptPath
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
  return requestJson<PromptDetailResponse>(`/api/prompts/${encoded}`, {
    method: "PUT",
    body: JSON.stringify({ content }),
  });
}

async function uploadAssetFile<T>(url: string, file: File): Promise<T> {
  const formData = new FormData();
  formData.append("file", file);
  const response = await fetch(url, { method: "POST", body: formData });
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
      else if (body.detail !== undefined) detail = JSON.stringify(body.detail);
    } catch {
      // ignore
    }
    throw new ApiRequestError(detail, response.status);
  }
  return (await response.json()) as T;
}

export async function uploadMusicAsset(file: File): Promise<CatalogMusicItem> {
  return uploadAssetFile<CatalogMusicItem>("/api/assets/music/upload", file);
}

export async function uploadLoopAsset(file: File): Promise<CatalogLoopItem> {
  return uploadAssetFile<CatalogLoopItem>("/api/assets/loops/upload", file);
}

export async function fetchBatches(): Promise<BatchTemplateItem[]> {
  const data = await requestJson<{ batches: BatchTemplateItem[] }>("/api/batches");
  return data.batches;
}

export async function saveBatchTemplate(
  name: string,
  items: BatchQueueItemSpec[],
): Promise<BatchTemplateItem> {
  return requestJson<BatchTemplateItem>("/api/batches/save", {
    method: "POST",
    body: JSON.stringify({ name, batch: { items } }),
  });
}

export async function runBatch(payload: RunBatchPayload): Promise<RunBatchResponse> {
  return requestJson<RunBatchResponse>("/api/batches/run", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

// ---------------------------------------------------------------------------
// Studio v2 — Pick 1-Clic, OAuth Multi-Canal y Subidas Concurrentes en Lote
// ---------------------------------------------------------------------------

export async function pickThumbnailVariant(
  jobId: string,
  variantIndex: 0 | 1 | 2,
): Promise<ThumbnailPickResponse> {
  return requestJson<ThumbnailPickResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/thumbnail/pick`,
    {
      method: "POST",
      body: JSON.stringify({ variant_index: variantIndex }),
    },
  );
}

export async function fetchChannelsAuthStatus(): Promise<ChannelsAuthStatusResponse> {
  return requestJson<ChannelsAuthStatusResponse>("/api/channels/auth-status");
}

export async function startChannelOAuth(
  slug: string,
  options?: { force?: boolean },
): Promise<StartChannelAuthResponse> {
  const qs = options?.force ? "?force=true" : "";
  return requestJson<StartChannelAuthResponse>(
    `/api/channels/${encodeURIComponent(slug)}/auth/start${qs}`,
    { method: "POST" },
  );
}

export async function disconnectChannelOAuth(
  slug: string,
): Promise<DisconnectChannelAuthResponse> {
  return requestJson<DisconnectChannelAuthResponse>(
    `/api/channels/${encodeURIComponent(slug)}/auth`,
    { method: "DELETE" },
  );
}

export async function enqueueBatchUploads(
  payload: BatchUploadPayload,
): Promise<BatchUploadResponse> {
  return requestJson<BatchUploadResponse>("/api/uploads/batch", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function fetchUploadsStatus(): Promise<UploadsStatusResponse> {
  return requestJson<UploadsStatusResponse>("/api/uploads/status");
}

function parseContentDispositionFilename(header: string | null): string | null {
  if (!header) return null;
  const quoted = header.match(/filename="([^"]+)"/i);
  if (quoted && quoted[1]) return quoted[1];
  const plain = header.match(/filename=([^;\s]+)/i);
  if (plain && plain[1]) return plain[1].replace(/^["']|["']$/g, "");
  return null;
}

export async function downloadVideoPreview2m(jobId: string): Promise<void> {
  const url = `/api/jobs/${encodeURIComponent(jobId)}/preview-2m`;
  const response = await fetch(url, { method: "GET" });

  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string" && body.detail.trim()) {
        detail = body.detail;
      } else if (body.detail !== undefined) {
        detail = JSON.stringify(body.detail);
      }
    } catch {
      try {
        const text = await response.text();
        if (text.trim()) detail = text.trim();
      } catch {
        // ignore body read error
      }
    }
    throw new ApiRequestError(detail, response.status);
  }

  const blob = await response.blob();
  const filename =
    parseContentDispositionFilename(response.headers.get("Content-Disposition")) ??
    `${jobId}_2min.mp4`;
  const objectUrl = window.URL.createObjectURL(blob);
  try {
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
  } finally {
    window.setTimeout(() => window.URL.revokeObjectURL(objectUrl), 1000);
  }
}
