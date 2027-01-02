export type StageState = "done" | "running" | "failed" | "pending";

export interface StageStatusMap {
  script: StageState;
  audio: StageState;
  video: StageState;
  packaging: StageState;
  uploaded: StageState;
}

export interface BackgroundTask {
  task_id: string;
  job_id: string;
  action: "audio" | "video" | "package" | "upload" | string;
  status: "running" | "completed" | "failed";
  started_at: string;
  finished_at: string | null;
  error: string | null;
}

export interface JobThumbnailVariant {
  index: number;
  label: string;
  path: string;
  url: string;
  hook_text: string;
  template_id: string;
  accent_color: string;
}

export interface JobListItem {
  job_id: string;
  channel_id: string;
  title: string | null;
  title_options?: string[];
  selected_title_index?: number;
  status: string;
  current_stage: string | null;
  test_mode: boolean;
  duration_sec: number | null;
  estimated_cost_usd: number;
  disk_usage_bytes?: number;
  cleanable_bytes?: number;
  created_at: string;
  updated_at: string;
  error_message: string | null;
  youtube_video_id: string | null;
  thumbnail_url: string | null;
  thumbnail_version?: number | null;
  thumbnail_hook?: string | null;
  thumbnail_variants?: JobThumbnailVariant[];
  selected_thumbnail_index?: number;
  video_url?: string | null;
  stages: StageStatusMap;
  active_task: BackgroundTask | null;
}

export interface PruneOrphansResponse {
  pruned_count: number;
  pruned_job_ids: string[];
  skipped_running_count: number;
}

export interface DeleteJobResponse {
  deleted: boolean;
  job_id: string;
  removed_dir: boolean;
}

export interface BulkDeleteJobsResponse {
  deleted_count: number;
  deleted_job_ids: string[];
  skipped_running: string[];
  not_found: string[];
}

export interface JobsOverviewResponse {
  jobs: JobListItem[];
  total_runs_bytes: number;
  total_cleanable_bytes: number;
}

export interface CleanIntermediatesResponse {
  job_id: string;
  freed_bytes: number;
  remaining_bytes: number;
  removed_items: string[];
  include_final_video: boolean;
}

export interface CleanAllIntermediatesResponse {
  cleaned_jobs_count: number;
  skipped_running_count: number;
  freed_bytes: number;
  total_runs_bytes: number;
  include_final_video: boolean;
  jobs: Array<{
    job_id: string;
    freed_bytes: number;
    remaining_bytes: number;
    removed_items: string[];
  }>;
}

export interface Chapter {
  start_sec: number;
  title: string;
}

export interface ThumbnailParams {
  template_id: string;
  subtitle_badge: string;
  accent_color: string;
  background_path: string;
}

export interface ThumbnailVariantMeta {
  index: number;
  label: string;
  path: string;
  hook_text: string;
  template_id: string;
  accent_color: string;
  background_path?: string | null;
}

export interface MetadataDocument {
  title_options: string[];
  selected_title_index: number;
  description: string;
  chapters: Chapter[];
  tags: string[];
  thumbnail_eyebrow?: string | null;
  thumbnail_hook: string | null;
  thumbnail_hooks?: string[];
  thumbnail_anchor_entities?: string[];
  thumbnail_bg_prompt?: string | null;
  thumbnail_path: string;
  thumbnail_params?: ThumbnailParams | null;
  thumbnail_variants?: ThumbnailVariantMeta[];
  selected_thumbnail_index?: number;
  youtube_video_id: string | null;
}

export interface FactSheetEntity {
  name: string;
  type: "person" | "place" | "ship" | "object" | "event" | "organization" | string;
  verified_role_or_detail: string;
}

export interface FactSheetDate {
  date: string;
  event: string;
}

export interface FactSheet {
  entities: FactSheetEntity[];
  key_dates: FactSheetDate[];
  confirmed_facts: string[];
  disputed_or_unknown: string[];
}

export interface BlueprintBlock {
  block_index: number;
  title: string;
  target_words: number;
  purpose: string;
  beats: string[];
  do_not_reveal_yet: string[];
}

export interface ScriptBlueprint {
  working_topic: string;
  era_and_setting: string;
  core_angle: string;
  tone_profile: "calm_sleep" | "investigative_documentary" | string;
  fact_sheet: FactSheet;
  visual_anchors: string[];
  blocks: BlueprintBlock[];
}

export interface ScriptQAIssue {
  block_index: number;
  type:
    | "continuity_reset"
    | "prop_contradiction"
    | "fact_hallucination"
    | "tone_mismatch"
    | "ai_cliche"
    | string;
  quote: string;
  fix_instruction: string;
}

export interface ScriptQAReport {
  pass: boolean;
  severity: "none" | "minor" | "blocker" | string;
  issues: ScriptQAIssue[];
  blocks_to_regenerate: number[];
}

export interface ScriptScene {
  scene_id: number;
  chapter_title: string | null;
  narration_text: string;
  visual_prompt: string;
  mood: string;
  pause_after_ms: number;
}

export interface ScriptDocument {
  job_id: string;
  channel_id: string;
  title: string;
  language: string;
  target_duration_sec: number;
  scenes: ScriptScene[];
}

export interface AudioManifest {
  voice_clean_path: string;
  master_audio_path: string;
  duration_sec: number;
  lufs_measured: number;
  scene_timings: Array<{
    scene_id: number;
    start_ms: number;
    end_ms: number;
  }>;
}

export interface VideoManifest {
  output_path: string;
  resolution: string;
  fps: number;
  duration_sec: number;
  encoder_used: string;
  visual_mode: "scenes" | "atmosphere";
}

export interface JobErrorDetail {
  stage: string | null;
  exit_code: number | null;
  summary: string;
  log_file: string | null;
  timestamp?: string | null;
  available_stage_logs: string[];
}

export interface JobDetailResponse {
  job: JobListItem;
  script: ScriptDocument | null;
  blueprint: ScriptBlueprint | null;
  script_qa: ScriptQAReport | null;
  audio_manifest: AudioManifest | null;
  video_manifest: VideoManifest | null;
  metadata: MetadataDocument | null;
  error_log: string | null;
  error_detail?: JobErrorDetail | null;
  media: {
    video_url: string | null;
    audio_url: string | null;
    thumbnail_url: string | null;
  };
  active_task: BackgroundTask | null;
}

export interface MetadataPatchPayload {
  selected_title_index?: number;
  selected_title?: string;
  title_options?: string[];
  description?: string;
  tags?: string[];
  chapters?: Chapter[];
  thumbnail_eyebrow?: string | null;
  thumbnail_hook?: string | null;
}

export interface ExperimentGroup {
  label: string;
  video_count: number;
  total_views: number;
  avg_ctr_pct: number;
  avg_retention_30s_pct: number;
  avg_view_percentage: number;
  avg_view_duration_sec: number;
}

export interface ExperimentsResponse {
  total_videos: number;
  by_channel: ExperimentGroup[];
  by_voice: ExperimentGroup[];
  by_thumbnail_template: ExperimentGroup[];
  by_visual_mode: ExperimentGroup[];
  by_combination: ExperimentGroup[];
}

// ---------------------------------------------------------------------------
// Fase B — Studio Catalog, Creator, Reddit Search, TTS Preview, Queue & SSE
// ---------------------------------------------------------------------------

export interface ChannelConfig {
  channel_id: string;
  name: string;
  channel_mode?: string;
  language: string;
  niche: string;
  source: {
    type: "reddit" | "original";
    subreddits: string[];
    min_score: number;
    min_words: number;
    max_age_days: number | null;
  };
  script?: {
    target_duration_sec: number | null;
    min_words: number | null;
    max_words: number | null;
    min_scenes: number | null;
    max_scenes: number | null;
  };
  llm: {
    provider: string;
    model: string | null;
    temperature: number;
    max_tokens: number | null;
  };
  tts: {
    provider: "edge" | "kokoro" | "elevenlabs" | "openai";
    voice: string;
    speed: number;
    voice_pool?: string[];
    voice_rotation?: "fixed" | "round_robin" | "random";
  };
  audio: {
    ambient_track: string | null;
    ambient_db: number;
    target_lufs: number;
    music_dir?: string | null;
  };
  visual: {
    mode: "scenes" | "atmosphere";
    resolution: string;
    fps: number;
    enable_subtitles: boolean;
    subtitle_style: string | null;
    image_provider: string | null;
    loop_asset?: string | null;
    gameplay_backgrounds_dir?: string | null;
  };
  packaging: {
    thumbnail_template: string;
    brand_colors: string[];
    default_tags: string[];
  };
}

export interface CatalogChannelItem {
  slug: string;
  filename: string;
  config: ChannelConfig;
}

export interface CatalogThumbnailTemplate {
  id: string;
  filename: string;
  label: string;
}

export interface CatalogMusicItem {
  filename: string;
  size_bytes: number;
  url: string;
}

export interface CatalogLoopItem {
  filename: string;
  size_bytes: number;
  media_type: string;
  url: string;
}

export interface CatalogTTSVoice {
  id: string;
  label: string;
  provider?: string;
  language?: string;
  accent?: string;
  gender: string;
  style: string;
}

export interface CuratedTTSVoice {
  id: string;
  label: string;
  provider: string;
  language: string;
  accent: string;
  gender: string;
  style: string;
}

export interface TTSVoicesResponse {
  voices: CuratedTTSVoice[];
  count: number;
}

export interface CatalogTTSProvider {
  label: string;
  local: boolean;
  available: boolean;
  voices: Record<string, CatalogTTSVoice[]>;
}

export interface StudioCatalogResponse {
  channels: CatalogChannelItem[];
  thumbnail_templates: CatalogThumbnailTemplate[];
  music: CatalogMusicItem[];
  loops: CatalogLoopItem[];
  prompts: Array<{ path: string; name: string; size_bytes: number }>;
  tts_providers: Record<string, CatalogTTSProvider>;
  visual_modes: Array<"scenes" | "atmosphere">;
  subtitle_styles?: string[];
}

export interface RedditPostItem {
  id: string;
  subreddit: string;
  title: string;
  author: string;
  score: number;
  word_count: number;
  created_utc: number | null;
  preview_text: string;
  selftext: string;
  url: string;
  already_used: boolean;
}

export interface RedditSearchResponse {
  subreddit: string;
  sort: "hot" | "top" | "new";
  time_filter: "day" | "week" | "month" | "year" | "all";
  posts: RedditPostItem[];
}

export interface TTSPreviewResponse {
  url: string;
  cached: boolean;
  content_type: string;
}

export interface CreateJobPayload {
  base_channel: string;
  source_mode: "original" | "reddit" | "channel_default";
  custom_topic?: string | null;
  custom_tone?: string | null;
  target_duration_minutes?: number | null;
  pinned_reddit_post_id?: string | null;
  pinned_reddit_post?: Record<string, unknown> | null;
  overrides: Record<string, unknown>;
  test_mode: boolean;
  pause_after_script: boolean;
}

export interface CreateJobResponse {
  job_id: string;
  status: string;
  config: Record<string, unknown>;
}

export interface WorkerJobSummary {
  job_id: string;
  channel_id: string;
  status: string;
  stage: string | null;
  lane?: string | null;
  priority?: number;
  progress_pct?: number;
  test_mode?: boolean;
  enqueued_at?: string;
  started_at?: string;
  finished_at?: string;
  updated_at?: string;
  pid?: number | null;
  error?: string | null;
}

export interface WorkerBatchSummary {
  batch_id: string;
  name: string | null;
  job_ids: string[];
  max_cost_usd: number | null;
  accumulated_cost_usd: number;
  completed_jobs: number;
  failed_jobs: number;
  stopped_by_budget: boolean;
  cancelled_due_to_budget: string[];
  round_robin?: boolean;
  warnings?: string[];
  created_at: string;
}

export interface WorkerLaneSnapshot {
  lane_id: string;
  label: string;
  slots?: number;
  status: "idle" | "busy" | "paused" | string;
  active_job: WorkerJobSummary | null;
  active_jobs?: WorkerJobSummary[];
  queued_count?: number;
}

export interface QueueSnapshotResponse {
  worker_status: "idle" | "busy" | "paused" | "stopped" | string;
  queue_paused: boolean;
  active_job: WorkerJobSummary | null;
  active_jobs?: WorkerJobSummary[];
  queued_jobs: WorkerJobSummary[];
  recent_jobs: WorkerJobSummary[];
  batches?: WorkerBatchSummary[];
  lanes?: WorkerLaneSnapshot[];
}

export interface WorkerLogEntry {
  job_id: string;
  lane?: string | null;
  stream: "stdout" | "stderr" | string;
  line: string;
  timestamp: string | null;
}

export interface ValidationIssue {
  loc: Array<string | number>;
  msg: string;
  type?: string;
}

// ---------------------------------------------------------------------------
// Fase C — Thumbnail Studio Interactivo
// ---------------------------------------------------------------------------

export interface SceneMediaItem {
  id: string;
  source: "scene" | "uploaded" | "generated";
  filename: string;
  relative_path: string;
  url: string;
  scene_index: number | null;
  visual_prompt: string | null;
}

export interface ScenesMediaResponse {
  job_id: string;
  items: SceneMediaItem[];
  recommended_bg_prompt?: string | null;
}

export interface ThumbnailGenerateBgResponse extends SceneMediaItem {
  prompt: string;
  cost_usd: number;
}

export interface ThumbnailVariantItem {
  id: string;
  label?: string;
  path: string;
  url: string;
  template_id: string;
  hook_text: string;
  subtitle_badge: string;
  accent_color: string;
  background_path: string;
}

export interface ThumbnailRenderPayload {
  template_id: string;
  hook_text: string;
  subtitle_badge: string;
  accent_color: string;
  background_path: string;
  variants: 1 | 2 | 3;
}

export interface ThumbnailRenderResponse {
  job_id: string;
  variants: ThumbnailVariantItem[];
}

export interface ThumbnailSelectPayload {
  variant_path: string;
  template_id: string;
  hook_text: string;
  subtitle_badge: string;
  accent_color: string;
  background_path: string;
}

export interface ThumbnailSelectResponse {
  status: string;
  thumbnail_url: string;
}

// ---------------------------------------------------------------------------
// Fase D — Inspector del Job (Guión, Escenas, Regeneración Puntual y Re-render)
// ---------------------------------------------------------------------------

export interface ScriptStats {
  scene_count: number;
  total_words: number;
  estimated_duration_sec: number;
}

export interface ScriptSceneMedia {
  scene_id: number;
  image_exists: boolean;
  image_url: string | null;
  updated_at: number | null;
  relative_path: string;
}

export interface JobScriptResponse {
  job_id: string;
  status: string;
  script: ScriptDocument;
  stats: ScriptStats;
  scenes_media: ScriptSceneMedia[];
}

export interface ScriptPatchPayload {
  title?: string;
  language?: string;
  target_duration_sec?: number;
  scenes?: ScriptScene[];
  patches?: Array<{
    scene_id: number;
    chapter_title?: string | null;
    narration_text?: string;
    visual_prompt?: string;
    mood?: string;
    pause_after_ms?: number;
  }>;
}

export interface ScriptPatchResponse {
  job_id: string;
  status: string;
  script: ScriptDocument;
  stats: ScriptStats;
  narration_changed: boolean;
  visuals_changed: boolean;
  backup_created: boolean;
}

export interface RegenerateSceneImagePayload {
  visual_prompt?: string;
  negative_prompt?: string;
  seed?: number;
}

export interface RegenerateSceneImageResponse {
  scene_id: number;
  visual_prompt: string;
  image_url: string;
  updated_at: number;
  cost_usd: number;
}

export interface RerenderJobResponse {
  job_id: string;
  status: string;
  from_stage: "audio" | "video" | "package";
}

// ---------------------------------------------------------------------------
// Fase E — Canales, Prompts, Assets y Armador Visual de Batch
// ---------------------------------------------------------------------------

export interface ChannelAssetsStatus {
  gameplay_backgrounds_dir: string | null;
  gameplay_backgrounds_count: number;
  music_dir: string | null;
  music_dir_tracks_count: number;
}

export interface ChannelRecord {
  slug: string;
  filename: string;
  config: ChannelConfig;
  raw_yaml: string;
  assets_status?: ChannelAssetsStatus;
}

export interface PromptListItem {
  path: string;
  name: string;
  size_bytes: number;
  updated_at: string;
}

export interface PromptDetailResponse {
  path: string;
  name: string;
  content: string;
  variables: string[];
  size_bytes: number;
  updated_at: string;
}

export interface BatchQueueItemSpec {
  channel: string;
  count: number;
  test_mode: boolean;
}

export interface BatchTemplateItem {
  name: string;
  filename: string;
  items: BatchQueueItemSpec[];
  total_jobs: number;
  updated_at: string;
}

export interface BatchRunItemPayload {
  base_channel: string;
  count: number;
  source_mode: "channel_default" | "original" | "reddit";
  custom_topic?: string | null;
  custom_tone?: string | null;
  target_duration_minutes?: number | null;
  overrides: Record<string, unknown>;
  test_mode: boolean;
  pause_after_script: boolean;
}

export interface RunBatchPayload {
  items: BatchRunItemPayload[];
  max_cost_usd?: number | null;
  save_as?: string | null;
  round_robin?: boolean;
}

export interface RunBatchResponse {
  batch_id: string;
  status: string;
  max_cost_usd: number | null;
  round_robin?: boolean;
  job_ids: string[];
  saved_as: string | null;
  warnings?: string[];
}

// ---------------------------------------------------------------------------
// Studio v2 — Pick 1-Clic, OAuth Multi-Canal, Cuota Diaria y Subida en Lote
// ---------------------------------------------------------------------------

export interface ThumbnailPickResponse {
  selected_thumbnail_index: number;
  thumbnail_hook: string;
  thumbnail_version: number;
}

export interface ChannelOAuthFlowState {
  flow_id: string;
  channel_id: string;
  status: "running" | "completed" | "failed" | "timeout" | string;
  timeout_sec: number;
  started_at: string;
  finished_at: string | null;
  error: string | null;
  warning?: string | null;
  youtube_channel_id?: string | null;
  youtube_channel_title?: string | null;
  youtube_custom_url?: string | null;
}

export type ChannelOAuthStatusKind =
  | "connected"
  | "expired"
  | "needs_auth"
  | "missing_token"
  | "missing_secret"
  | "missing_client_secret"
  | "error"
  | string;

export interface ChannelAuthStatusItem {
  channel_id: string;
  display_name: string;
  has_client_secret: boolean;
  has_token: boolean;
  has_refresh_token?: boolean;
  status: ChannelOAuthStatusKind;
  error: string | null;
  youtube_channel_id?: string | null;
  youtube_channel_title?: string | null;
  youtube_custom_url?: string | null;
  connected_at?: string | null;
  expected_youtube_handle?: string | null;
  handle_mismatch?: boolean;
  handle_warning?: string | null;
  gcp_project_key: string | null;
  uploads_today: number;
  channel_uploads_today: number;
  quota_units_today: number;
  daily_limit_estimate: number;
  remaining_today: number;
  shared_quota_channels: string[];
  auth_flow: ChannelOAuthFlowState | null;
}

export interface ProjectQuotaSummary {
  gcp_project_key: string;
  channels: string[];
  shared: boolean;
  uploads_today: number;
  quota_units_today: number;
  daily_limit_estimate: number;
  daily_quota_limit: number;
  remaining_today: number;
}

export interface ChannelsAuthStatusResponse {
  date_utc: string;
  redirect_uri?: string;
  channels: ChannelAuthStatusItem[];
  projects: ProjectQuotaSummary[];
}

export interface StartChannelAuthResponse {
  channel_id: string;
  status: string;
  timeout_sec: number;
  auth_url: string;
  redirect_uri: string;
  flow: ChannelOAuthFlowState;
}

export interface DisconnectChannelAuthResponse {
  channel_id: string;
  status: string;
  removed: boolean;
}

export interface BatchUploadItemPayload {
  job_id: string;
  title?: string;
  title_index?: number;
  thumbnail_variant_index?: number;
}

export interface BatchUploadPayload {
  items: BatchUploadItemPayload[];
  dry_run?: boolean;
}

export interface UploadQueueItemSnapshot {
  upload_id: string;
  job_id: string;
  channel_id: string;
  status: "queued" | "uploading" | "done" | "error" | string;
  dry_run: boolean;
  privacy_status: string;
  title: string | null;
  title_index: number | null;
  thumbnail_variant_index: number | null;
  video_id: string | null;
  error: string | null;
  enqueued_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface BatchUploadResponse {
  enqueued: UploadQueueItemSnapshot[];
  count: number;
  dry_run: boolean;
  privacy_status: string;
}

export interface ChannelQuotaInfo {
  channel_id: string;
  display_name: string;
  gcp_project_key: string | null;
  uploads_today: number;
  channel_uploads_today: number;
  quota_units_today: number;
  daily_limit_estimate: number;
  daily_quota_limit: number;
  remaining_today: number;
  shared_quota_channels: string[];
}

export interface UploadsStatusResponse {
  max_concurrent_uploads: number;
  active: UploadQueueItemSnapshot[];
  queued: UploadQueueItemSnapshot[];
  history: UploadQueueItemSnapshot[];
  quota_summary?: {
    date_utc: string;
    channels: Record<string, ChannelQuotaInfo>;
    projects: ProjectQuotaSummary[];
  };
}
