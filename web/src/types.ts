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

export interface JobListItem {
  job_id: string;
  channel_id: string;
  title: string | null;
  status: string;
  current_stage: string | null;
  test_mode: boolean;
  duration_sec: number | null;
  estimated_cost_usd: number;
  created_at: string;
  updated_at: string;
  error_message: string | null;
  youtube_video_id: string | null;
  thumbnail_url: string | null;
  stages: StageStatusMap;
  active_task: BackgroundTask | null;
}

export interface Chapter {
  start_sec: number;
  title: string;
}

export interface MetadataDocument {
  title_options: string[];
  selected_title_index: number;
  description: string;
  chapters: Chapter[];
  tags: string[];
  thumbnail_hook: string | null;
  thumbnail_path: string;
  youtube_video_id: string | null;
}

export interface ScriptDocument {
  job_id: string;
  channel_id: string;
  title: string;
  language: string;
  target_duration_sec: number;
  scenes: Array<{
    scene_id: number;
    chapter_title: string | null;
    narration_text: string;
    visual_prompt: string;
    mood: string;
    pause_after_ms: number;
  }>;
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

export interface JobDetailResponse {
  job: JobListItem;
  script: ScriptDocument | null;
  audio_manifest: AudioManifest | null;
  video_manifest: VideoManifest | null;
  metadata: MetadataDocument | null;
  error_log: string | null;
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
  chapters?: Chapter[];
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
