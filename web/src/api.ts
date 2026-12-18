import type {
  BackgroundTask,
  ExperimentsResponse,
  JobDetailResponse,
  JobListItem,
  MetadataDocument,
  MetadataPatchPayload,
} from "./types";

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
    throw new Error(detail);
  }

  return (await response.json()) as T;
}

export async function fetchJobs(): Promise<JobListItem[]> {
  const data = await requestJson<{ jobs: JobListItem[] }>("/api/jobs");
  return data.jobs;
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
