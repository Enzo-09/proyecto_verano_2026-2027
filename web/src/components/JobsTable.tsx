import { useMemo, useState, type MouseEvent } from "react";
import { downloadVideoPreview2m } from "../api";
import type { JobListItem } from "../types";
import { StageBadge } from "./StageBadge";

interface JobsTableProps {
  jobs: JobListItem[];
  loading: boolean;
  error: string | null;
  onRefresh: () => void;
  onSelectJob: (jobId: string) => void;
}

function formatDuration(sec: number | null): string {
  if (sec === null || Number.isNaN(sec)) return "—";
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const total = Math.round(sec);
  const mins = Math.floor(total / 60);
  const rem = total % 60;
  return `${mins}m ${String(rem).padStart(2, "0")}s`;
}

export function JobsTable({
  jobs,
  loading,
  error,
  onRefresh,
  onSelectJob,
}: JobsTableProps) {
  const [channelFilter, setChannelFilter] = useState<string>("all");
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [downloadingJobId, setDownloadingJobId] = useState<string | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const handleDownloadPreview2m = async (e: MouseEvent, jobId: string) => {
    e.stopPropagation();
    setPreviewError(null);
    setDownloadingJobId(jobId);
    try {
      await downloadVideoPreview2m(jobId);
    } catch (err) {
      setPreviewError(
        err instanceof Error
          ? `Error al descargar 2 min (${jobId}): ${err.message}`
          : `Error al descargar 2 min (${jobId}).`,
      );
    } finally {
      setDownloadingJobId((current) => (current === jobId ? null : current));
    }
  };

  const channels = useMemo(() => {
    const unique = new Set(jobs.map((job) => job.channel_id));
    return Array.from(unique).sort();
  }, [jobs]);

  const statuses = useMemo(() => {
    const unique = new Set(jobs.map((job) => job.status));
    return Array.from(unique).sort();
  }, [jobs]);

  const filteredJobs = useMemo(() => {
    return jobs.filter((job) => {
      if (channelFilter !== "all" && job.channel_id !== channelFilter) return false;
      if (statusFilter !== "all" && job.status !== statusFilter) return false;
      return true;
    });
  }, [jobs, channelFilter, statusFilter]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-zinc-800 bg-zinc-900/70 px-4 py-3">
        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-2 text-xs text-zinc-400">
            <span>Canal</span>
            <select
              value={channelFilter}
              onChange={(e) => setChannelFilter(e.target.value)}
              className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
            >
              <option value="all">Todos</option>
              {channels.map((ch) => (
                <option key={ch} value={ch}>
                  {ch}
                </option>
              ))}
            </select>
          </label>

          <label className="flex items-center gap-2 text-xs text-zinc-400">
            <span>Estado</span>
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
            >
              <option value="all">Todos</option>
              {statuses.map((st) => (
                <option key={st} value={st}>
                  {st}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="flex items-center gap-3">
          <span className="text-xs text-zinc-500 tabular-nums">
            {filteredJobs.length} / {jobs.length} jobs
          </span>
          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="rounded border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-50"
          >
            {loading ? "Actualizando..." : "Actualizar"}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          Error cargando jobs: {error}
        </div>
      )}

      {previewError && (
        <div className="flex items-center justify-between gap-3 rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-200">
          <span>{previewError}</span>
          <button
            type="button"
            onClick={() => setPreviewError(null)}
            className="shrink-0 text-rose-300 hover:text-rose-100"
            aria-label="Cerrar error"
          >
            ✕
          </button>
        </div>
      )}

      <div className="overflow-x-auto rounded-lg border border-zinc-800 bg-zinc-900/50">
        <table className="w-full border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-zinc-800 bg-zinc-900/90 text-xs uppercase tracking-wider text-zinc-400">
              <th className="px-4 py-3 font-medium">Preview</th>
              <th className="px-4 py-3 font-medium">Job / Título</th>
              <th className="px-4 py-3 font-medium">Canal</th>
              <th className="px-4 py-3 font-medium">Etapas</th>
              <th className="px-4 py-3 text-right font-medium">Duración</th>
              <th className="px-4 py-3 text-right font-medium">Costo</th>
              <th className="px-4 py-3 text-right font-medium">Recorte</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/80">
            {filteredJobs.length === 0 ? (
              <tr>
                <td colSpan={7} className="px-4 py-10 text-center text-sm text-zinc-500">
                  {loading ? "Cargando jobs..." : "No hay jobs para los filtros seleccionados."}
                </td>
              </tr>
            ) : (
              filteredJobs.map((job) => (
                <tr
                  key={job.job_id}
                  onClick={() => onSelectJob(job.job_id)}
                  className="cursor-pointer transition-colors hover:bg-zinc-800/50"
                >
                  <td className="w-28 px-4 py-3">
                    {job.thumbnail_url ? (
                      <img
                        src={job.thumbnail_url}
                        alt={`Miniatura ${job.job_id}`}
                        className="h-12 w-22 rounded border border-zinc-700 object-cover"
                        loading="lazy"
                      />
                    ) : (
                      <div className="flex h-12 w-22 items-center justify-center rounded border border-zinc-800 bg-zinc-950 text-[10px] text-zinc-600">
                        Sin thumb
                      </div>
                    )}
                  </td>

                  <td className="px-4 py-3">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-semibold text-zinc-200">
                        {job.job_id}
                      </span>
                      {job.test_mode && (
                        <span className="rounded bg-indigo-500/15 px-1.5 py-0.5 text-[10px] font-medium text-indigo-300">
                          test
                        </span>
                      )}
                      {job.status === "failed" && (
                        <span className="rounded bg-rose-500/15 px-1.5 py-0.5 text-[10px] font-medium text-rose-300">
                          failed
                        </span>
                      )}
                    </div>
                    <p className="mt-0.5 line-clamp-1 max-w-md text-xs text-zinc-400">
                      {job.title ?? "Sin título generado"}
                    </p>
                  </td>

                  <td className="px-4 py-3">
                    <span className="rounded border border-zinc-800 bg-zinc-950 px-2 py-1 font-mono text-xs text-zinc-300">
                      {job.channel_id}
                    </span>
                  </td>

                  <td className="px-4 py-3">
                    <div className="flex flex-wrap gap-1.5">
                      <StageBadge label="Script" state={job.stages.script} />
                      <StageBadge label="Audio" state={job.stages.audio} />
                      <StageBadge label="Video" state={job.stages.video} />
                      <StageBadge label="Packaging" state={job.stages.packaging} />
                      <StageBadge label="Subido" state={job.stages.uploaded} />
                    </div>
                  </td>

                  <td className="px-4 py-3 text-right font-mono text-xs text-zinc-300 tabular-nums">
                    {formatDuration(job.duration_sec)}
                  </td>

                  <td className="px-4 py-3 text-right font-mono text-xs text-zinc-300 tabular-nums">
                    ${job.estimated_cost_usd.toFixed(4)}
                  </td>

                  <td className="px-4 py-3 text-right">
                    {job.video_url ? (
                      <button
                        type="button"
                        disabled={downloadingJobId === job.job_id}
                        onClick={(e) => void handleDownloadPreview2m(e, job.job_id)}
                        title="Descargar recorte con los primeros 2 minutos sin re-encodear"
                        className="rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:border-emerald-500/60 hover:text-emerald-200 disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        {downloadingJobId === job.job_id ? "Preparando..." : "✂ 2 min"}
                      </button>
                    ) : (
                      <span className="text-xs text-zinc-600">—</span>
                    )}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
