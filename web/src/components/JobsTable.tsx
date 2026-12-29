import { useEffect, useMemo, useRef, useState, type MouseEvent } from "react";
import {
  bulkDeleteJobs,
  cleanAllJobIntermediates,
  cleanJobIntermediates,
  deleteJob,
  downloadVideoPreview2m,
  pruneOrphanJobs,
} from "../api";
import type { JobListItem } from "../types";
import { StageBadge } from "./StageBadge";

interface JobsTableProps {
  jobs: JobListItem[];
  totalRunsBytes?: number;
  totalCleanableBytes?: number;
  loading: boolean;
  error: string | null;
  onRefresh: () => void;
  onSelectJob: (jobId: string) => void;
  onJobsDeleted?: (deletedJobIds: string[]) => void;
}

function formatBytes(bytes: number | null | undefined): string {
  const value = typeof bytes === "number" && Number.isFinite(bytes) ? Math.max(0, bytes) : 0;
  if (value === 0) return "0 MB";
  const kb = 1024;
  const mb = kb * 1024;
  const gb = mb * 1024;
  if (value >= gb) return `${(value / gb).toFixed(2)} GB`;
  if (value >= mb) return `${(value / mb).toFixed(1)} MB`;
  if (value >= kb) return `${(value / kb).toFixed(0)} KB`;
  return `${value} B`;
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
  totalRunsBytes,
  totalCleanableBytes,
  loading,
  error,
  onRefresh,
  onSelectJob,
  onJobsDeleted,
}: JobsTableProps) {
  const [channelFilter, setChannelFilter] = useState<string>("all");
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [downloadingJobId, setDownloadingJobId] = useState<string | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [pruning, setPruning] = useState(false);
  const [deletingJobId, setDeletingJobId] = useState<string | null>(null);
  const [bulkDeleting, setBulkDeleting] = useState(false);
  const [cleaningDisk, setCleaningDisk] = useState(false);
  const [cleanDialog, setCleanDialog] = useState<{
    mode: "single" | "all";
    job?: JobListItem;
    includeFinalVideo: boolean;
  } | null>(null);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(() => new Set());
  const [actionNotice, setActionNotice] = useState<{
    kind: "success" | "error";
    message: string;
  } | null>(null);
  const selectAllRef = useRef<HTMLInputElement | null>(null);

  const computedTotalBytes = useMemo(() => {
    if (typeof totalRunsBytes === "number") return totalRunsBytes;
    return jobs.reduce((acc, job) => acc + (job.disk_usage_bytes ?? 0), 0);
  }, [jobs, totalRunsBytes]);

  const computedCleanableBytes = useMemo(() => {
    if (typeof totalCleanableBytes === "number") return totalCleanableBytes;
    return jobs.reduce((acc, job) => acc + (job.cleanable_bytes ?? 0), 0);
  }, [jobs, totalCleanableBytes]);

  useEffect(() => {
    const validIds = new Set(jobs.map((job) => job.job_id));
    setSelectedIds((prev) => {
      if (prev.size === 0) return prev;
      const next = new Set<string>();
      for (const id of prev) {
        if (validIds.has(id)) next.add(id);
      }
      return next.size === prev.size ? prev : next;
    });
  }, [jobs]);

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

  const filteredSelectedCount = useMemo(
    () => filteredJobs.filter((job) => selectedIds.has(job.job_id)).length,
    [filteredJobs, selectedIds],
  );
  const allFilteredSelected =
    filteredJobs.length > 0 && filteredSelectedCount === filteredJobs.length;
  const someFilteredSelected =
    filteredSelectedCount > 0 && filteredSelectedCount < filteredJobs.length;

  useEffect(() => {
    if (selectAllRef.current) {
      selectAllRef.current.indeterminate = someFilteredSelected;
    }
  }, [someFilteredSelected]);

  const toggleSelectAllFiltered = () => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (allFilteredSelected) {
        for (const job of filteredJobs) {
          next.delete(job.job_id);
        }
      } else {
        for (const job of filteredJobs) {
          next.add(job.job_id);
        }
      }
      return next;
    });
  };

  const toggleSelectJob = (jobId: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(jobId)) {
        next.delete(jobId);
      } else {
        next.add(jobId);
      }
      return next;
    });
  };

  const notifyDeleted = (deletedIds: string[]) => {
    if (deletedIds.length === 0) return;
    setSelectedIds((prev) => {
      const next = new Set(prev);
      for (const id of deletedIds) {
        next.delete(id);
      }
      return next;
    });
    if (onJobsDeleted) {
      onJobsDeleted(deletedIds);
    } else {
      onRefresh();
    }
  };

  const handlePruneOrphans = async () => {
    const confirmed = window.confirm(
      "¿Eliminar de la base de datos todos los jobs cuya carpeta en runs/ ya no existe o está vacía? Los jobs actualmente en ejecución no se tocarán.",
    );
    if (!confirmed) return;

    setActionNotice(null);
    setPruning(true);
    try {
      const result = await pruneOrphanJobs();
      const skippedNote =
        result.skipped_running_count > 0
          ? ` (${result.skipped_running_count} en ejecución omitidos)`
          : "";
      const message =
        result.pruned_count === 0
          ? `No se encontraron jobs huérfanos para limpiar.${skippedNote}`
          : result.pruned_count === 1
            ? `Se limpió 1 job huérfano.${skippedNote}`
            : `Se limpiaron ${result.pruned_count} jobs huérfanos.${skippedNote}`;
      setActionNotice({ kind: "success", message });
      if (result.pruned_job_ids.length > 0 && onJobsDeleted) {
        notifyDeleted(result.pruned_job_ids);
      } else {
        onRefresh();
      }
    } catch (err) {
      setActionNotice({
        kind: "error",
        message:
          err instanceof Error
            ? `Error al limpiar huérfanos: ${err.message}`
            : "Error al limpiar jobs huérfanos.",
      });
    } finally {
      setPruning(false);
    }
  };

  const handleDeleteSingleJob = async (e: MouseEvent, job: JobListItem) => {
    e.stopPropagation();
    const label = job.title ? `${job.job_id} ("${job.title}")` : job.job_id;
    const confirmed = window.confirm(
      `¿Eliminar definitivamente el job ${label}?\n\nEsta acción borrará su registro de la base de datos y eliminará por completo la carpeta runs/${job.job_id} del disco.`,
    );
    if (!confirmed) return;

    setActionNotice(null);
    setDeletingJobId(job.job_id);
    try {
      await deleteJob(job.job_id);
      notifyDeleted([job.job_id]);
      setActionNotice({
        kind: "success",
        message: `Job ${job.job_id} eliminado de la base de datos y del disco.`,
      });
    } catch (err) {
      setActionNotice({
        kind: "error",
        message:
          err instanceof Error
            ? `No se pudo eliminar ${job.job_id}: ${err.message}`
            : `No se pudo eliminar el job ${job.job_id}.`,
      });
    } finally {
      setDeletingJobId((current) => (current === job.job_id ? null : current));
    }
  };

  const handleBulkDelete = async () => {
    const ids = Array.from(selectedIds);
    if (ids.length === 0) return;

    const confirmed = window.confirm(
      `¿Eliminar definitivamente ${ids.length} job${ids.length === 1 ? "" : "s"} seleccionado${ids.length === 1 ? "" : "s"}?\n\nEsta acción borrará sus registros de la base de datos y eliminará sus carpetas en runs/ del disco. Los jobs actualmente en ejecución no se borrarán.`,
    );
    if (!confirmed) return;

    setActionNotice(null);
    setBulkDeleting(true);
    try {
      const result = await bulkDeleteJobs(ids);
      notifyDeleted(result.deleted_job_ids);
      const skippedNote =
        result.skipped_running.length > 0
          ? ` (${result.skipped_running.length} en ejecución omitidos)`
          : "";
      const message =
        result.deleted_count === 1
          ? `Se eliminó 1 job y sus archivos del disco.${skippedNote}`
          : `Se eliminaron ${result.deleted_count} jobs y sus archivos del disco.${skippedNote}`;
      setActionNotice({ kind: "success", message });
    } catch (err) {
      setActionNotice({
        kind: "error",
        message:
          err instanceof Error
            ? `Error al eliminar seleccionados: ${err.message}`
            : "Error al eliminar los jobs seleccionados.",
      });
    } finally {
      setBulkDeleting(false);
    }
  };

  const handleConfirmCleanDisk = async () => {
    if (!cleanDialog) return;
    const { mode, job, includeFinalVideo } = cleanDialog;
    setActionNotice(null);
    setCleaningDisk(true);
    try {
      if (mode === "single" && job) {
        const result = await cleanJobIntermediates(job.job_id, {
          include_final_video: includeFinalVideo,
        });
        const freedLabel = formatBytes(result.freed_bytes);
        const msg =
          result.removed_items.length === 0
            ? `Job ${job.job_id}: no había archivos intermedios para borrar.`
            : `Job ${job.job_id}: se liberaron ${freedLabel} (${result.removed_items.length} elemento${result.removed_items.length === 1 ? "" : "s"} eliminado${result.removed_items.length === 1 ? "" : "s"}).`;
        setActionNotice({ kind: "success", message: msg });
      } else {
        const result = await cleanAllJobIntermediates({
          include_final_video: includeFinalVideo,
        });
        const freedLabel = formatBytes(result.freed_bytes);
        const skippedNote =
          result.skipped_running_count > 0
            ? ` (${result.skipped_running_count} activos/en proceso omitidos)`
            : "";
        const msg =
          result.cleaned_jobs_count === 0
            ? `No había archivos intermedios para limpiar en jobs finalizados.${skippedNote}`
            : `Se liberaron ${freedLabel} en ${result.cleaned_jobs_count} job${result.cleaned_jobs_count === 1 ? "" : "s"} finalizado${result.cleaned_jobs_count === 1 ? "" : "s"}.${skippedNote}`;
        setActionNotice({ kind: "success", message: msg });
      }
      setCleanDialog(null);
      onRefresh();
    } catch (err) {
      setActionNotice({
        kind: "error",
        message:
          err instanceof Error
            ? `Error al liberar espacio: ${err.message}`
            : "Error al liberar espacio en disco.",
      });
    } finally {
      setCleaningDisk(false);
    }
  };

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

  const busy = loading || pruning || bulkDeleting || cleaningDisk;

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

        <div className="flex flex-wrap items-center gap-3">
          <span className="text-xs text-zinc-500 tabular-nums">
            {filteredJobs.length} / {jobs.length} jobs
          </span>
          <span
            className="rounded border border-zinc-800 bg-zinc-950 px-2.5 py-1 font-mono text-[11px] text-zinc-300 tabular-nums"
            title="Espacio total ocupado en disco dentro de runs/"
          >
            runs/: {formatBytes(computedTotalBytes)}
            {computedCleanableBytes > 0 && (
              <span className="ml-1.5 text-cyan-300">
                ({formatBytes(computedCleanableBytes)} temp)
              </span>
            )}
          </span>
          {selectedIds.size > 0 && (
            <button
              type="button"
              onClick={() => void handleBulkDelete()}
              disabled={busy}
              title="Elimina los jobs seleccionados de la base de datos y borra sus carpetas en runs/"
              className="rounded border border-rose-500/50 bg-rose-500/15 px-3 py-1.5 text-xs font-medium text-rose-200 hover:bg-rose-500/25 disabled:opacity-50"
            >
              {bulkDeleting
                ? "Eliminando..."
                : `Eliminar seleccionados (${selectedIds.size})`}
            </button>
          )}
          <button
            type="button"
            onClick={() =>
              setCleanDialog({ mode: "all", includeFinalVideo: false })
            }
            disabled={busy || jobs.length === 0}
            title="Borra clips temporales y audios WAV intermedios de todos los jobs finalizados"
            className="rounded border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-50"
          >
            {cleaningDisk ? "Liberando..." : "Liberar espacio"}
          </button>
          <button
            type="button"
            onClick={() => void handlePruneOrphans()}
            disabled={busy}
            title="Elimina registros de jobs cuya carpeta en runs/ ya no existe o está vacía"
            className="rounded border border-amber-500/40 bg-amber-500/10 px-3 py-1.5 text-xs font-medium text-amber-200 hover:bg-amber-500/20 disabled:opacity-50"
          >
            {pruning ? "Limpiando..." : "Limpiar huérfanos"}
          </button>
          <button
            type="button"
            onClick={onRefresh}
            disabled={busy}
            className="rounded border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-50"
          >
            {loading ? "Actualizando..." : "Actualizar"}
          </button>
        </div>
      </div>

      {actionNotice && (
        <div
          className={`flex items-center justify-between gap-3 rounded-lg border px-4 py-2.5 text-xs ${
            actionNotice.kind === "success"
              ? "border-emerald-500/40 bg-emerald-950/40 text-emerald-200"
              : "border-rose-500/40 bg-rose-950/40 text-rose-200"
          }`}
        >
          <span>{actionNotice.message}</span>
          <button
            type="button"
            onClick={() => setActionNotice(null)}
            className="shrink-0 opacity-80 hover:opacity-100"
            aria-label="Cerrar aviso"
          >
            ✕
          </button>
        </div>
      )}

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
              <th className="w-10 px-3 py-3 text-center">
                <input
                  ref={selectAllRef}
                  type="checkbox"
                  checked={allFilteredSelected}
                  onChange={toggleSelectAllFiltered}
                  disabled={filteredJobs.length === 0 || busy}
                  title="Seleccionar todos los filtrados"
                  aria-label="Seleccionar todos los filtrados"
                  className="h-3.5 w-3.5 cursor-pointer rounded border-zinc-600 bg-zinc-950 accent-indigo-500"
                />
              </th>
              <th className="px-4 py-3 font-medium">Preview</th>
              <th className="px-4 py-3 font-medium">Job / Título</th>
              <th className="px-4 py-3 font-medium">Canal</th>
              <th className="px-4 py-3 font-medium">Etapas</th>
              <th className="px-4 py-3 text-right font-medium">Duración</th>
              <th className="px-4 py-3 text-right font-medium">Tamaño</th>
              <th className="px-4 py-3 text-right font-medium">Costo</th>
              <th className="px-4 py-3 text-right font-medium">Acciones</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/80">
            {filteredJobs.length === 0 ? (
              <tr>
                <td colSpan={9} className="px-4 py-10 text-center text-sm text-zinc-500">
                  {loading ? "Cargando jobs..." : "No hay jobs para los filtros seleccionados."}
                </td>
              </tr>
            ) : (
              filteredJobs.map((job) => {
                const isSelected = selectedIds.has(job.job_id);
                const isRunning = job.status === "running" || job.status === "queued";
                const isDeletingRow = deletingJobId === job.job_id;
                return (
                  <tr
                    key={job.job_id}
                    onClick={() => onSelectJob(job.job_id)}
                    className={`cursor-pointer transition-colors hover:bg-zinc-800/50 ${
                      isSelected ? "bg-indigo-950/25" : ""
                    }`}
                  >
                    <td
                      className="w-10 px-3 py-3 text-center"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <input
                        type="checkbox"
                        checked={isSelected}
                        onChange={() => toggleSelectJob(job.job_id)}
                        disabled={busy || isDeletingRow}
                        aria-label={`Seleccionar job ${job.job_id}`}
                        className="h-3.5 w-3.5 cursor-pointer rounded border-zinc-600 bg-zinc-950 accent-indigo-500"
                      />
                    </td>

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
                      <div>{formatBytes(job.disk_usage_bytes)}</div>
                      {(job.cleanable_bytes ?? 0) > 0 && (
                        <div className="text-[10px] text-cyan-400">
                          {formatBytes(job.cleanable_bytes)} temp
                        </div>
                      )}
                    </td>

                    <td className="px-4 py-3 text-right font-mono text-xs text-zinc-300 tabular-nums">
                      ${job.estimated_cost_usd.toFixed(4)}
                    </td>

                    <td
                      className="px-4 py-3 text-right"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <div className="flex items-center justify-end gap-1.5">
                        {job.video_url && (
                          <button
                            type="button"
                            disabled={downloadingJobId === job.job_id}
                            onClick={(e) => void handleDownloadPreview2m(e, job.job_id)}
                            title="Descargar recorte con los primeros 2 minutos sin re-encodear"
                            className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] font-medium text-zinc-200 hover:border-emerald-500/60 hover:text-emerald-200 disabled:cursor-not-allowed disabled:opacity-50"
                          >
                            {downloadingJobId === job.job_id ? "Preparando..." : "✂ 2 min"}
                          </button>
                        )}
                        <button
                          type="button"
                          disabled={
                            isRunning ||
                            cleaningDisk ||
                            ((job.cleanable_bytes ?? 0) === 0 && !job.video_url)
                          }
                          onClick={(e) => {
                            e.stopPropagation();
                            setCleanDialog({
                              mode: "single",
                              job,
                              includeFinalVideo: false,
                            });
                          }}
                          title={
                            isRunning
                              ? "No se puede limpiar mientras el job está en ejecución"
                              : `Liberar archivos intermedios de ${job.job_id}`
                          }
                          className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] font-medium text-cyan-200 hover:border-cyan-500/60 hover:bg-cyan-950/40 disabled:cursor-not-allowed disabled:opacity-40"
                        >
                          🧹 Liberar
                        </button>
                        <button
                          type="button"
                          disabled={isRunning || isDeletingRow || bulkDeleting}
                          onClick={(e) => void handleDeleteSingleJob(e, job)}
                          title={
                            isRunning
                              ? "No se puede eliminar mientras el job está en ejecución o en cola"
                              : `Eliminar job ${job.job_id} y su carpeta en runs/`
                          }
                          aria-label={`Eliminar job ${job.job_id}`}
                          className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] font-medium text-zinc-300 hover:border-rose-500/60 hover:bg-rose-950/40 hover:text-rose-200 disabled:cursor-not-allowed disabled:opacity-40"
                        >
                          {isDeletingRow ? "..." : "🗑 Eliminar"}
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {cleanDialog && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4"
          onClick={() => !cleaningDisk && setCleanDialog(null)}
        >
          <div
            className="w-full max-w-md space-y-4 rounded-xl border border-zinc-700 bg-zinc-900 p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <h3 className="text-sm font-semibold text-zinc-100">
              {cleanDialog.mode === "single" && cleanDialog.job
                ? `Liberar espacio — ${cleanDialog.job.job_id}`
                : "Liberar espacio en todos los jobs finalizados"}
            </h3>
            <p className="text-xs leading-relaxed text-zinc-400">
              Se eliminarán únicamente los archivos pesados intermedios y temporales (
              <code className="text-zinc-200">tmp_clips/</code>,{" "}
              <code className="text-zinc-200">clips/</code>,{" "}
              <code className="text-zinc-200">03_voice_clean.wav</code>,{" "}
              <code className="text-zinc-200">03_master.wav</code> y previews temporales).
              Se conservarán <code className="text-zinc-200">00_job_config.json</code>,
              el guion, los metadatos y las miniaturas.
            </p>
            <label className="flex cursor-pointer items-start gap-2.5 rounded-lg border border-zinc-800 bg-zinc-950/80 p-3 text-xs text-zinc-300">
              <input
                type="checkbox"
                checked={cleanDialog.includeFinalVideo}
                onChange={(e) =>
                  setCleanDialog((prev) =>
                    prev ? { ...prev, includeFinalVideo: e.target.checked } : null,
                  )
                }
                disabled={cleaningDisk}
                className="mt-0.5 h-3.5 w-3.5 accent-amber-500"
              />
              <span>
                <span className="font-medium text-amber-200">
                  También borrar el video final (<code>05_final.mp4</code>)
                </span>
                <span className="mt-0.5 block text-[11px] text-zinc-500">
                  Útil para videos ya subidos a YouTube si no necesitás conservar el MP4 local.
                </span>
              </span>
            </label>
            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setCleanDialog(null)}
                disabled={cleaningDisk}
                className="rounded border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-700 disabled:opacity-50"
              >
                Cancelar
              </button>
              <button
                type="button"
                onClick={() => void handleConfirmCleanDisk()}
                disabled={cleaningDisk}
                className="rounded border border-cyan-500/50 bg-cyan-500/20 px-3 py-1.5 text-xs font-medium text-cyan-100 hover:bg-cyan-500/30 disabled:opacity-50"
              >
                {cleaningDisk ? "Liberando..." : "Confirmar limpieza"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
