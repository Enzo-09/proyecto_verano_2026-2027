import { useCallback, useEffect, useMemo, useState } from "react";
import { fetchExperiments } from "../api";
import type { ExperimentGroup, ExperimentsResponse } from "../types";

type DimensionKey =
  | "by_combination"
  | "by_channel"
  | "by_voice"
  | "by_thumbnail_template"
  | "by_visual_mode";

const DIMENSIONS: Array<{ key: DimensionKey; label: string }> = [
  { key: "by_combination", label: "Combinación" },
  { key: "by_channel", label: "Canal" },
  { key: "by_voice", label: "Voz TTS" },
  { key: "by_thumbnail_template", label: "Plantilla miniatura" },
  { key: "by_visual_mode", label: "Modo visual" },
];

function formatDuration(sec: number): string {
  if (sec < 60) return `${sec.toFixed(0)}s`;
  const total = Math.round(sec);
  const mins = Math.floor(total / 60);
  const rem = total % 60;
  return `${mins}m ${String(rem).padStart(2, "0")}s`;
}

export function ExperimentsView() {
  const [data, setData] = useState<ExperimentsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [dimension, setDimension] = useState<DimensionKey>("by_combination");

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const resp = await fetchExperiments();
      setData(resp);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const rows: ExperimentGroup[] = useMemo(() => {
    if (!data) return [];
    return data[dimension] ?? [];
  }, [data, dimension]);

  const maxCtr = useMemo(() => {
    const peak = Math.max(...rows.map((r) => r.avg_ctr_pct), 1);
    return Math.max(peak, 10);
  }, [rows]);

  return (
    <div className="space-y-5">
      {/* Barra de dimensiones */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-zinc-800 bg-zinc-900/70 px-4 py-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {DIMENSIONS.map((item) => (
            <button
              key={item.key}
              type="button"
              onClick={() => setDimension(item.key)}
              className={`rounded px-3 py-1.5 text-xs font-medium transition-colors ${
                dimension === item.key
                  ? "bg-indigo-600 text-white"
                  : "border border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-3">
          <span className="text-xs text-zinc-500 tabular-nums">
            {data ? `${data.total_videos} video(s) con métricas` : "—"}
          </span>
          <button
            type="button"
            onClick={() => void loadData()}
            disabled={loading}
            className="rounded border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-50"
          >
            {loading ? "Actualizando..." : "Actualizar"}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          Error cargando experimentos: {error}
        </div>
      )}

      {!loading && (!data || data.total_videos === 0) ? (
        <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 px-6 py-12 text-center">
          <p className="text-sm text-zinc-300">Todavía no hay métricas sincronizadas en SQLite.</p>
          <p className="mt-2 font-mono text-xs text-zinc-500">
            Ejecutá `python -m src.cli sync-metrics` (o `--mock` para datos de prueba).
          </p>
        </div>
      ) : (
        <>
          {/* Gráfico de barras comparativo CTR vs Retención 30s */}
          <div className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                Comparativa visual — CTR y Retención a los 30s
              </h2>
              <div className="flex items-center gap-4 text-[11px] text-zinc-400">
                <span className="flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-indigo-500" />
                  CTR (%)
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-emerald-500" />
                  Retención 30s (%)
                </span>
              </div>
            </div>

            <div className="space-y-4">
              {rows.map((row, idx) => {
                const ctrWidth = Math.min(100, (row.avg_ctr_pct / maxCtr) * 100);
                const retWidth = Math.min(100, Math.max(0, row.avg_retention_30s_pct));
                return (
                  <div
                    key={row.label}
                    className={`rounded-md border p-3 ${
                      idx === 0
                        ? "border-indigo-500/40 bg-indigo-500/5"
                        : "border-zinc-800/80 bg-zinc-950/60"
                    }`}
                  >
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-xs font-semibold text-zinc-200">
                          {row.label}
                        </span>
                        {idx === 0 && rows.length > 1 && (
                          <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-indigo-300">
                            Mejor CTR
                          </span>
                        )}
                      </div>
                      <span className="text-[11px] text-zinc-500 tabular-nums">
                        {row.video_count} video(s) · {row.total_views.toLocaleString()} views
                      </span>
                    </div>

                    <div className="space-y-1.5">
                      <div className="flex items-center gap-3">
                        <span className="w-20 text-[11px] text-zinc-400">CTR</span>
                        <div className="h-2.5 flex-1 overflow-hidden rounded bg-zinc-800">
                          <div
                            className="h-full rounded bg-indigo-500 transition-all"
                            style={{ width: `${ctrWidth}%` }}
                          />
                        </div>
                        <span className="w-14 text-right font-mono text-xs text-indigo-300 tabular-nums">
                          {row.avg_ctr_pct.toFixed(2)}%
                        </span>
                      </div>

                      <div className="flex items-center gap-3">
                        <span className="w-20 text-[11px] text-zinc-400">Ret. 30s</span>
                        <div className="h-2.5 flex-1 overflow-hidden rounded bg-zinc-800">
                          <div
                            className="h-full rounded bg-emerald-500 transition-all"
                            style={{ width: `${retWidth}%` }}
                          />
                        </div>
                        <span className="w-14 text-right font-mono text-xs text-emerald-300 tabular-nums">
                          {row.avg_retention_30s_pct.toFixed(1)}%
                        </span>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Tabla comparativa */}
          <div className="overflow-x-auto rounded-lg border border-zinc-800 bg-zinc-900/50">
            <table className="w-full border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-zinc-800 bg-zinc-900/90 text-xs uppercase tracking-wider text-zinc-400">
                  <th className="px-4 py-3 font-medium">Grupo</th>
                  <th className="px-4 py-3 text-right font-medium">Videos</th>
                  <th className="px-4 py-3 text-right font-medium">Views</th>
                  <th className="px-4 py-3 text-right font-medium">CTR prom.</th>
                  <th className="px-4 py-3 text-right font-medium">Ret. 30s</th>
                  <th className="px-4 py-3 text-right font-medium">Avg View %</th>
                  <th className="px-4 py-3 text-right font-medium">Duración prom.</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/80">
                {rows.map((row) => (
                  <tr key={row.label} className="hover:bg-zinc-800/40">
                    <td className="px-4 py-3 font-mono text-xs font-medium text-zinc-200">
                      {row.label}
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs text-zinc-400 tabular-nums">
                      {row.video_count}
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs text-zinc-300 tabular-nums">
                      {row.total_views.toLocaleString()}
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs font-semibold text-indigo-300 tabular-nums">
                      {row.avg_ctr_pct.toFixed(2)}%
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs font-semibold text-emerald-300 tabular-nums">
                      {row.avg_retention_30s_pct.toFixed(1)}%
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs text-zinc-300 tabular-nums">
                      {row.avg_view_percentage.toFixed(1)}%
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs text-zinc-400 tabular-nums">
                      {formatDuration(row.avg_view_duration_sec)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
