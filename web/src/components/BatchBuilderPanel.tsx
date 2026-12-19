import { useCallback, useEffect, useState } from "react";
import {
  fetchBatches,
  fetchCatalog,
  runBatch,
  saveBatchTemplate,
} from "../api";
import type {
  BatchRunItemPayload,
  BatchTemplateItem,
  StudioCatalogResponse,
} from "../types";

interface BatchRowDraft {
  id: string;
  base_channel: string;
  count: number;
  source_mode: "channel_default" | "original" | "reddit";
  custom_topic: string;
  language_override: string;
  duration_override: string;
  voice_override: string;
  test_mode: boolean;
  pause_after_script: boolean;
}

interface BatchBuilderPanelProps {
  onBatchLaunched: (firstJobId: string | null) => void;
}

function makeRow(defaultChannel: string): BatchRowDraft {
  return {
    id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    base_channel: defaultChannel,
    count: 1,
    source_mode: "channel_default",
    custom_topic: "",
    language_override: "",
    duration_override: "",
    voice_override: "",
    test_mode: true,
    pause_after_script: false,
  };
}

export function BatchBuilderPanel({ onBatchLaunched }: BatchBuilderPanelProps) {
  const [catalog, setCatalog] = useState<StudioCatalogResponse | null>(null);
  const [templates, setTemplates] = useState<BatchTemplateItem[]>([]);
  const [selectedTemplate, setSelectedTemplate] = useState<string>("");
  const [rows, setRows] = useState<BatchRowDraft[]>([]);
  const [maxCostUsd, setMaxCostUsd] = useState<string>("5.00");
  const [templateName, setTemplateName] = useState<string>("");

  const [busy, setBusy] = useState<"save" | "run" | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    try {
      const [cat, batchList] = await Promise.all([fetchCatalog(), fetchBatches()]);
      setCatalog(cat);
      setTemplates(batchList);
      setRows((prev) =>
        prev.length > 0
          ? prev
          : [makeRow(cat.channels[0]?.slug ?? "demo_en")],
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const handleLoadTemplate = (name: string) => {
    setSelectedTemplate(name);
    if (!name) return;
    const found = templates.find((t) => t.name === name);
    if (!found) return;
    setTemplateName(found.name);
    setRows(
      found.items.map((item) => ({
        ...makeRow(item.channel),
        count: item.count,
        test_mode: item.test_mode,
      })),
    );
    setMessage(`Plantilla queues/${found.filename} cargada (${found.total_jobs} jobs).`);
    setError(null);
  };

  const updateRow = (id: string, patch: Partial<BatchRowDraft>) => {
    setRows((prev) => prev.map((r) => (r.id === id ? { ...r, ...patch } : r)));
  };

  const duplicateRow = (row: BatchRowDraft) => {
    const copy: BatchRowDraft = {
      ...row,
      id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    };
    setRows((prev) => {
      const idx = prev.findIndex((r) => r.id === row.id);
      if (idx === -1) return [...prev, copy];
      return [...prev.slice(0, idx + 1), copy, ...prev.slice(idx + 1)];
    });
  };

  const removeRow = (id: string) => {
    setRows((prev) => (prev.length > 1 ? prev.filter((r) => r.id !== id) : prev));
  };

  const totalVideos = rows.reduce((acc, r) => acc + Math.max(1, r.count || 1), 0);

  const handleSaveTemplate = async () => {
    const cleanName = templateName.trim().toLowerCase();
    if (!cleanName) {
      setError("Indicá un nombre de plantilla (ej. noche_misterio) para guardar en queues/*.yaml.");
      return;
    }
    setBusy("save");
    setError(null);
    setMessage(null);
    try {
      const items = rows.map((r) => ({
        channel: r.base_channel,
        count: Math.max(1, r.count || 1),
        test_mode: r.test_mode,
      }));
      const saved = await saveBatchTemplate(cleanName, items);
      setMessage(`Plantilla guardada en queues/${saved.filename} (${saved.total_jobs} jobs).`);
      const list = await fetchBatches();
      setTemplates(list);
      setSelectedTemplate(saved.name);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  };

  const handleLaunchBatch = async () => {
    setBusy("run");
    setError(null);
    setMessage(null);
    try {
      const parsedBudget =
        maxCostUsd.trim() !== "" && !Number.isNaN(Number(maxCostUsd))
          ? Math.max(0, Number(maxCostUsd))
          : null;

      const items: BatchRunItemPayload[] = rows.map((r) => {
        const overrides: Record<string, unknown> = {};
        if (r.language_override.trim()) overrides.language = r.language_override.trim();
        if (r.voice_override.trim()) overrides.tts_voice = r.voice_override.trim();

        const durationVal =
          r.duration_override.trim() !== "" && Number(r.duration_override) > 0
            ? Number(r.duration_override)
            : null;

        return {
          base_channel: r.base_channel,
          count: Math.max(1, r.count || 1),
          source_mode: r.source_mode,
          custom_topic: r.custom_topic.trim() ? r.custom_topic.trim() : null,
          target_duration_minutes: durationVal,
          overrides,
          test_mode: r.test_mode,
          pause_after_script: r.pause_after_script,
        };
      });

      const res = await runBatch({
        items,
        max_cost_usd: parsedBudget,
        save_as: templateName.trim() ? templateName.trim().toLowerCase() : null,
      });

      setMessage(
        `Lote ${res.batch_id} encolado con ${res.job_ids.length} job(s)${
          res.saved_as ? ` (guardado en queues/${res.saved_as})` : ""
        }.`,
      );
      onBatchLaunched(res.job_ids[0] ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  };

  const channelOptions = catalog?.channels ?? [];

  return (
    <div className="space-y-4">
      {/* Barra superior: cargar plantilla + tope de costo global */}
      <div className="grid grid-cols-1 gap-4 rounded-lg border border-zinc-800 bg-zinc-900/70 p-4 lg:grid-cols-12">
        <div className="space-y-1.5 lg:col-span-5">
          <label className="block text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
            Cargar plantilla existente (`queues/*.yaml`)
          </label>
          <div className="flex gap-2">
            <select
              value={selectedTemplate}
              onChange={(e) => handleLoadTemplate(e.target.value)}
              className="flex-1 rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
            >
              <option value="">Nueva cola desde cero...</option>
              {templates.map((tpl) => (
                <option key={tpl.name} value={tpl.name}>
                  {tpl.filename} ({tpl.total_jobs} jobs)
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={() => {
                setSelectedTemplate("");
                setTemplateName("");
                setRows([makeRow(channelOptions[0]?.slug ?? "demo_en")]);
              }}
              className="rounded border border-zinc-700 bg-zinc-800 px-2.5 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700"
            >
              Limpiar
            </button>
          </div>
        </div>

        <div className="space-y-1.5 lg:col-span-4">
          <label className="block text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
            Nombre para guardar (`queues/&lt;nombre&gt;.yaml`)
          </label>
          <input
            type="text"
            value={templateName}
            onChange={(e) => setTemplateName(e.target.value)}
            placeholder="ej: corrida_nocturna"
            className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
          />
        </div>

        <div className="space-y-1.5 lg:col-span-3">
          <label className="block text-[11px] font-semibold uppercase tracking-wider text-amber-300">
            Tope de costo global (`max_cost_usd`)
          </label>
          <div className="relative">
            <span className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 font-mono text-xs text-amber-300">
              $
            </span>
            <input
              type="number"
              min={0}
              step={0.5}
              value={maxCostUsd}
              onChange={(e) => setMaxCostUsd(e.target.value)}
              placeholder="Sin límite"
              className="w-full rounded border border-amber-500/40 bg-zinc-950 py-1.5 pl-6 pr-3 font-mono text-xs font-semibold text-amber-200 focus:border-amber-400 focus:outline-none"
            />
          </div>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-200">
          {error}
        </div>
      )}
      {message && (
        <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
          {message}
        </div>
      )}

      {/* Filas del lote */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            Ítems del lote ({rows.length} fila{rows.length === 1 ? "" : "s"} · {totalVideos} video
            {totalVideos === 1 ? "" : "s"} en total)
          </h3>
          <button
            type="button"
            onClick={() =>
              setRows((prev) => [...prev, makeRow(channelOptions[0]?.slug ?? "demo_en")])
            }
            className="rounded border border-indigo-500/50 bg-indigo-500/15 px-3 py-1 text-xs font-semibold text-indigo-200 hover:bg-indigo-500/25"
          >
            + Agregar fila
          </button>
        </div>

        {rows.map((row, idx) => (
          <div
            key={row.id}
            className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-4 space-y-3"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono text-xs font-semibold text-indigo-300">
                Fila #{idx + 1}
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => duplicateRow(row)}
                  className="rounded border border-zinc-700 bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-300 hover:bg-zinc-700"
                >
                  Duplicar
                </button>
                <button
                  type="button"
                  disabled={rows.length <= 1}
                  onClick={() => removeRow(row.id)}
                  className="rounded border border-rose-500/40 bg-rose-500/10 px-2 py-0.5 text-[11px] text-rose-300 hover:bg-rose-500/20 disabled:opacity-40"
                >
                  Borrar
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-6">
              <div className="lg:col-span-2">
                <label className="mb-1 block text-[11px] text-zinc-400">Canal base</label>
                <select
                  value={row.base_channel}
                  onChange={(e) => updateRow(row.id, { base_channel: e.target.value })}
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
                >
                  {channelOptions.map((c) => (
                    <option key={c.slug} value={c.slug}>
                      {c.config.name} ({c.slug})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1 block text-[11px] text-zinc-400">Cantidad</label>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={row.count}
                  onChange={(e) =>
                    updateRow(row.id, {
                      count: Math.max(1, Number.parseInt(e.target.value, 10) || 1),
                    })
                  }
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                />
              </div>

              <div>
                <label className="mb-1 block text-[11px] text-zinc-400">Fuente</label>
                <select
                  value={row.source_mode}
                  onChange={(e) =>
                    updateRow(row.id, {
                      source_mode: e.target.value as BatchRowDraft["source_mode"],
                    })
                  }
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
                >
                  <option value="channel_default">Default del canal</option>
                  <option value="original">Original (temática)</option>
                  <option value="reddit">Reddit</option>
                </select>
              </div>

              <div>
                <label className="mb-1 block text-[11px] text-zinc-400">Idioma (opc.)</label>
                <input
                  type="text"
                  value={row.language_override}
                  onChange={(e) => updateRow(row.id, { language_override: e.target.value })}
                  placeholder="ej. es"
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                />
              </div>

              <div>
                <label className="mb-1 block text-[11px] text-zinc-400">Duración min (opc.)</label>
                <input
                  type="number"
                  min={0.5}
                  step={0.5}
                  value={row.duration_override}
                  onChange={(e) => updateRow(row.id, { duration_override: e.target.value })}
                  placeholder="ej. 10"
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-12">
              <div className="sm:col-span-6">
                <label className="mb-1 block text-[11px] text-zinc-400">
                  Temática libre (opcional, para historias originales)
                </label>
                <input
                  type="text"
                  value={row.custom_topic}
                  onChange={(e) => updateRow(row.id, { custom_topic: e.target.value })}
                  placeholder="Ej: Un faro abandonado que transmite mensajes desde 1912..."
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
                />
              </div>

              <div className="sm:col-span-3">
                <label className="mb-1 block text-[11px] text-zinc-400">Voz override (opc.)</label>
                <input
                  type="text"
                  value={row.voice_override}
                  onChange={(e) => updateRow(row.id, { voice_override: e.target.value })}
                  placeholder="ej. am_michael"
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                />
              </div>

              <div className="flex flex-wrap items-end gap-4 pb-1 sm:col-span-3">
                <label className="flex items-center gap-1.5 text-xs text-zinc-300">
                  <input
                    type="checkbox"
                    checked={row.test_mode}
                    onChange={(e) => updateRow(row.id, { test_mode: e.target.checked })}
                    className="accent-indigo-500"
                  />
                  <span>--test-mode</span>
                </label>
                <label className="flex items-center gap-1.5 text-xs text-zinc-300">
                  <input
                    type="checkbox"
                    checked={row.pause_after_script}
                    onChange={(e) =>
                      updateRow(row.id, { pause_after_script: e.target.checked })
                    }
                    className="accent-amber-500"
                  />
                  <span>Pausar guión</span>
                </label>
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Botones finales */}
      <div className="flex flex-wrap items-center justify-end gap-3 rounded-lg border border-zinc-800 bg-zinc-900/70 p-4">
        <button
          type="button"
          disabled={busy !== null}
          onClick={() => void handleSaveTemplate()}
          className="rounded border border-zinc-700 bg-zinc-800 px-4 py-2 text-xs font-semibold text-zinc-100 hover:bg-zinc-700 disabled:opacity-50"
        >
          {busy === "save" ? "Guardando..." : "Guardar plantilla (queues/*.yaml)"}
        </button>
        <button
          type="button"
          disabled={busy !== null}
          onClick={() => void handleLaunchBatch()}
          className="rounded bg-emerald-600 px-5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-emerald-500 disabled:opacity-50"
        >
          {busy === "run"
            ? "Encolando lote..."
            : `Lanzar lote a la cola (${totalVideos} job${totalVideos === 1 ? "" : "s"})`}
        </button>
      </div>
    </div>
  );
}
