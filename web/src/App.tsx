import { useCallback, useEffect, useState } from "react";
import { fetchJobs } from "./api";
import { ExperimentsView } from "./components/ExperimentsView";
import { JobDetail } from "./components/JobDetail";
import { JobsTable } from "./components/JobsTable";
import type { JobListItem } from "./types";

type ActiveTab = "jobs" | "experiments";

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("jobs");
  const [jobs, setJobs] = useState<JobListItem[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);

  const loadJobs = useCallback(async () => {
    setLoading(true);
    try {
      const list = await fetchJobs();
      setJobs(list);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadJobs();
  }, [loadJobs]);

  const handleBack = () => {
    setSelectedJobId(null);
    void loadJobs();
  };

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <header className="border-b border-zinc-800/90 bg-zinc-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-3.5">
          <button
            type="button"
            onClick={handleBack}
            className="flex items-center gap-2.5 text-left"
          >
            <span className="flex h-7 w-7 items-center justify-center rounded bg-indigo-600 font-mono text-xs font-bold text-white">
              YT
            </span>
            <div>
              <h1 className="text-sm font-semibold tracking-tight text-zinc-100">
                yt-story-lab Studio
              </h1>
              <p className="text-[11px] text-zinc-500">
                Revisión local y subida a borradores (127.0.0.1)
              </p>
            </div>
          </button>
          <div className="flex items-center gap-2">
            <nav className="flex items-center gap-1 rounded-md border border-zinc-800 bg-zinc-900 p-1">
              <button
                type="button"
                onClick={() => {
                  setActiveTab("jobs");
                  setSelectedJobId(null);
                }}
                className={`rounded px-3 py-1 text-xs font-medium transition-colors ${
                  activeTab === "jobs"
                    ? "bg-zinc-800 text-zinc-100"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Jobs
              </button>
              <button
                type="button"
                onClick={() => {
                  setActiveTab("experiments");
                  setSelectedJobId(null);
                }}
                className={`rounded px-3 py-1 text-xs font-medium transition-colors ${
                  activeTab === "experiments"
                    ? "bg-zinc-800 text-zinc-100"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Experimentos
              </button>
            </nav>
            <span className="hidden rounded border border-zinc-800 bg-zinc-900 px-2.5 py-1 font-mono text-[11px] text-zinc-400 sm:inline">
              LOCAL ONLY
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-6">
        {activeTab === "experiments" ? (
          <ExperimentsView />
        ) : selectedJobId ? (
          <JobDetail jobId={selectedJobId} onBack={handleBack} />
        ) : (
          <JobsTable
            jobs={jobs}
            loading={loading}
            error={error}
            onRefresh={() => void loadJobs()}
            onSelectJob={setSelectedJobId}
          />
        )}
      </main>
    </div>
  );
}
