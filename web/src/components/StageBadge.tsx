import type { StageState } from "../types";

interface StageBadgeProps {
  label: string;
  state: StageState;
  onClick?: () => void;
  title?: string;
}

const STATE_STYLES: Record<StageState, string> = {
  done: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
  running: "border-amber-500/40 bg-amber-500/15 text-amber-300 animate-pulse",
  failed: "border-rose-500/40 bg-rose-500/15 text-rose-300",
  pending: "border-zinc-800 bg-zinc-900 text-zinc-500",
};

const DOT_STYLES: Record<StageState, string> = {
  done: "bg-emerald-400",
  running: "bg-amber-400",
  failed: "bg-rose-400",
  pending: "bg-zinc-600",
};

export function StageBadge({ label, state, onClick, title }: StageBadgeProps) {
  const baseClasses = `inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-[11px] font-medium tracking-wide ${STATE_STYLES[state]}`;
  if (onClick) {
    return (
      <button
        type="button"
        onClick={onClick}
        title={title}
        className={`${baseClasses} cursor-pointer transition hover:brightness-125 focus:outline-none`}
      >
        <span className={`h-1.5 w-1.5 rounded-full ${DOT_STYLES[state]}`} />
        {label}
      </button>
    );
  }
  return (
    <span title={title} className={baseClasses}>
      <span className={`h-1.5 w-1.5 rounded-full ${DOT_STYLES[state]}`} />
      {label}
    </span>
  );
}
