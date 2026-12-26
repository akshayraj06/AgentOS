import { Check, Circle, PauseCircle, XCircle } from 'lucide-react';
import { TERMINAL_TASK_STATUSES, type TaskStatus } from '../../types/api';

const LINEAR_STAGES: Array<{ key: TaskStatus; label: string }> = [
  { key: 'pending', label: 'Pending' },
  { key: 'queued', label: 'Queued' },
  { key: 'running', label: 'Running' },
  { key: 'awaiting_approval', label: 'Awaiting Approval' },
];

const OUTCOME_LABELS: Record<string, string> = {
  completed: 'Completed',
  rejected: 'Rejected',
  failed: 'Failed',
  cancelled: 'Cancelled',
};

export interface TaskLifecycleProps {
  status: TaskStatus;
  startedAt?: string | null;
}

export function TaskLifecycle({ status, startedAt }: TaskLifecycleProps) {
  const isTerminal = TERMINAL_TASK_STATUSES.has(status);
  const linearIndex = LINEAR_STAGES.findIndex((s) => s.key === status);

  const getStageState = (
    stageKey: TaskStatus,
    idx: number,
  ): 'done' | 'current' | 'skipped' | 'upcoming' => {
    if (status === stageKey) return 'current';
    if (linearIndex !== -1) {
      return idx < linearIndex ? 'done' : 'upcoming';
    }
    // Terminal outcomes: never falsely imply awaiting_approval was completed.
    if (stageKey === 'pending' || stageKey === 'queued') {
      return 'done';
    }
    if (stageKey === 'running') {
      return startedAt ? 'done' : 'skipped';
    }
    if (stageKey === 'awaiting_approval') {
      return status === 'rejected' ? 'done' : 'skipped';
    }
    return 'upcoming';
  };

  const outcomeStyle =
    status === 'completed'
      ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
      : status === 'rejected'
        ? 'border-rose-500/40 bg-rose-500/15 text-rose-300'
        : status === 'failed'
          ? 'border-red-500/40 bg-red-500/15 text-red-300'
          : status === 'cancelled'
            ? 'border-zinc-500/40 bg-zinc-500/15 text-zinc-300'
            : 'border-slate-800 bg-slate-900/40 text-slate-500';

  return (
    <div className="rounded-xl border border-slate-800/80 bg-slate-900/70 p-5">
      <div className="mb-4 flex items-center justify-between gap-2">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Task Lifecycle
        </h3>
        <span className="text-[11px] text-slate-500">
          {isTerminal ? 'Terminal state' : 'Active / non-terminal state'}
        </span>
      </div>

      <ol
        className="flex flex-col gap-3 md:flex-row md:items-center md:gap-2"
        aria-label="Task lifecycle stages"
      >
        {LINEAR_STAGES.map((stage, idx) => {
          const state = getStageState(stage.key, idx);
          const pillClass =
            state === 'current'
              ? stage.key === 'awaiting_approval'
                ? 'border-amber-500/50 bg-amber-500/15 text-amber-200 ring-1 ring-amber-500/30'
                : 'border-blue-500/50 bg-blue-500/15 text-blue-200 ring-1 ring-blue-500/30'
              : state === 'done'
                ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                : state === 'skipped'
                  ? 'border-slate-800 bg-slate-950/60 text-slate-600 line-through'
                  : 'border-slate-800 bg-slate-900/40 text-slate-500';

          return (
            <li key={stage.key} className="flex flex-1 items-center gap-2">
              <div
                className={`flex w-full items-center gap-2 rounded-lg border px-3 py-2 text-xs font-medium ${pillClass}`}
                aria-current={state === 'current' ? 'step' : undefined}
              >
                {state === 'done' ? (
                  <Check className="h-3.5 w-3.5 shrink-0" />
                ) : state === 'current' && stage.key === 'awaiting_approval' ? (
                  <PauseCircle className="h-3.5 w-3.5 shrink-0" />
                ) : (
                  <Circle className="h-3 w-3 shrink-0" />
                )}
                <span className="truncate">{stage.label}</span>
              </div>
              <span className="hidden text-slate-700 md:inline" aria-hidden="true">
                →
              </span>
            </li>
          );
        })}

        <li className="flex flex-1 items-center">
          <div
            className={`flex w-full items-center gap-2 rounded-lg border px-3 py-2 text-xs font-medium ${outcomeStyle}`}
            aria-current={isTerminal ? 'step' : undefined}
          >
            {status === 'completed' ? (
              <Check className="h-3.5 w-3.5 shrink-0" />
            ) : status === 'failed' || status === 'rejected' || status === 'cancelled' ? (
              <XCircle className="h-3.5 w-3.5 shrink-0" />
            ) : (
              <Circle className="h-3 w-3 shrink-0" />
            )}
            <span className="truncate">
              {isTerminal
                ? OUTCOME_LABELS[status]
                : 'Completed / Rejected / Failed / Cancelled'}
            </span>
          </div>
        </li>
      </ol>
    </div>
  );
}
