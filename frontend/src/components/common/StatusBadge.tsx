import type { ApprovalStatus, TaskStatus } from '../../types/api';

type BadgeStatus = TaskStatus | ApprovalStatus | string;

const STATUS_STYLES: Record<string, string> = {
  pending: 'bg-slate-500/15 text-slate-300 border-slate-500/30',
  queued: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
  running: 'bg-blue-500/15 text-blue-300 border-blue-500/30',
  awaiting_approval: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  completed: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  approved: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  rejected: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  failed: 'bg-red-500/15 text-red-300 border-red-500/30',
  cancelled: 'bg-zinc-500/15 text-zinc-300 border-zinc-500/30',
  expired: 'bg-orange-500/15 text-orange-300 border-orange-500/30',
  configured: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  not_configured: 'bg-slate-500/15 text-slate-400 border-slate-600/40',
  healthy: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  unknown: 'bg-violet-500/15 text-violet-300 border-violet-500/30',
};

const DOT_STYLES: Record<string, string> = {
  pending: 'bg-slate-400',
  queued: 'bg-sky-400',
  running: 'bg-blue-400 animate-pulse',
  awaiting_approval: 'bg-amber-400',
  completed: 'bg-emerald-400',
  approved: 'bg-emerald-400',
  rejected: 'bg-rose-400',
  failed: 'bg-red-400',
  cancelled: 'bg-zinc-400',
  expired: 'bg-orange-400',
  configured: 'bg-emerald-400',
  not_configured: 'bg-slate-500',
  healthy: 'bg-emerald-400',
  unknown: 'bg-violet-400',
};

export interface StatusBadgeProps {
  status: BadgeStatus;
}

export function StatusBadge({ status }: StatusBadgeProps) {
  const key = status.toLowerCase();
  const badgeClass =
    STATUS_STYLES[key] ?? 'bg-slate-500/15 text-slate-300 border-slate-500/30';
  const dotClass = DOT_STYLES[key] ?? 'bg-slate-400';
  const label = key.replaceAll('_', ' ');

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium capitalize ${badgeClass}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${dotClass}`} />
      {label}
    </span>
  );
}
