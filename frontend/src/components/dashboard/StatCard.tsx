import type { LucideIcon } from 'lucide-react';

export interface StatCardProps {
  label: string;
  value: number | string;
  icon: LucideIcon;
  accent?: 'blue' | 'violet' | 'amber' | 'emerald';
  subtitle?: string;
}

const ACCENT_STYLES: Record<NonNullable<StatCardProps['accent']>, string> = {
  blue: 'bg-blue-500/10 text-blue-400 border-blue-500/20',
  violet: 'bg-violet-500/10 text-violet-400 border-violet-500/20',
  amber: 'bg-amber-500/10 text-amber-400 border-amber-500/20',
  emerald: 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20',
};

export function StatCard({
  label,
  value,
  icon: Icon,
  accent = 'blue',
  subtitle,
}: StatCardProps) {
  return (
    <div className="rounded-xl border border-slate-800/80 bg-slate-900/70 p-5 transition hover:border-slate-700">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            {label}
          </p>
          <p className="tabular-nums mt-2 text-2xl font-semibold text-slate-100">
            {value}
          </p>
          {subtitle && (
            <p className="mt-1 text-xs text-slate-500">{subtitle}</p>
          )}
        </div>
        <div
          className={`flex h-10 w-10 items-center justify-center rounded-lg border ${ACCENT_STYLES[accent]}`}
        >
          <Icon className="h-5 w-5" />
        </div>
      </div>
    </div>
  );
}
