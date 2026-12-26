import { Loader2 } from 'lucide-react';

export interface LoadingStateProps {
  label?: string;
}

export function LoadingState({ label = 'Loading...' }: LoadingStateProps) {
  return (
    <div className="flex items-center justify-center gap-2.5 rounded-xl border border-slate-800/80 bg-slate-900/50 px-6 py-10 text-sm text-slate-400">
      <Loader2 className="h-4 w-4 animate-spin text-blue-400" />
      <span>{label}</span>
    </div>
  );
}
