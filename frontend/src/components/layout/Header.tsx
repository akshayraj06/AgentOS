import { LogOut, Menu, RefreshCw } from 'lucide-react';
import type { AuthUser, HealthResponse } from '../../types/api';

export interface HeaderProps {
  onMenuClick: () => void;
  health: HealthResponse | null;
  healthError: string | null;
  checkingHealth: boolean;
  onRefreshHealth: () => void;
  user: AuthUser | null;
  loggingOut: boolean;
  onLogout: () => void;
}

export function Header({
  onMenuClick,
  health,
  healthError,
  checkingHealth,
  onRefreshHealth,
  user,
  loggingOut,
  onLogout,
}: HeaderProps) {
  const connected = health !== null && !healthError;

  return (
    <header className="flex h-16 shrink-0 items-center justify-between border-b border-slate-800/80 bg-slate-900/60 px-4 backdrop-blur-sm sm:px-6">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onMenuClick}
          className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 lg:hidden"
          aria-label="Open navigation"
        >
          <Menu className="h-5 w-5" />
        </button>
        <div className="flex items-center gap-2">
          <h1 className="text-sm font-semibold text-slate-100 sm:text-base">
            AgentOS
          </h1>
          <span className="hidden rounded-md border border-slate-800 bg-slate-900 px-2 py-0.5 text-[11px] font-medium text-slate-400 sm:inline-block">
            Multi-Agent Platform
          </span>
        </div>
      </div>

      <div className="flex items-center gap-2.5">
        <div
          className={`hidden items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium md:inline-flex ${
            connected
              ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
              : 'border-red-500/30 bg-red-500/10 text-red-300'
          }`}
        >
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              connected ? 'bg-emerald-400' : 'bg-red-400'
            }`}
          />
          <span>{connected ? 'Backend Connected' : 'Backend Disconnected'}</span>
        </div>
        <button
          type="button"
          onClick={onRefreshHealth}
          disabled={checkingHealth}
          className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-slate-800 bg-slate-900 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100 disabled:opacity-50"
          title="Refresh backend health"
          aria-label="Refresh backend health"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${checkingHealth ? 'animate-spin' : ''}`} />
        </button>

        {user && (
          <div className="flex items-center gap-2 border-l border-slate-800 pl-2.5">
            <div className="hidden text-right sm:block">
              <p className="max-w-[180px] truncate text-xs font-medium text-slate-200">
                {user.email}
              </p>
              <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                {user.role}
              </p>
            </div>
            <button
              type="button"
              onClick={onLogout}
              disabled={loggingOut}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-slate-300 transition hover:border-slate-700 hover:bg-slate-800 hover:text-slate-100 disabled:opacity-50"
              title="Sign out"
              aria-label="Sign out"
            >
              <LogOut className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">{loggingOut ? 'Signing out...' : 'Logout'}</span>
            </button>
          </div>
        )}
      </div>
    </header>
  );
}
