import { useCallback, useEffect, useState } from 'react';
import { RefreshCw, Server, ShieldAlert } from 'lucide-react';
import { useOutletContext } from 'react-router-dom';
import { getProviderDiagnostics } from '../api/system';
import type { ProviderDiagnosticsResponse } from '../types/api';
import type { AppLayoutOutletContext } from '../components/layout/AppLayout';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { LoadingState } from '../components/common/LoadingState';
import { StatusBadge } from '../components/common/StatusBadge';

export function SettingsPage() {
  const { health, healthError, refreshHealth } =
    useOutletContext<AppLayoutOutletContext>();
  const [providers, setProviders] = useState<ProviderDiagnosticsResponse | null>(
    null,
  );
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadDiagnostics = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    try {
      const data = await getProviderDiagnostics(signal);
      setProviders(data);
      setError(null);
    } catch (err) {
      if (signal?.aborted) return;
      setProviders(null);
      setError(
        err instanceof Error ? err.message : 'Failed to load provider diagnostics.',
      );
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadDiagnostics(controller.signal);
    return () => controller.abort();
  }, [loadDiagnostics]);

  const handleRefreshAll = () => {
    refreshHealth();
    void loadDiagnostics();
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-slate-100">
            Settings &amp; System Health
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            Read-only backend health and LLM provider configuration status. No secrets are exposed.
          </p>
        </div>
        <button
          type="button"
          onClick={handleRefreshAll}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </button>
      </div>

      <section className="rounded-xl border border-slate-800/80 bg-slate-900/70 p-5">
        <div className="flex items-center gap-2.5">
          <Server className="h-4 w-4 text-blue-400" />
          <h3 className="text-sm font-semibold text-slate-100">Backend Service</h3>
        </div>
        {healthError ? (
          <div className="mt-4">
            <ErrorBanner
              title="Backend disconnected"
              message={healthError}
              onRetry={handleRefreshAll}
            />
          </div>
        ) : health ? (
          <dl className="mt-4 grid grid-cols-1 gap-4 text-sm sm:grid-cols-3">
            <div>
              <dt className="text-xs text-slate-500">Status</dt>
              <dd className="mt-1">
                <StatusBadge status={health.status} />
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Application</dt>
              <dd className="mt-1 font-medium text-slate-200">
                {health.application}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Version</dt>
              <dd className="mt-1 font-mono text-slate-200">{health.version}</dd>
            </div>
          </dl>
        ) : (
          <div className="mt-4">
            <LoadingState label="Checking backend health..." />
          </div>
        )}
      </section>

      <section className="space-y-4 rounded-xl border border-slate-800/80 bg-slate-900/70 p-5">
        <h3 className="text-sm font-semibold text-slate-100">
          Provider Diagnostics
        </h3>
        {error && (
          <ErrorBanner message={error} onRetry={() => void loadDiagnostics()} />
        )}
        {loading ? (
          <LoadingState label="Loading provider diagnostics..." />
        ) : providers ? (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {(['gemini', 'openrouter'] as const).map((key) => {
              const info = providers[key];
              return (
                <div
                  key={key}
                  className="rounded-lg border border-slate-800 bg-slate-950/70 p-4"
                >
                  <div className="flex items-center justify-between">
                    <p className="text-sm font-medium capitalize text-slate-200">
                      {key}
                      {providers.primary_provider === key && (
                        <span className="ml-2 rounded bg-blue-500/15 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-blue-300">
                          Primary
                        </span>
                      )}
                    </p>
                    <StatusBadge status={info.status} />
                  </div>
                  <dl className="mt-3 space-y-1.5 text-xs">
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">API Key Configured</dt>
                      <dd className="text-slate-300">
                        {info.api_key_configured ? 'Yes' : 'No'}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Model</dt>
                      <dd className="font-mono text-slate-300">
                        {info.model ?? '—'}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Live Availability</dt>
                      <dd>
                        <StatusBadge status={info.availability} />
                      </dd>
                    </div>
                    {info.last_failure_category && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-slate-500">Last Failure</dt>
                        <dd className="text-amber-300">
                          {info.last_failure_category}
                        </dd>
                      </div>
                    )}
                  </dl>
                </div>
              );
            })}
          </div>
        ) : null}
      </section>

      <div className="flex items-start gap-3 rounded-xl border border-amber-500/20 bg-amber-950/20 px-4 py-3 text-xs text-amber-200/90">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
        <p>
          Development environment notice: the backend currently has no authentication enabled.
          Do not expose this dashboard or API publicly until authentication and authorization are enforced server-side.
        </p>
      </div>
    </div>
  );
}
