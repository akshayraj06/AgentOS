import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { RefreshCw } from 'lucide-react';
import { listTasks } from '../api/tasks';
import { TERMINAL_TASK_STATUSES, type TaskStatusResponse } from '../types/api';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { LoadingState } from '../components/common/LoadingState';
import { StatusBadge } from '../components/common/StatusBadge';

function formatDate(iso: string | null): string {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

export function HistoryPage() {
  const [tasks, setTasks] = useState<TaskStatusResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadHistory = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    try {
      const res = await listTasks({ skip: 0, limit: 100 }, signal);
      setTasks(res.items.filter((t) => TERMINAL_TASK_STATUSES.has(t.status)));
      setError(null);
    } catch (err) {
      if (signal?.aborted) return;
      setError(err instanceof Error ? err.message : 'Failed to load execution history.');
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadHistory(controller.signal);
    return () => controller.abort();
  }, [loadHistory]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-slate-100">
            Execution History
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            Terminal tasks (completed, rejected, failed, cancelled) from{' '}
            <code className="rounded bg-slate-800 px-1.5 py-0.5 text-xs text-slate-300">
              GET /api/tasks
            </code>
            .
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadHistory()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </button>
      </div>

      {error && (
        <ErrorBanner message={error} onRetry={() => void loadHistory()} />
      )}

      {loading ? (
        <LoadingState label="Loading terminal task history..." />
      ) : tasks.length === 0 ? (
        <div className="rounded-xl border border-slate-800/80 bg-slate-900/50 px-6 py-12 text-center text-sm text-slate-400">
          No completed or terminal tasks yet.
        </div>
      ) : (
        <div className="space-y-3">
          {tasks.map((task) => (
            <div
              key={task.id}
              className="rounded-xl border border-slate-800/80 bg-slate-900/70 p-5"
            >
              <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0">
                  <Link
                    to={`/tasks/${encodeURIComponent(task.id)}`}
                    className="block truncate text-sm font-medium text-slate-100 hover:text-blue-300"
                  >
                    {task.user_query}
                  </Link>
                  <p className="mt-0.5 font-mono text-xs text-slate-500">
                    {task.id} · Completed {formatDate(task.completed_at)}
                  </p>
                </div>
                <StatusBadge status={task.status} />
              </div>

              {task.final_output && (
                <pre className="mt-3 max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs text-slate-300">
                  {task.final_output}
                </pre>
              )}

              {task.error_message && (
                <p className="mt-3 rounded-lg border border-red-500/30 bg-red-950/30 px-3 py-2 text-xs text-red-200">
                  {task.error_message}
                </p>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
