import { useCallback, useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { RefreshCw } from 'lucide-react';
import { listTasks } from '../api/tasks';
import type { TaskStatus, TaskStatusResponse } from '../types/api';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { LoadingState } from '../components/common/LoadingState';
import { StatusBadge } from '../components/common/StatusBadge';

const STATUS_FILTERS: Array<{ label: string; value: TaskStatus | 'all' }> = [
  { label: 'All', value: 'all' },
  { label: 'Pending', value: 'pending' },
  { label: 'Queued', value: 'queued' },
  { label: 'Running', value: 'running' },
  { label: 'Awaiting Approval', value: 'awaiting_approval' },
  { label: 'Completed', value: 'completed' },
  { label: 'Rejected', value: 'rejected' },
  { label: 'Failed', value: 'failed' },
  { label: 'Cancelled', value: 'cancelled' },
];

function formatDate(iso: string | null): string {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

export function TasksPage() {
  const navigate = useNavigate();
  const [filter, setFilter] = useState<TaskStatus | 'all'>('all');
  const [tasks, setTasks] = useState<TaskStatusResponse[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadTasks = useCallback(
    async (statusFilter: TaskStatus | 'all', signal?: AbortSignal) => {
      setLoading(true);
      try {
        const res = await listTasks(
          {
            status: statusFilter === 'all' ? undefined : statusFilter,
            skip: 0,
            limit: 50,
          },
          signal,
        );
        setTasks(res.items);
        setTotal(res.total);
        setError(null);
      } catch (err) {
        if (signal?.aborted) return;
        setError(err instanceof Error ? err.message : 'Failed to load tasks.');
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadTasks(filter, controller.signal);
    return () => controller.abort();
  }, [filter, loadTasks]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-slate-100">
            Tasks
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            Durable PostgreSQL task records ({total} total). Select a task to inspect details.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadTasks(filter)}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </button>
      </div>

      <div className="flex flex-wrap gap-2">
        {STATUS_FILTERS.map((opt) => (
          <button
            key={opt.value}
            type="button"
            onClick={() => setFilter(opt.value)}
            className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
              filter === opt.value
                ? 'border-blue-500/40 bg-blue-500/15 text-blue-300'
                : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200'
            }`}
          >
            {opt.label}
          </button>
        ))}
      </div>

      {error && (
        <ErrorBanner message={error} onRetry={() => void loadTasks(filter)} />
      )}

      {loading ? (
        <LoadingState label="Fetching tasks..." />
      ) : tasks.length === 0 ? (
        <div className="rounded-xl border border-slate-800/80 bg-slate-900/50 px-6 py-12 text-center text-sm text-slate-400">
          No tasks found for the selected filter.
        </div>
      ) : (
        <div className="overflow-x-auto rounded-xl border border-slate-800/80 bg-slate-900/70">
          <table className="min-w-full divide-y divide-slate-800/80 text-left text-sm">
            <thead className="bg-slate-900/90 text-xs uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-4 py-3 font-medium">Task</th>
                <th className="px-4 py-3 font-medium">Status</th>
                <th className="px-4 py-3 font-medium">Attempts</th>
                <th className="px-4 py-3 font-medium">Created</th>
                <th className="px-4 py-3 font-medium">Updated</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {tasks.map((task) => (
                <tr
                  key={task.id}
                  onClick={() => navigate(`/tasks/${encodeURIComponent(task.id)}`)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      navigate(`/tasks/${encodeURIComponent(task.id)}`);
                    }
                  }}
                  tabIndex={0}
                  role="link"
                  aria-label={`View task ${task.id}`}
                  className="cursor-pointer transition hover:bg-slate-800/40 focus:bg-slate-800/40 focus:outline-none focus:ring-1 focus:ring-inset focus:ring-blue-500/50"
                >
                  <td className="max-w-md px-4 py-3">
                    <Link
                      to={`/tasks/${encodeURIComponent(task.id)}`}
                      onClick={(e) => e.stopPropagation()}
                      className="block truncate font-medium text-slate-200 hover:text-blue-300"
                    >
                      {task.user_query}
                    </Link>
                    <p className="mt-0.5 font-mono text-xs text-slate-500">
                      {task.id}
                    </p>
                    {task.error_message && (
                      <p className="mt-1 truncate text-xs text-red-400">
                        {task.error_message}
                      </p>
                    )}
                  </td>
                  <td className="px-4 py-3 whitespace-nowrap">
                    <StatusBadge status={task.status} />
                  </td>
                  <td className="tabular-nums px-4 py-3 text-slate-300">
                    {task.attempt_count}
                  </td>
                  <td className="px-4 py-3 whitespace-nowrap text-xs text-slate-400">
                    {formatDate(task.created_at)}
                  </td>
                  <td className="px-4 py-3 whitespace-nowrap text-xs text-slate-400">
                    {formatDate(task.updated_at)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
