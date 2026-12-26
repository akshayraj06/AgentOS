import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  CheckCircle2,
  Clock,
  Layers,
  Play,
  RefreshCw,
} from 'lucide-react';
import { listTasks } from '../api/tasks';
import type { TaskStatusResponse } from '../types/api';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { LoadingState } from '../components/common/LoadingState';
import { RecentTasks } from '../components/dashboard/RecentTasks';
import { StatCard } from '../components/dashboard/StatCard';

export function DashboardPage() {
  const [tasks, setTasks] = useState<TaskStatusResponse[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadDashboard = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    try {
      const data = await listTasks({ skip: 0, limit: 100 }, signal);
      setTasks(data.items);
      setTotal(data.total);
      setError(null);
    } catch (err) {
      if (signal?.aborted) return;
      setError(err instanceof Error ? err.message : 'Failed to load dashboard data.');
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadDashboard(controller.signal);
    return () => controller.abort();
  }, [loadDashboard]);

  const runningCount = tasks.filter(
    (t) => t.status === 'running' || t.status === 'queued' || t.status === 'pending',
  ).length;
  const awaitingCount = tasks.filter((t) => t.status === 'awaiting_approval').length;
  const completedCount = tasks.filter((t) => t.status === 'completed').length;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-slate-100">
            Dashboard Overview
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            Real-time status of background Supervisor tasks and approvals.
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => void loadDashboard()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
          <Link
            to="/run"
            className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-blue-600 to-violet-600 px-4 py-2 text-xs font-medium text-white shadow-sm transition hover:from-blue-500 hover:to-violet-500"
          >
            <Play className="h-3.5 w-3.5" />
            Run Agent
          </Link>
        </div>
      </div>

      {error && (
        <ErrorBanner
          title="Backend unavailable"
          message={error}
          onRetry={() => void loadDashboard()}
        />
      )}

      {loading ? (
        <LoadingState label="Loading task metrics..." />
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <StatCard
              label="Total Tasks"
              value={error ? '—' : total}
              icon={Layers}
              accent="blue"
            />
            <StatCard
              label="Running Tasks"
              value={error ? '—' : runningCount}
              icon={Activity}
              accent="violet"
              subtitle="Pending, queued, or running"
            />
            <StatCard
              label="Awaiting Approval"
              value={error ? '—' : awaitingCount}
              icon={Clock}
              accent="amber"
            />
            <StatCard
              label="Completed Tasks"
              value={error ? '—' : completedCount}
              icon={CheckCircle2}
              accent="emerald"
            />
          </div>

          {!error && <RecentTasks tasks={tasks.slice(0, 8)} />}
        </>
      )}
    </div>
  );
}
