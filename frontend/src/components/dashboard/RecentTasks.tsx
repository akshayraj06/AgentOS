import { Link } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';
import type { TaskStatusResponse } from '../../types/api';
import { StatusBadge } from '../common/StatusBadge';

export interface RecentTasksProps {
  tasks: TaskStatusResponse[];
}

function formatDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString();
}

export function RecentTasks({ tasks }: RecentTasksProps) {
  return (
    <div className="rounded-xl border border-slate-800/80 bg-slate-900/70">
      <div className="flex items-center justify-between border-b border-slate-800/80 px-5 py-4">
        <h2 className="text-sm font-semibold text-slate-100">Recent Tasks</h2>
        <Link
          to="/tasks"
          className="inline-flex items-center gap-1 text-xs font-medium text-blue-400 hover:text-blue-300"
        >
          View all
          <ArrowRight className="h-3.5 w-3.5" />
        </Link>
      </div>

      {tasks.length === 0 ? (
        <div className="px-5 py-10 text-center text-sm text-slate-400">
          No tasks recorded yet. Submit a workflow from{' '}
          <Link to="/run" className="text-blue-400 hover:underline">
            Run Agent
          </Link>
          .
        </div>
      ) : (
        <div className="divide-y divide-slate-800/70">
          {tasks.map((task) => (
            <Link
              key={task.id}
              to={`/tasks/${encodeURIComponent(task.id)}`}
              className="flex flex-col gap-2 px-5 py-3.5 transition hover:bg-slate-800/40 sm:flex-row sm:items-center sm:justify-between"
            >
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-medium text-slate-200">
                  {task.user_query}
                </p>
                <p className="mt-0.5 font-mono text-xs text-slate-500">
                  {task.id} · {formatDate(task.created_at)}
                </p>
              </div>
              <div className="shrink-0">
                <StatusBadge status={task.status} />
              </div>
            </Link>
          ))}
        </div>
      )}
    </div>
  );
}
