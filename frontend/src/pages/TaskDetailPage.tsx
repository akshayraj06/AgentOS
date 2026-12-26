import { useState } from 'react';
import { Link, useOutletContext, useParams } from 'react-router-dom';
import {
  ArrowLeft,
  CheckCircle2,
  Loader2,
  RefreshCw,
  ShieldCheck,
  XCircle,
} from 'lucide-react';
import { submitTaskDecision } from '../api/tasks';
import { ApiError } from '../api/client';
import type { ApprovalDecision } from '../types/api';
import { useTaskPolling } from '../hooks/useTaskPolling';
import type { AppLayoutOutletContext } from '../components/layout/AppLayout';
import { useAuth } from '../context/AuthContext';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { LoadingState } from '../components/common/LoadingState';
import { StatusBadge } from '../components/common/StatusBadge';
import { TaskLifecycle } from '../components/common/TaskLifecycle';

function formatTimestamp(iso: string | null): string | null {
  if (!iso) return null;
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

export function TaskDetailPage() {
  const { taskId } = useParams<{ taskId: string }>();
  const { refreshPendingCount } = useOutletContext<AppLayoutOutletContext>();
  const { user, loading: authLoading } = useAuth();
  const canDecide =
    !authLoading && (user?.role === 'approver' || user?.role === 'admin');
  const { task, loading, error, isPolling, refresh } = useTaskPolling({
    taskId: taskId ?? null,
    intervalMs: 4000,
    enabled: Boolean(taskId),
  });

  const [pendingDecision, setPendingDecision] = useState<ApprovalDecision | null>(null);
  const [decisionNote, setDecisionNote] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionSuccess, setActionSuccess] = useState<string | null>(null);

  const handleConfirmDecision = async () => {
    if (!task || !pendingDecision || submitting) return;
    setSubmitting(true);
    setActionError(null);
    setActionSuccess(null);
    try {
      const res = await submitTaskDecision(task.id, {
        decision: pendingDecision,
        decision_note: decisionNote.trim() || null,
      });
      setActionSuccess(res.message);
      setPendingDecision(null);
      setDecisionNote('');
      refresh();
      refreshPendingCount();
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 409) {
          setActionError(`Conflict: ${err.message}`);
        } else if (err.status === 401 || err.status === 403) {
          setActionError(`Authorization required: ${err.message}`);
        } else {
          setActionError(err.message);
        }
      } else {
        setActionError(
          err instanceof Error ? err.message : 'Failed to submit decision.',
        );
      }
    } finally {
      setSubmitting(false);
    }
  };

  if (!taskId) {
    return (
      <div className="space-y-4">
        <ErrorBanner title="Invalid task ID" message="No task ID was provided." />
        <Link to="/tasks" className="inline-flex items-center gap-1.5 text-sm text-blue-400 hover:underline">
          <ArrowLeft className="h-4 w-4" />
          Back to Tasks
        </Link>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="space-y-1">
          <Link
            to="/tasks"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-400 transition hover:text-slate-200"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to Tasks
          </Link>
          <h2 className="text-xl font-semibold tracking-tight text-slate-100">
            Task Details
          </h2>
          <p className="font-mono text-xs text-slate-500">{taskId}</p>
        </div>

        <div className="flex items-center gap-2.5">
          {isPolling && (
            <span className="inline-flex items-center gap-1.5 text-xs text-blue-300">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Auto-refreshing
            </span>
          )}
          <button
            type="button"
            onClick={refresh}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>
      </div>

      {loading && !task ? (
        <LoadingState label="Loading task details..." />
      ) : error && !task ? (
        <ErrorBanner title="Could not load task" message={error} onRetry={refresh} />
      ) : task ? (
        <>
          {error && (
            <ErrorBanner title="Refresh failed" message={error} onRetry={refresh} />
          )}

          <TaskLifecycle status={task.status} startedAt={task.started_at} />

          <section className="space-y-4 rounded-xl border border-slate-800/80 bg-slate-900/70 p-6">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="min-w-0 flex-1">
                <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                  User Query
                </p>
                <p className="mt-1 whitespace-pre-wrap break-words text-base font-medium text-slate-100">
                  {task.user_query}
                </p>
              </div>
              <StatusBadge status={task.status} />
            </div>

            <dl className="grid grid-cols-1 gap-4 border-t border-slate-800/80 pt-4 text-xs sm:grid-cols-2 lg:grid-cols-3">
              <div>
                <dt className="text-slate-500">Task ID</dt>
                <dd className="mt-0.5 break-all font-mono text-slate-200">{task.id}</dd>
              </div>
              <div>
                <dt className="text-slate-500">Attempt Count</dt>
                <dd className="tabular-nums mt-0.5 text-slate-200">{task.attempt_count}</dd>
              </div>
              <div>
                <dt className="text-slate-500">Created At</dt>
                <dd className="mt-0.5 text-slate-200">
                  {formatTimestamp(task.created_at) ?? '—'}
                </dd>
              </div>
              {formatTimestamp(task.started_at) && (
                <div>
                  <dt className="text-slate-500">Started At</dt>
                  <dd className="mt-0.5 text-slate-200">
                    {formatTimestamp(task.started_at)}
                  </dd>
                </div>
              )}
              {formatTimestamp(task.updated_at) && (
                <div>
                  <dt className="text-slate-500">Updated At</dt>
                  <dd className="mt-0.5 text-slate-200">
                    {formatTimestamp(task.updated_at)}
                  </dd>
                </div>
              )}
              {formatTimestamp(task.completed_at) && (
                <div>
                  <dt className="text-slate-500">Completed At</dt>
                  <dd className="mt-0.5 text-slate-200">
                    {formatTimestamp(task.completed_at)}
                  </dd>
                </div>
              )}
              {task.conversation_id && (
                <div>
                  <dt className="text-slate-500">Conversation ID</dt>
                  <dd className="mt-0.5 break-all font-mono text-slate-300">
                    {task.conversation_id}
                  </dd>
                </div>
              )}
              {task.celery_task_id && (
                <div>
                  <dt className="text-slate-500">Celery Task ID</dt>
                  <dd className="mt-0.5 break-all font-mono text-slate-300">
                    {task.celery_task_id}
                  </dd>
                </div>
              )}
            </dl>
          </section>

          {task.status === 'awaiting_approval' && (
            <section className="space-y-4 rounded-xl border border-amber-500/30 bg-amber-950/15 p-6">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <ShieldCheck className="h-4 w-4 text-amber-400" />
                  <h3 className="text-sm font-semibold text-amber-200">
                    Human Approval Required
                  </h3>
                </div>
                <Link
                  to="/approvals"
                  className="text-xs font-medium text-amber-300 hover:underline"
                >
                  Open Approvals Inbox →
                </Link>
              </div>
              <p className="text-xs text-slate-300">
                Submits directly to{' '}
                <code className="rounded bg-slate-900 px-1.5 py-0.5 text-slate-200">
                  POST /api/tasks/{task.id}/decision
                </code>
                . Decisions are validated by the backend authorization hook.
              </p>

              {actionError && (
                <ErrorBanner title="Decision failed" message={actionError} />
              )}
              {actionSuccess && (
                <div className="rounded-lg border border-emerald-500/30 bg-emerald-950/30 px-4 py-2.5 text-xs text-emerald-200">
                  {actionSuccess}
                </div>
              )}

              {authLoading ? null : !canDecide ? (
                <p className="rounded-lg border border-slate-800 bg-slate-950/70 px-3.5 py-2.5 text-xs text-slate-300">
                  You can view this approval, but only an approver or administrator can approve or reject it.
                </p>
              ) : pendingDecision ? (
                <div className="space-y-3 rounded-lg border border-slate-700 bg-slate-950/80 p-4">
                  <p className="text-xs font-medium text-slate-200">
                    Confirm{' '}
                    <span
                      className={
                        pendingDecision === 'approved'
                          ? 'text-emerald-300'
                          : 'text-rose-300'
                      }
                    >
                      {pendingDecision === 'approved' ? 'approval' : 'rejection'}
                    </span>{' '}
                    for this task?
                  </p>
                  <textarea
                    rows={2}
                    maxLength={2000}
                    value={decisionNote}
                    onChange={(e) => setDecisionNote(e.target.value)}
                    placeholder="Optional decision note..."
                    disabled={submitting}
                    className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
                  />
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      disabled={submitting}
                      onClick={() => void handleConfirmDecision()}
                      className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-medium text-white transition disabled:opacity-60 ${
                        pendingDecision === 'approved'
                          ? 'bg-emerald-600 hover:bg-emerald-500'
                          : 'bg-rose-600 hover:bg-rose-500'
                      }`}
                    >
                      {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                      Confirm {pendingDecision === 'approved' ? 'Approve' : 'Reject'}
                    </button>
                    <button
                      type="button"
                      disabled={submitting}
                      onClick={() => {
                        setPendingDecision(null);
                        setActionError(null);
                      }}
                      className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-800"
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              ) : (
                <div className="flex flex-wrap items-center gap-2.5">
                  <button
                    type="button"
                    disabled={submitting}
                    onClick={() => {
                      setActionError(null);
                      setPendingDecision('approved');
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-medium text-white transition hover:bg-emerald-500 focus:outline-none focus:ring-2 focus:ring-emerald-400"
                    aria-label="Approve task"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    Approve
                  </button>
                  <button
                    type="button"
                    disabled={submitting}
                    onClick={() => {
                      setActionError(null);
                      setPendingDecision('rejected');
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-4 py-2 text-xs font-medium text-white transition hover:bg-rose-500 focus:outline-none focus:ring-2 focus:ring-rose-400"
                    aria-label="Reject task"
                  >
                    <XCircle className="h-3.5 w-3.5" />
                    Reject
                  </button>
                </div>
              )}
            </section>
          )}

          {task.error_message && (
            <section className="rounded-xl border border-red-500/30 bg-red-950/30 p-5">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-red-300">
                Error Message
              </h3>
              <p className="mt-2 whitespace-pre-wrap break-words text-sm text-red-200">
                {task.error_message}
              </p>
            </section>
          )}

          {task.final_output && (
            <section className="rounded-xl border border-slate-800/80 bg-slate-900/70 p-6">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Final Output
              </h3>
              <pre className="mt-3 max-h-[32rem] overflow-auto whitespace-pre-wrap break-words rounded-lg border border-slate-800 bg-slate-950 p-4 text-sm leading-relaxed text-slate-200">
                {task.final_output}
              </pre>
            </section>
          )}
        </>
      ) : null}
    </div>
  );
}
