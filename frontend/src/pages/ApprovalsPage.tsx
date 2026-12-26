import { useCallback, useEffect, useState } from 'react';
import { Link, useOutletContext } from 'react-router-dom';
import {
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Loader2,
  RefreshCw,
  XCircle,
} from 'lucide-react';
import { getApproval, listApprovals } from '../api/approvals';
import { submitTaskDecision } from '../api/tasks';
import { ApiError } from '../api/client';
import type {
  ApprovalDecision,
  ApprovalRequestDetail,
  ApprovalRequestResponse,
  ApprovalStatus,
} from '../types/api';
import type { AppLayoutOutletContext } from '../components/layout/AppLayout';
import { useAuth } from '../context/AuthContext';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { LoadingState } from '../components/common/LoadingState';
import { StatusBadge } from '../components/common/StatusBadge';

const STATUS_FILTERS: Array<{ label: string; value: ApprovalStatus | 'all' }> = [
  { label: 'All', value: 'all' },
  { label: 'Pending', value: 'pending' },
  { label: 'Approved', value: 'approved' },
  { label: 'Rejected', value: 'rejected' },
  { label: 'Expired', value: 'expired' },
  { label: 'Cancelled', value: 'cancelled' },
];

function formatDate(iso: string | null): string | null {
  if (!iso) return null;
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

export function ApprovalsPage() {
  const { refreshPendingCount } = useOutletContext<AppLayoutOutletContext>();
  const { user, loading: authLoading } = useAuth();
  const canDecide =
    !authLoading && (user?.role === 'approver' || user?.role === 'admin');
  const [filter, setFilter] = useState<ApprovalStatus | 'all'>('all');
  const [approvals, setApprovals] = useState<ApprovalRequestResponse[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<ApprovalRequestDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  const [confirmDecision, setConfirmDecision] = useState<{
    approvalId: string;
    taskId: string;
    decision: ApprovalDecision;
  } | null>(null);
  const [decisionNote, setDecisionNote] = useState('');
  const [submittingId, setSubmittingId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionSuccess, setActionSuccess] = useState<string | null>(null);

  const loadApprovals = useCallback(
    async (statusFilter: ApprovalStatus | 'all', signal?: AbortSignal) => {
      setLoading(true);
      try {
        const res = await listApprovals(
          {
            status: statusFilter === 'all' ? undefined : statusFilter,
            skip: 0,
            limit: 50,
          },
          signal,
        );
        setApprovals(res.items);
        setTotal(res.total);
        setError(null);
      } catch (err) {
        if (signal?.aborted) return;
        setError(err instanceof Error ? err.message : 'Failed to load approvals.');
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadApprovals(filter, controller.signal);
    return () => controller.abort();
  }, [filter, loadApprovals]);

  const loadDetail = useCallback(async (approvalId: string) => {
    setDetailLoading(true);
    setDetailError(null);
    try {
      const data = await getApproval(approvalId);
      setDetail(data);
    } catch (err) {
      setDetail(null);
      setDetailError(
        err instanceof Error ? err.message : 'Failed to load approval details.',
      );
    } finally {
      setDetailLoading(false);
    }
  }, []);

  const handleToggleDetail = (approvalId: string) => {
    if (expandedId === approvalId) {
      setExpandedId(null);
      setDetail(null);
      setDetailError(null);
      return;
    }
    setExpandedId(approvalId);
    void loadDetail(approvalId);
  };

  const handleSubmitDecision = async () => {
    if (!confirmDecision || submittingId) return;
    const { approvalId, taskId, decision } = confirmDecision;
    setSubmittingId(approvalId);
    setActionError(null);
    setActionSuccess(null);
    try {
      const res = await submitTaskDecision(taskId, {
        approval_id: approvalId,
        decision,
        decision_note: decisionNote.trim() || null,
      });
      setActionSuccess(res.message);
      setConfirmDecision(null);
      setDecisionNote('');
      if (expandedId === approvalId) {
        await loadDetail(approvalId);
      }
      await loadApprovals(filter);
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
          err instanceof Error ? err.message : 'Failed to submit approval decision.',
        );
      }
    } finally {
      setSubmittingId(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-slate-100">
            Approvals Inbox
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            Human-in-the-loop approval requests ({total} total). Backend authorization is enforced server-side.
          </p>
        </div>
        <button
          type="button"
          onClick={() => {
            void loadApprovals(filter);
            refreshPendingCount();
          }}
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

      {actionError && <ErrorBanner title="Decision failed" message={actionError} />}
      {actionSuccess && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/30 px-4 py-3 text-xs text-emerald-200">
          {actionSuccess}
        </div>
      )}
      {error && (
        <ErrorBanner message={error} onRetry={() => void loadApprovals(filter)} />
      )}

      {loading ? (
        <LoadingState label="Loading approval requests..." />
      ) : approvals.length === 0 ? (
        <div className="rounded-xl border border-slate-800/80 bg-slate-900/50 px-6 py-12 text-center text-sm text-slate-400">
          No approval requests found for the selected filter.
        </div>
      ) : (
        <div className="space-y-3">
          {approvals.map((item) => {
            const isExpanded = expandedId === item.id;
            const isConfirming = confirmDecision?.approvalId === item.id;
            const isSubmitting = submittingId === item.id;
            const activeDetail = isExpanded && detail?.id === item.id ? detail : null;

            return (
              <div
                key={item.id}
                className="rounded-xl border border-slate-800/80 bg-slate-900/70 p-5"
              >
                <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                  <div className="min-w-0">
                    <p className="text-sm font-medium text-slate-100">
                      {item.action_summary}
                    </p>
                    <p className="mt-0.5 text-xs text-slate-400">
                      Step:{' '}
                      <span className="font-mono text-slate-300">
                        {item.approval_step}
                      </span>
                      {' · '}Agent:{' '}
                      <span className="text-slate-300">
                        {item.requested_by_agent}
                      </span>
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <StatusBadge status={item.status} />
                    <button
                      type="button"
                      onClick={() => handleToggleDetail(item.id)}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1 text-xs font-medium text-slate-300 hover:bg-slate-800"
                      aria-expanded={isExpanded}
                    >
                      {isExpanded ? (
                        <>
                          Hide <ChevronUp className="h-3.5 w-3.5" />
                        </>
                      ) : (
                        <>
                          Details <ChevronDown className="h-3.5 w-3.5" />
                        </>
                      )}
                    </button>
                  </div>
                </div>

                <dl className="mt-3 grid grid-cols-1 gap-2 border-t border-slate-800/70 pt-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
                  <div>
                    <dt className="text-slate-500">Approval ID</dt>
                    <dd className="mt-0.5 truncate font-mono text-slate-300">
                      {item.id}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Task ID</dt>
                    <dd className="mt-0.5 truncate">
                      <Link
                        to={`/tasks/${encodeURIComponent(item.task_id)}`}
                        className="font-mono text-blue-400 hover:underline"
                      >
                        {item.task_id}
                      </Link>
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Created</dt>
                    <dd className="mt-0.5 text-slate-300">
                      {formatDate(item.created_at) ?? '—'}
                    </dd>
                  </div>
                  {formatDate(item.decided_at) && (
                    <div>
                      <dt className="text-slate-500">Decided</dt>
                      <dd className="mt-0.5 text-slate-300">
                        {formatDate(item.decided_at)}
                      </dd>
                    </div>
                  )}
                </dl>

                {item.status === 'pending' && (
                  <div className="mt-4 border-t border-slate-800/70 pt-3">
                    {authLoading ? null : !canDecide ? (
                      <p className="rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs text-slate-400">
                        You can view this approval, but only an approver or administrator can approve or reject it.
                      </p>
                    ) : isConfirming ? (
                      <div className="space-y-2.5 rounded-lg border border-slate-700 bg-slate-950/80 p-3.5">
                        <p className="text-xs font-medium text-slate-200">
                          Confirm{' '}
                          <span
                            className={
                              confirmDecision.decision === 'approved'
                                ? 'text-emerald-300'
                                : 'text-rose-300'
                            }
                          >
                            {confirmDecision.decision === 'approved'
                              ? 'approval'
                              : 'rejection'}
                          </span>
                          ?
                        </p>
                        <textarea
                          rows={2}
                          maxLength={2000}
                          value={decisionNote}
                          onChange={(e) => setDecisionNote(e.target.value)}
                          placeholder="Optional decision note..."
                          disabled={isSubmitting}
                          className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
                        />
                        <div className="flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            disabled={isSubmitting}
                            onClick={() => void handleSubmitDecision()}
                            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-medium text-white transition disabled:opacity-60 ${
                              confirmDecision.decision === 'approved'
                                ? 'bg-emerald-600 hover:bg-emerald-500'
                                : 'bg-rose-600 hover:bg-rose-500'
                            }`}
                          >
                            {isSubmitting && (
                              <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            )}
                            Confirm{' '}
                            {confirmDecision.decision === 'approved'
                              ? 'Approve'
                              : 'Reject'}
                          </button>
                          <button
                            type="button"
                            disabled={isSubmitting}
                            onClick={() => {
                              setConfirmDecision(null);
                              setActionError(null);
                            }}
                            className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-800"
                          >
                            Cancel
                          </button>
                        </div>
                      </div>
                    ) : (
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          disabled={Boolean(submittingId)}
                          onClick={() => {
                            setActionError(null);
                            setActionSuccess(null);
                            setConfirmDecision({
                              approvalId: item.id,
                              taskId: item.task_id,
                              decision: 'approved',
                            });
                          }}
                          className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-medium text-white transition hover:bg-emerald-500 focus:outline-none focus:ring-2 focus:ring-emerald-400 disabled:opacity-50"
                          aria-label={`Approve request ${item.id}`}
                        >
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          Approve
                        </button>
                        <button
                          type="button"
                          disabled={Boolean(submittingId)}
                          onClick={() => {
                            setActionError(null);
                            setActionSuccess(null);
                            setConfirmDecision({
                              approvalId: item.id,
                              taskId: item.task_id,
                              decision: 'rejected',
                            });
                          }}
                          className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-1.5 text-xs font-medium text-white transition hover:bg-rose-500 focus:outline-none focus:ring-2 focus:ring-rose-400 disabled:opacity-50"
                          aria-label={`Reject request ${item.id}`}
                        >
                          <XCircle className="h-3.5 w-3.5" />
                          Reject
                        </button>
                      </div>
                    )}
                  </div>
                )}

                {isExpanded && (
                  <div className="mt-4 space-y-3 border-t border-slate-800/70 pt-4">
                    {detailLoading ? (
                      <LoadingState label="Loading approval detail..." />
                    ) : detailError ? (
                      <ErrorBanner
                        message={detailError}
                        onRetry={() => void loadDetail(item.id)}
                      />
                    ) : activeDetail ? (
                      <>
                        {activeDetail.decision_note && (
                          <div className="text-xs">
                            <p className="font-medium text-slate-400">
                              Decision Note
                            </p>
                            <p className="mt-1 rounded-lg border border-slate-800 bg-slate-950 p-3 text-slate-200">
                              {activeDetail.decision_note}
                            </p>
                          </div>
                        )}
                        <div className="text-xs">
                          <p className="font-medium text-slate-400">
                            Sanitized Action Payload
                          </p>
                          <pre className="mt-1 max-h-60 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-slate-800 bg-slate-950 p-3 text-slate-300">
                            {JSON.stringify(activeDetail.action_payload, null, 2)}
                          </pre>
                        </div>
                      </>
                    ) : null}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
