import { useState, type FormEvent } from 'react';
import { Link } from 'react-router-dom';
import { Loader2, Play, ShieldCheck } from 'lucide-react';
import { submitSupervisorTask } from '../api/tasks';
import type { TaskSubmitResponse } from '../types/api';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { StatusBadge } from '../components/common/StatusBadge';
import { useTaskPolling } from '../hooks/useTaskPolling';

export function RunAgentPage() {
  const [query, setQuery] = useState('');
  const [requireApproval, setRequireApproval] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [submitted, setSubmitted] = useState<TaskSubmitResponse | null>(null);

  const { task: polledTask, isPolling, error: pollError } = useTaskPolling({
    taskId: submitted?.task_id ?? null,
    intervalMs: 4000,
    enabled: submitted !== null,
  });

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const cleaned = query.trim();
    if (!cleaned) {
      setValidationError('Please enter a task query before submitting.');
      return;
    }
    setValidationError(null);
    setSubmitError(null);
    setSubmitting(true);
    try {
      const response = await submitSupervisorTask({
        query: cleaned,
        require_approval: requireApproval,
      });
      setSubmitted(response);
      setQuery('');
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : 'Failed to submit task.');
    } finally {
      setSubmitting(false);
    }
  };

  const currentStatus = polledTask?.status ?? submitted?.status;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold tracking-tight text-slate-100">
          Run Agent
        </h2>
        <p className="mt-1 text-sm text-slate-400">
          Queue a background Supervisor multi-agent workflow via{' '}
          <code className="rounded bg-slate-800 px-1.5 py-0.5 text-xs text-slate-300">
            POST /api/tasks/supervisor
          </code>
          .
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="space-y-5 rounded-xl border border-slate-800/80 bg-slate-900/70 p-6"
      >
        <div>
          <label
            htmlFor="task-query"
            className="block text-sm font-medium text-slate-200"
          >
            Task Query
          </label>
          <textarea
            id="task-query"
            rows={4}
            maxLength={4000}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              if (validationError) setValidationError(null);
            }}
            placeholder="Describe the research, analysis, or report you want AgentOS to execute..."
            className="mt-2 w-full rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
          />
          {validationError && (
            <p className="mt-1.5 text-xs text-red-400">{validationError}</p>
          )}
        </div>

        <label className="flex cursor-pointer items-start gap-3 rounded-lg border border-slate-800 bg-slate-950/60 p-3.5 transition hover:border-slate-700">
          <input
            type="checkbox"
            checked={requireApproval}
            onChange={(e) => setRequireApproval(e.target.checked)}
            className="mt-0.5 h-4 w-4 rounded border-slate-600 bg-slate-900 text-blue-500 focus:ring-blue-500"
          />
          <div>
            <span className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-200">
              <ShieldCheck className="h-4 w-4 text-amber-400" />
              Require human approval (HITL)
            </span>
            <p className="mt-0.5 text-xs text-slate-400">
              Pause the workflow at <code className="text-slate-300">awaiting_approval</code>{' '}
              using durable PostgreSQL checkpoints before finalizing output.
            </p>
          </div>
        </label>

        {submitError && <ErrorBanner title="Submission failed" message={submitError} />}

        <div className="flex items-center justify-end">
          <button
            type="submit"
            disabled={submitting}
            className="inline-flex items-center gap-2 rounded-lg bg-gradient-to-r from-blue-600 to-violet-600 px-5 py-2.5 text-sm font-medium text-white shadow-sm transition hover:from-blue-500 hover:to-violet-500 disabled:opacity-60"
          >
            {submitting ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4" />
            )}
            {submitting ? 'Submitting...' : 'Submit Task'}
          </button>
        </div>
      </form>

      {submitted && (
        <div className="space-y-3 rounded-xl border border-blue-500/30 bg-slate-900/70 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-100">
              Task Submitted
            </h3>
            <div className="flex items-center gap-2">
              {isPolling && (
                <span className="inline-flex items-center gap-1 text-xs text-blue-300">
                  <Loader2 className="h-3 w-3 animate-spin" />
                  Polling
                </span>
              )}
              {currentStatus && <StatusBadge status={currentStatus} />}
            </div>
          </div>

          <dl className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
            <div>
              <dt className="text-slate-500">Task ID</dt>
              <dd className="mt-0.5 font-mono text-slate-200">{submitted.task_id}</dd>
            </div>
            <div>
              <dt className="text-slate-500">Celery Task ID</dt>
              <dd className="mt-0.5 font-mono text-slate-200">
                {submitted.celery_task_id}
              </dd>
            </div>
          </dl>

          {pollError && (
            <ErrorBanner title="Polling error" message={pollError} />
          )}

          {polledTask?.final_output && (
            <div className="rounded-lg border border-slate-800 bg-slate-950 p-3.5">
              <p className="mb-1 text-xs font-medium text-slate-400">Final Output</p>
              <pre className="whitespace-pre-wrap break-words text-xs text-slate-200">
                {polledTask.final_output}
              </pre>
            </div>
          )}

          {polledTask?.error_message && (
            <div className="rounded-lg border border-red-500/30 bg-red-950/30 p-3 text-xs text-red-200">
              {polledTask.error_message}
            </div>
          )}

          <div className="flex items-center gap-4 pt-1 text-xs">
            <Link
              to={`/tasks/${encodeURIComponent(submitted.task_id)}`}
              className="text-blue-400 hover:underline"
            >
              Open Task Details →
            </Link>
            <Link to="/tasks" className="text-slate-400 hover:text-slate-200 hover:underline">
              View all Tasks
            </Link>
            {currentStatus === 'awaiting_approval' && (
              <Link to="/approvals" className="text-amber-400 hover:underline">
                Review in Approvals →
              </Link>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
