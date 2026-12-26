import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Outlet, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import * as authApi from '../api/auth';
import { ApiError } from '../api/client';
import * as tasksApi from '../api/tasks';
import { AuthProvider } from '../context/AuthContext';
import { TaskDetailPage } from '../pages/TaskDetailPage';
import type { AuthUser, TaskStatusResponse, UserRole } from '../types/api';

const NOTICE_TEXT =
  'You can view this approval, but only an approver or administrator can approve or reject it.';

function makeUser(role: UserRole): AuthUser {
  return {
    id: `00000000-0000-0000-0000-00000000020${role === 'user' ? '1' : role === 'approver' ? '2' : '3'}`,
    email: `${role}@example.com`,
    role,
    is_active: true,
    created_at: '2026-12-26T00:00:00Z',
  };
}

const waitingTask: TaskStatusResponse = {
  id: 'task-300',
  conversation_id: null,
  user_query: 'Draft a concise summary of task queues.',
  status: 'awaiting_approval',
  final_output: null,
  celery_task_id: 'cel-300',
  error_message: null,
  attempt_count: 1,
  started_at: '2026-12-26T00:00:00Z',
  completed_at: null,
  created_at: '2026-12-26T00:00:00Z',
  updated_at: '2026-12-26T00:00:00Z',
};

function renderTaskDetail(refreshPendingCount = vi.fn()) {
  render(
    <AuthProvider>
      <MemoryRouter initialEntries={[`/tasks/${waitingTask.id}`]}>
        <Routes>
          <Route
            element={
              <Outlet
                context={{
                  health: null,
                  healthError: null,
                  refreshHealth: vi.fn(),
                  pendingApprovalCount: 1,
                  refreshPendingCount,
                }}
              />
            }
          >
            <Route path="/tasks/:taskId" element={<TaskDetailPage />} />
          </Route>
        </Routes>
      </MemoryRouter>
    </AuthProvider>,
  );
  return { refreshPendingCount };
}

describe('TaskDetailPage role-aware UX', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('hides decision controls and displays notice for role user while keeping task info visible', async () => {
    vi.spyOn(authApi, 'getCurrentUser').mockResolvedValueOnce(makeUser('user'));
    vi.spyOn(tasksApi, 'getTask').mockResolvedValueOnce(waitingTask);

    renderTaskDetail();

    await waitFor(() => {
      expect(
        screen.getByText('Draft a concise summary of task queues.'),
      ).toBeInTheDocument();
    });
    expect(screen.getByText(NOTICE_TEXT)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Approve task' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Reject task' })).not.toBeInTheDocument();
  });

  it('allows approver to approve task, submit payload, and refresh pending count', async () => {
    const user = userEvent.setup();
    vi.spyOn(authApi, 'getCurrentUser').mockResolvedValueOnce(makeUser('approver'));
    vi.spyOn(tasksApi, 'getTask').mockResolvedValue(waitingTask);
    const submitSpy = vi
      .spyOn(tasksApi, 'submitTaskDecision')
      .mockResolvedValueOnce({
        task_id: waitingTask.id,
        approval_id: 'appr-300',
        decision: 'approved',
        status: 'awaiting_approval',
        celery_task_id: 'cel-resume',
        message: 'Approval recorded; background workflow resume queued.',
        updated_at: '2026-12-26T00:01:00Z',
      });

    const { refreshPendingCount } = renderTaskDetail();

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Approve task' })).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: 'Approve task' }));
    await user.type(
      screen.getByPlaceholderText('Optional decision note...'),
      'Verified output.',
    );
    await user.click(screen.getByRole('button', { name: 'Confirm Approve' }));

    await waitFor(() => {
      expect(
        screen.getByText('Approval recorded; background workflow resume queued.'),
      ).toBeInTheDocument();
    });
    expect(submitSpy).toHaveBeenCalledWith(waitingTask.id, {
      decision: 'approved',
      decision_note: 'Verified output.',
    });
    expect(refreshPendingCount).toHaveBeenCalledTimes(1);
  });

  it('allows admin to confirm rejection and submit rejected decision', async () => {
    const user = userEvent.setup();
    vi.spyOn(authApi, 'getCurrentUser').mockResolvedValueOnce(makeUser('admin'));
    vi.spyOn(tasksApi, 'getTask').mockResolvedValue(waitingTask);
    const submitSpy = vi
      .spyOn(tasksApi, 'submitTaskDecision')
      .mockResolvedValueOnce({
        task_id: waitingTask.id,
        approval_id: 'appr-300',
        decision: 'rejected',
        status: 'rejected',
        celery_task_id: null,
        message: 'Task approval rejected; workflow will not be resumed.',
        updated_at: '2026-12-26T00:01:00Z',
      });

    renderTaskDetail();

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Reject task' })).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: 'Reject task' }));
    await user.click(screen.getByRole('button', { name: 'Confirm Reject' }));

    await waitFor(() => {
      expect(submitSpy).toHaveBeenCalledWith(waitingTask.id, {
        decision: 'rejected',
        decision_note: null,
      });
    });
  });

  it('keeps decision controls hidden while auth is loading and reveals after resolving', async () => {
    let resolveAuth!: (u: AuthUser) => void;
    vi.spyOn(authApi, 'getCurrentUser').mockReturnValueOnce(
      new Promise<AuthUser>((resolve) => {
        resolveAuth = resolve;
      }),
    );
    vi.spyOn(tasksApi, 'getTask').mockResolvedValueOnce(waitingTask);

    renderTaskDetail();

    await waitFor(() => {
      expect(
        screen.getByText('Draft a concise summary of task queues.'),
      ).toBeInTheDocument();
    });
    expect(screen.queryByRole('button', { name: 'Approve task' })).not.toBeInTheDocument();
    expect(screen.queryByText(NOTICE_TEXT)).not.toBeInTheDocument();

    resolveAuth(makeUser('approver'));
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Approve task' })).toBeInTheDocument();
    });
  });

  it('displays authorization error and no false success message on HTTP 403', async () => {
    const user = userEvent.setup();
    vi.spyOn(authApi, 'getCurrentUser').mockResolvedValueOnce(makeUser('approver'));
    vi.spyOn(tasksApi, 'getTask').mockResolvedValueOnce(waitingTask);
    vi.spyOn(tasksApi, 'submitTaskDecision').mockRejectedValueOnce(
      new ApiError('Approver or admin role is required.', 403),
    );

    renderTaskDetail();

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Approve task' })).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: 'Approve task' }));
    await user.click(screen.getByRole('button', { name: 'Confirm Approve' }));

    await waitFor(() => {
      expect(
        screen.getByText('Authorization required: Approver or admin role is required.'),
      ).toBeInTheDocument();
    });
    expect(screen.queryByText(/Approval recorded/i)).not.toBeInTheDocument();
  });
});
