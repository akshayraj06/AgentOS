import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Outlet, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import * as approvalsApi from '../api/approvals';
import * as authApi from '../api/auth';
import { ApiError } from '../api/client';
import * as tasksApi from '../api/tasks';
import { AuthProvider } from '../context/AuthContext';
import { ApprovalsPage } from '../pages/ApprovalsPage';
import type {
  ApprovalRequestResponse,
  AuthUser,
  UserRole,
} from '../types/api';

const NOTICE_TEXT =
  'You can view this approval, but only an approver or administrator can approve or reject it.';

function makeUser(role: UserRole): AuthUser {
  return {
    id: `00000000-0000-0000-0000-00000000010${role === 'user' ? '1' : role === 'approver' ? '2' : '3'}`,
    email: `${role}@example.com`,
    role,
    is_active: true,
    created_at: '2026-12-26T00:00:00Z',
  };
}

const sampleApproval: ApprovalRequestResponse = {
  id: 'appr-100',
  task_id: 'task-200',
  approval_step: 'final_output_review',
  conversation_id: null,
  action_type: 'finalize_output',
  action_summary: 'Approve drafted report summary',
  requested_by_agent: 'supervisor',
  status: 'pending',
  expires_at: '2026-12-27T00:00:00Z',
  created_at: '2026-12-26T00:00:00Z',
  decided_at: null,
};

function renderApprovals(refreshPendingCount = vi.fn()) {
  render(
    <AuthProvider>
      <MemoryRouter initialEntries={['/approvals']}>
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
            <Route path="/approvals" element={<ApprovalsPage />} />
          </Route>
        </Routes>
      </MemoryRouter>
    </AuthProvider>,
  );
  return { refreshPendingCount };
}

describe('ApprovalsPage role-aware UX', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('hides decision controls and shows notice for role user while keeping info visible', async () => {
    vi.spyOn(authApi, 'getCurrentUser').mockResolvedValueOnce(makeUser('user'));
    vi.spyOn(approvalsApi, 'listApprovals').mockResolvedValueOnce({
      items: [sampleApproval],
      total: 1,
      skip: 0,
      limit: 50,
    });

    renderApprovals();

    await waitFor(() => {
      expect(screen.getByText('Approve drafted report summary')).toBeInTheDocument();
    });
    expect(screen.getByText(NOTICE_TEXT)).toBeInTheDocument();
    expect(
      screen.queryByRole('button', { name: `Approve request ${sampleApproval.id}` }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole('button', { name: `Reject request ${sampleApproval.id}` }),
    ).not.toBeInTheDocument();
  });

  it('allows approver to confirm approval with note, submit payload, and refresh badge', async () => {
    const user = userEvent.setup();
    vi.spyOn(authApi, 'getCurrentUser').mockResolvedValueOnce(makeUser('approver'));
    const listSpy = vi
      .spyOn(approvalsApi, 'listApprovals')
      .mockResolvedValue({
        items: [sampleApproval],
        total: 1,
        skip: 0,
        limit: 50,
      });
    const submitSpy = vi
      .spyOn(tasksApi, 'submitTaskDecision')
      .mockResolvedValueOnce({
        task_id: sampleApproval.task_id,
        approval_id: sampleApproval.id,
        decision: 'approved',
        status: 'awaiting_approval',
        celery_task_id: 'cel-1',
        message: 'Approval recorded; background workflow resume queued.',
        updated_at: '2026-12-26T00:01:00Z',
      });

    const { refreshPendingCount } = renderApprovals();

    await waitFor(() => {
      expect(
        screen.getByRole('button', { name: `Approve request ${sampleApproval.id}` }),
      ).toBeInTheDocument();
    });

    await user.click(
      screen.getByRole('button', { name: `Approve request ${sampleApproval.id}` }),
    );
    await user.type(
      screen.getByPlaceholderText('Optional decision note...'),
      'Looks accurate.',
    );
    await user.click(screen.getByRole('button', { name: 'Confirm Approve' }));

    await waitFor(() => {
      expect(
        screen.getByText('Approval recorded; background workflow resume queued.'),
      ).toBeInTheDocument();
    });
    expect(submitSpy).toHaveBeenCalledWith(sampleApproval.task_id, {
      approval_id: sampleApproval.id,
      decision: 'approved',
      decision_note: 'Looks accurate.',
    });
    expect(refreshPendingCount).toHaveBeenCalledTimes(1);
    expect(listSpy).toHaveBeenCalledTimes(2);
  });

  it('allows admin to confirm rejection and submit rejected decision', async () => {
    const user = userEvent.setup();
    vi.spyOn(authApi, 'getCurrentUser').mockResolvedValueOnce(makeUser('admin'));
    vi.spyOn(approvalsApi, 'listApprovals').mockResolvedValue({
      items: [sampleApproval],
      total: 1,
      skip: 0,
      limit: 50,
    });
    const submitSpy = vi
      .spyOn(tasksApi, 'submitTaskDecision')
      .mockResolvedValueOnce({
        task_id: sampleApproval.task_id,
        approval_id: sampleApproval.id,
        decision: 'rejected',
        status: 'rejected',
        celery_task_id: null,
        message: 'Task approval rejected; workflow will not be resumed.',
        updated_at: '2026-12-26T00:01:00Z',
      });

    renderApprovals();

    await waitFor(() => {
      expect(
        screen.getByRole('button', { name: `Reject request ${sampleApproval.id}` }),
      ).toBeInTheDocument();
    });

    await user.click(
      screen.getByRole('button', { name: `Reject request ${sampleApproval.id}` }),
    );
    await user.click(screen.getByRole('button', { name: 'Confirm Reject' }));

    await waitFor(() => {
      expect(submitSpy).toHaveBeenCalledWith(sampleApproval.task_id, {
        approval_id: sampleApproval.id,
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
    vi.spyOn(approvalsApi, 'listApprovals').mockResolvedValueOnce({
      items: [sampleApproval],
      total: 1,
      skip: 0,
      limit: 50,
    });

    renderApprovals();

    await waitFor(() => {
      expect(screen.getByText('Approve drafted report summary')).toBeInTheDocument();
    });
    expect(
      screen.queryByRole('button', { name: `Approve request ${sampleApproval.id}` }),
    ).not.toBeInTheDocument();
    expect(screen.queryByText(NOTICE_TEXT)).not.toBeInTheDocument();

    resolveAuth(makeUser('approver'));
    await waitFor(() => {
      expect(
        screen.getByRole('button', { name: `Approve request ${sampleApproval.id}` }),
      ).toBeInTheDocument();
    });
  });

  it('displays authorization error and no success banner on HTTP 403', async () => {
    const user = userEvent.setup();
    vi.spyOn(authApi, 'getCurrentUser').mockResolvedValueOnce(makeUser('approver'));
    vi.spyOn(approvalsApi, 'listApprovals').mockResolvedValueOnce({
      items: [sampleApproval],
      total: 1,
      skip: 0,
      limit: 50,
    });
    vi.spyOn(tasksApi, 'submitTaskDecision').mockRejectedValueOnce(
      new ApiError('Approver or admin role is required.', 403),
    );

    renderApprovals();

    await waitFor(() => {
      expect(
        screen.getByRole('button', { name: `Approve request ${sampleApproval.id}` }),
      ).toBeInTheDocument();
    });

    await user.click(
      screen.getByRole('button', { name: `Approve request ${sampleApproval.id}` }),
    );
    await user.click(screen.getByRole('button', { name: 'Confirm Approve' }));

    await waitFor(() => {
      expect(
        screen.getByText('Authorization required: Approver or admin role is required.'),
      ).toBeInTheDocument();
    });
    expect(
      screen.queryByText(/Approval recorded/i),
    ).not.toBeInTheDocument();
  });
});
