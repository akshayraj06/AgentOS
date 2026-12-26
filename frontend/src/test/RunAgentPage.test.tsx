import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import * as tasksApi from '../api/tasks';
import { RunAgentPage } from '../pages/RunAgentPage';
import type { TaskSubmitResponse } from '../types/api';

function renderRunAgent() {
  return render(
    <MemoryRouter initialEntries={['/run']}>
      <RunAgentPage />
    </MemoryRouter>,
  );
}

const submittedTask: TaskSubmitResponse = {
  task_id: 'task-abc-123',
  celery_task_id: 'celery-xyz-456',
  status: 'queued',
  require_approval: false,
  conversation_id: null,
  created_at: '2026-12-26T00:00:00Z',
};

describe('RunAgentPage', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('validates required query input before submitting', async () => {
    const user = userEvent.setup();
    const submitSpy = vi.spyOn(tasksApi, 'submitSupervisorTask');
    renderRunAgent();

    await user.click(screen.getByRole('button', { name: /submit task/i }));

    expect(
      screen.getByText('Please enter a task query before submitting.'),
    ).toBeInTheDocument();
    expect(submitSpy).not.toHaveBeenCalled();
  });

  it('submits a task successfully and renders task ID and detail link', async () => {
    const user = userEvent.setup();
    const submitSpy = vi
      .spyOn(tasksApi, 'submitSupervisorTask')
      .mockResolvedValueOnce(submittedTask);
    vi.spyOn(tasksApi, 'getTask').mockResolvedValueOnce({
      id: 'task-abc-123',
      user_query: 'Explain queues',
      status: 'completed',
      conversation_id: null,
      celery_task_id: 'celery-xyz-456',
      attempt_count: 1,
      final_output: 'A queue stores work items.',
      error_message: null,
      created_at: '2026-12-26T00:00:00Z',
      updated_at: '2026-12-26T00:00:02Z',
      started_at: '2026-12-26T00:00:01Z',
      completed_at: '2026-12-26T00:00:02Z',
    });

    renderRunAgent();

    await user.type(screen.getByLabelText(/task query/i), '  Explain queues  ');
    await user.click(screen.getByRole('button', { name: /submit task/i }));

    await waitFor(() => {
      expect(submitSpy).toHaveBeenCalledWith({
        query: 'Explain queues',
        require_approval: false,
      });
    });

    expect(await screen.findByText('task-abc-123')).toBeInTheDocument();
    expect(screen.getByText('celery-xyz-456')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /open task details/i })).toHaveAttribute(
      'href',
      '/tasks/task-abc-123',
    );
    expect(await screen.findByText('A queue stores work items.')).toBeInTheDocument();
  });

  it('submits with require_approval=true and links to Approvals when paused', async () => {
    const user = userEvent.setup();
    const submitSpy = vi
      .spyOn(tasksApi, 'submitSupervisorTask')
      .mockResolvedValueOnce(submittedTask);
    vi.spyOn(tasksApi, 'getTask').mockResolvedValueOnce({
      id: 'task-abc-123',
      user_query: 'HITL query',
      status: 'awaiting_approval',
      conversation_id: null,
      celery_task_id: 'celery-xyz-456',
      attempt_count: 1,
      final_output: null,
      error_message: null,
      created_at: '2026-12-26T00:00:00Z',
      updated_at: '2026-12-26T00:00:02Z',
      started_at: '2026-12-26T00:00:01Z',
      completed_at: null,
    });

    renderRunAgent();

    await user.type(screen.getByLabelText(/task query/i), 'HITL query');
    await user.click(screen.getByRole('checkbox'));
    await user.click(screen.getByRole('button', { name: /submit task/i }));

    await waitFor(() => {
      expect(submitSpy).toHaveBeenCalledWith({
        query: 'HITL query',
        require_approval: true,
      });
    });

    expect(await screen.findByRole('link', { name: /review in approvals/i })).toHaveAttribute(
      'href',
      '/approvals',
    );
  });

  it('shows disabled submitting state and renders API submission errors', async () => {
    const user = userEvent.setup();
    let rejectSubmit!: (err: Error) => void;
    vi.spyOn(tasksApi, 'submitSupervisorTask').mockImplementationOnce(
      () =>
        new Promise((_resolve, reject) => {
          rejectSubmit = reject;
        }),
    );

    renderRunAgent();

    await user.type(screen.getByLabelText(/task query/i), 'Will fail');
    await user.click(screen.getByRole('button', { name: /submit task/i }));

    const loadingBtn = screen.getByRole('button', { name: /submitting/i });
    expect(loadingBtn).toBeDisabled();

    rejectSubmit(new Error('Broker unavailable'));

    expect(await screen.findByText('Broker unavailable')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /submit task/i })).toBeEnabled();
  });
});
