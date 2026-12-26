import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import * as tasksApi from '../api/tasks';
import { TasksPage } from '../pages/TasksPage';
import type { TaskStatus, TaskStatusResponse } from '../types/api';

function makeTask(id: string, status: TaskStatus, query: string): TaskStatusResponse {
  return {
    id,
    user_query: query,
    status,
    conversation_id: null,
    celery_task_id: `celery-${id}`,
    attempt_count: 1,
    final_output: status === 'completed' ? 'Output' : null,
    error_message: status === 'failed' ? 'Provider error' : null,
    created_at: '2026-12-26T00:00:00Z',
    updated_at: '2026-12-26T00:01:00Z',
    started_at: '2026-12-26T00:00:05Z',
    completed_at: '2026-12-26T00:01:00Z',
  };
}

function renderTasksPage() {
  return render(
    <MemoryRouter initialEntries={['/tasks']}>
      <Routes>
        <Route path="/tasks" element={<TasksPage />} />
        <Route path="/tasks/:taskId" element={<div>Task Detail View</div>} />
      </Routes>
    </MemoryRouter>,
  );
}

describe('TasksPage', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('shows loading state and then renders tasks across statuses', async () => {
    vi.spyOn(tasksApi, 'listTasks').mockResolvedValueOnce({
      items: [
        makeTask('t1', 'completed', 'Completed task query'),
        makeTask('t2', 'failed', 'Failed task query'),
        makeTask('t3', 'rejected', 'Rejected task query'),
        makeTask('t4', 'awaiting_approval', 'Paused task query'),
      ],
      total: 4,
      skip: 0,
      limit: 50,
    });

    renderTasksPage();
    expect(screen.getByText('Fetching tasks...')).toBeInTheDocument();

    expect(await screen.findByText('Completed task query')).toBeInTheDocument();
    expect(screen.getByText('Failed task query')).toBeInTheDocument();
    expect(screen.getByText('Rejected task query')).toBeInTheDocument();
    expect(screen.getByText('Paused task query')).toBeInTheDocument();
    expect(screen.getByText('Provider error')).toBeInTheDocument();
  });

  it('shows empty state when no tasks match', async () => {
    vi.spyOn(tasksApi, 'listTasks').mockResolvedValueOnce({
      items: [],
      total: 0,
      skip: 0,
      limit: 50,
    });

    renderTasksPage();

    expect(
      await screen.findByText('No tasks found for the selected filter.'),
    ).toBeInTheDocument();
  });

  it('applies status filter and navigates to task details on click', async () => {
    const user = userEvent.setup();
    const listSpy = vi
      .spyOn(tasksApi, 'listTasks')
      .mockResolvedValueOnce({
        items: [makeTask('t-nav', 'completed', 'Navigate me')],
        total: 1,
        skip: 0,
        limit: 50,
      })
      .mockResolvedValueOnce({
        items: [makeTask('t-paused', 'awaiting_approval', 'Needs review')],
        total: 1,
        skip: 0,
        limit: 50,
      });

    renderTasksPage();
    expect(await screen.findByText('Navigate me')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Awaiting Approval' }));
    await waitFor(() => {
      expect(listSpy).toHaveBeenLastCalledWith(
        { status: 'awaiting_approval', skip: 0, limit: 50 },
        expect.any(AbortSignal),
      );
    });

    const link = await screen.findByRole('link', { name: 'Needs review' });
    expect(link).toHaveAttribute('href', '/tasks/t-paused');
    await user.click(link);
    expect(await screen.findByText('Task Detail View')).toBeInTheDocument();
  });

  it('renders API error and retries successfully', async () => {
    const user = userEvent.setup();
    vi.spyOn(tasksApi, 'listTasks')
      .mockRejectedValueOnce(new Error('Database unreachable'))
      .mockResolvedValueOnce({
        items: [makeTask('t-ok', 'completed', 'Recovered task')],
        total: 1,
        skip: 0,
        limit: 50,
      });

    renderTasksPage();
    expect(await screen.findByText('Database unreachable')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /retry/i }));
    expect(await screen.findByText('Recovered task')).toBeInTheDocument();
  });
});
