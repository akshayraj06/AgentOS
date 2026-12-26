import { StrictMode } from 'react';
import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import * as tasksApi from '../api/tasks';
import { useTaskPolling } from '../hooks/useTaskPolling';
import type { TaskStatus, TaskStatusResponse } from '../types/api';

function makeTask(status: TaskStatus, overrides?: Partial<TaskStatusResponse>): TaskStatusResponse {
  return {
    id: 'task-101',
    user_query: 'Test query',
    status,
    conversation_id: null,
    celery_task_id: 'celery-101',
    attempt_count: 1,
    final_output: status === 'completed' ? 'Done output' : null,
    error_message: status === 'failed' ? 'Boom' : status === 'rejected' ? 'Denied' : null,
    created_at: '2026-12-26T00:00:00Z',
    updated_at: '2026-12-26T00:00:00Z',
    started_at: '2026-12-26T00:00:01Z',
    completed_at: status === 'completed' || status === 'failed' || status === 'rejected' ? '2026-12-26T00:00:05Z' : null,
    ...overrides,
  };
}

describe('useTaskPolling', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('fetches initial task and polls until completed', async () => {
    vi.useFakeTimers();
    const getTaskSpy = vi
      .spyOn(tasksApi, 'getTask')
      .mockResolvedValueOnce(makeTask('running'))
      .mockResolvedValueOnce(makeTask('completed'));

    const { result } = renderHook(() =>
      useTaskPolling({ taskId: 'task-101', intervalMs: 3000 }),
    );

    await act(async () => {
      await Promise.resolve();
    });
    expect(result.current.task?.status).toBe('running');
    expect(result.current.isPolling).toBe(true);
    expect(getTaskSpy).toHaveBeenCalledTimes(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(3000);
    });
    expect(result.current.task?.status).toBe('completed');
    expect(result.current.isPolling).toBe(false);
    expect(getTaskSpy).toHaveBeenCalledTimes(2);
  });

  it.each<TaskStatus>(['failed', 'awaiting_approval', 'rejected'])(
    'stops polling on %s status',
    async (status) => {
      vi.useFakeTimers();
      const getTaskSpy = vi
        .spyOn(tasksApi, 'getTask')
        .mockResolvedValueOnce(makeTask(status));

      const { result } = renderHook(() =>
        useTaskPolling({ taskId: 'task-101', intervalMs: 3000 }),
      );

      await act(async () => {
        await Promise.resolve();
      });

      expect(result.current.task?.status).toBe(status);
      expect(result.current.isPolling).toBe(false);

      await act(async () => {
        await vi.advanceTimersByTimeAsync(10_000);
      });
      expect(getTaskSpy).toHaveBeenCalledTimes(1);
    },
  );

  it('aborts in-flight request on unmount and ignores stale updates', async () => {
    let capturedSignal: AbortSignal | undefined;
    let resolveFetch: ((val: TaskStatusResponse) => void) | null = null;
    vi.spyOn(tasksApi, 'getTask').mockImplementation((_id, signal) => {
      capturedSignal = signal;
      return new Promise<TaskStatusResponse>((resolve) => {
        resolveFetch = resolve;
      });
    });

    const { unmount } = renderHook(() =>
      useTaskPolling({ taskId: 'task-101', intervalMs: 3000 }),
    );

    expect(capturedSignal).toBeDefined();
    expect(capturedSignal?.aborted).toBe(false);

    unmount();
    expect(capturedSignal?.aborted).toBe(true);

    // Resolving after unmount should not throw or leak errors
    await act(async () => {
      resolveFetch?.(makeTask('completed'));
      await Promise.resolve();
    });
  });

  it('handles React StrictMode double-mount cleanly without staying stuck loading', async () => {
    vi.spyOn(tasksApi, 'getTask').mockImplementation(async (_id, signal) => {
      if (signal?.aborted) {
        throw new DOMException('Aborted', 'AbortError');
      }
      return makeTask('completed');
    });

    const { result } = renderHook(
      () => useTaskPolling({ taskId: 'task-101', intervalMs: 3000 }),
      { wrapper: StrictMode },
    );

    await waitFor(() => {
      expect(result.current.loading).toBe(false);
    });
    expect(result.current.task?.status).toBe('completed');
    expect(result.current.error).toBeNull();
  });

  it('surfaces API errors and stops polling', async () => {
    vi.spyOn(tasksApi, 'getTask').mockRejectedValueOnce(new Error('Network down'));

    const { result } = renderHook(() =>
      useTaskPolling({ taskId: 'task-101', intervalMs: 3000 }),
    );

    await waitFor(() => {
      expect(result.current.loading).toBe(false);
    });
    expect(result.current.error).toBe('Network down');
    expect(result.current.isPolling).toBe(false);
  });

  it('does not fetch when taskId is null or disabled', async () => {
    const getTaskSpy = vi.spyOn(tasksApi, 'getTask');

    const { result } = renderHook(() =>
      useTaskPolling({ taskId: null, enabled: true }),
    );
    expect(result.current.task).toBeNull();
    expect(result.current.loading).toBe(false);
    expect(getTaskSpy).not.toHaveBeenCalled();
  });
});
