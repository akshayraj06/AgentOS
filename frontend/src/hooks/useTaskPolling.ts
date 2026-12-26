import { useCallback, useEffect, useRef, useState } from 'react';
import { getTask } from '../api/tasks';
import { ACTIVE_POLLING_STATUSES, type TaskStatusResponse } from '../types/api';

export interface UseTaskPollingOptions {
  taskId: string | null;
  intervalMs?: number;
  enabled?: boolean;
}

export interface UseTaskPollingResult {
  task: TaskStatusResponse | null;
  loading: boolean;
  error: string | null;
  isPolling: boolean;
  refresh: () => void;
}

export function useTaskPolling({
  taskId,
  intervalMs = 4000,
  enabled = true,
}: UseTaskPollingOptions): UseTaskPollingResult {
  const [task, setTask] = useState<TaskStatusResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isPolling, setIsPolling] = useState(false);
  const [refreshTick, setRefreshTick] = useState(0);

  const prevTaskIdRef = useRef<string | null>(null);

  const refresh = useCallback(() => {
    setRefreshTick((tick) => tick + 1);
  }, []);

  useEffect(() => {
    if (!taskId || !enabled) {
      if (!taskId) {
        prevTaskIdRef.current = null;
        setTask(null);
        setError(null);
      }
      setLoading(false);
      setIsPolling(false);
      return;
    }

    const isNewTask = prevTaskIdRef.current !== taskId;
    prevTaskIdRef.current = taskId;
    if (isNewTask) {
      setTask(null);
      setError(null);
      setLoading(true);
    }

    const controller = new AbortController();
    let cancelled = false;
    let inFlight = false;
    let timerId: number | null = null;

    const clearTimer = () => {
      if (timerId !== null) {
        window.clearTimeout(timerId);
        timerId = null;
      }
    };

    const pollOnce = async () => {
      if (cancelled || inFlight) {
        return;
      }
      inFlight = true;
      setLoading((prev) => prev || isNewTask);
      try {
        const result = await getTask(taskId, controller.signal);
        if (cancelled) {
          return;
        }
        setTask(result);
        setError(null);
        setLoading(false);

        if (ACTIVE_POLLING_STATUSES.has(result.status)) {
          setIsPolling(true);
          clearTimer();
          timerId = window.setTimeout(() => {
            void pollOnce();
          }, Math.max(3000, intervalMs));
        } else {
          setIsPolling(false);
          clearTimer();
        }
      } catch (err) {
        if (cancelled || controller.signal.aborted) {
          return;
        }
        setError(err instanceof Error ? err.message : 'Failed to fetch task status.');
        setLoading(false);
        setIsPolling(false);
      } finally {
        inFlight = false;
      }
    };

    void pollOnce();

    return () => {
      cancelled = true;
      controller.abort();
      clearTimer();
      setIsPolling(false);
    };
  }, [taskId, enabled, intervalMs, refreshTick]);

  return { task, loading, error, isPolling, refresh };
}
