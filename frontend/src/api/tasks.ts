import { apiGet, apiPost } from './client';
import type {
  TaskDecisionRequest,
  TaskDecisionResponse,
  TaskListResponse,
  TaskStatus,
  TaskStatusResponse,
  TaskSubmitRequest,
  TaskSubmitResponse,
} from '../types/api';

export interface ListTasksParams {
  status?: TaskStatus;
  conversation_id?: string;
  skip?: number;
  limit?: number;
}

export function submitSupervisorTask(
  payload: TaskSubmitRequest,
  signal?: AbortSignal,
): Promise<TaskSubmitResponse> {
  return apiPost<TaskSubmitResponse, TaskSubmitRequest>(
    '/api/tasks/supervisor',
    payload,
    signal,
  );
}

export function listTasks(
  params: ListTasksParams = {},
  signal?: AbortSignal,
): Promise<TaskListResponse> {
  const query = new URLSearchParams();
  if (params.status) query.set('status', params.status);
  if (params.conversation_id) query.set('conversation_id', params.conversation_id);
  if (params.skip !== undefined) query.set('skip', String(params.skip));
  if (params.limit !== undefined) query.set('limit', String(params.limit));
  const qs = query.toString();
  return apiGet<TaskListResponse>(qs ? `/api/tasks?${qs}` : '/api/tasks', signal);
}

export function getTask(
  taskId: string,
  signal?: AbortSignal,
): Promise<TaskStatusResponse> {
  return apiGet<TaskStatusResponse>(`/api/tasks/${encodeURIComponent(taskId)}`, signal);
}

export function submitTaskDecision(
  taskId: string,
  payload: TaskDecisionRequest,
  signal?: AbortSignal,
): Promise<TaskDecisionResponse> {
  return apiPost<TaskDecisionResponse, TaskDecisionRequest>(
    `/api/tasks/${encodeURIComponent(taskId)}/decision`,
    payload,
    signal,
  );
}
