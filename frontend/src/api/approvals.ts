import { apiGet, apiPost } from './client';
import type {
  ApprovalDecisionRequest,
  ApprovalDecisionResponse,
  ApprovalListResponse,
  ApprovalRequestDetail,
  ApprovalStatus,
} from '../types/api';

export interface ListApprovalsParams {
  status?: ApprovalStatus;
  task_id?: string;
  conversation_id?: string;
  skip?: number;
  limit?: number;
}

export function listApprovals(
  params: ListApprovalsParams = {},
  signal?: AbortSignal,
): Promise<ApprovalListResponse> {
  const query = new URLSearchParams();
  if (params.status) query.set('status', params.status);
  if (params.task_id) query.set('task_id', params.task_id);
  if (params.conversation_id) query.set('conversation_id', params.conversation_id);
  if (params.skip !== undefined) query.set('skip', String(params.skip));
  if (params.limit !== undefined) query.set('limit', String(params.limit));
  const qs = query.toString();
  return apiGet<ApprovalListResponse>(
    qs ? `/api/approvals?${qs}` : '/api/approvals',
    signal,
  );
}

export function getApproval(
  approvalId: string,
  signal?: AbortSignal,
): Promise<ApprovalRequestDetail> {
  return apiGet<ApprovalRequestDetail>(
    `/api/approvals/${encodeURIComponent(approvalId)}`,
    signal,
  );
}

export function submitApprovalDecision(
  approvalId: string,
  payload: ApprovalDecisionRequest,
  signal?: AbortSignal,
): Promise<ApprovalDecisionResponse> {
  return apiPost<ApprovalDecisionResponse, ApprovalDecisionRequest>(
    `/api/approvals/${encodeURIComponent(approvalId)}/decision`,
    payload,
    signal,
  );
}
