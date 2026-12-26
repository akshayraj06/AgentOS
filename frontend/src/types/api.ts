export type TaskStatus =
  | 'pending'
  | 'queued'
  | 'running'
  | 'awaiting_approval'
  | 'completed'
  | 'rejected'
  | 'failed'
  | 'cancelled';

export const TERMINAL_TASK_STATUSES: ReadonlySet<TaskStatus> = new Set<TaskStatus>([
  'completed',
  'rejected',
  'failed',
  'cancelled',
]);

export const ACTIVE_POLLING_STATUSES: ReadonlySet<TaskStatus> = new Set<TaskStatus>([
  'pending',
  'queued',
  'running',
]);

export type ApprovalStatus =
  | 'pending'
  | 'approved'
  | 'rejected'
  | 'expired'
  | 'cancelled';

export type ApprovalDecision = 'approved' | 'rejected';

export interface HealthResponse {
  status: string;
  application: string;
  version: string;
}

export interface ProviderStatusInfo {
  status: string;
  api_key_configured: boolean;
  model: string | null;
  availability: string;
  last_failure_category: string | null;
  fallback_enabled?: boolean;
}

export interface ProviderDiagnosticsResponse {
  primary_provider: string;
  gemini: ProviderStatusInfo;
  openrouter: ProviderStatusInfo;
}

export interface ResearchSource {
  title: string;
  url: string;
  snippet: string;
}

export interface ResearchRequest {
  query: string;
  conversation_id?: string | null;
}

export interface ResearchResponse {
  query: string;
  result: string;
  status: string;
  sources: ResearchSource[];
}

export interface TaskSubmitRequest {
  query: string;
  conversation_id?: string | null;
  require_approval?: boolean;
}

export interface TaskSubmitResponse {
  task_id: string;
  celery_task_id: string;
  conversation_id: string | null;
  status: TaskStatus;
  require_approval: boolean;
  created_at: string;
}

export interface TaskStatusResponse {
  id: string;
  conversation_id: string | null;
  user_query: string;
  status: TaskStatus;
  final_output: string | null;
  celery_task_id: string | null;
  error_message: string | null;
  attempt_count: number;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface TaskListResponse {
  items: TaskStatusResponse[];
  total: number;
  skip: number;
  limit: number;
}

export interface TaskDecisionRequest {
  decision: ApprovalDecision;
  approval_id?: string | null;
  decision_note?: string | null;
  decided_by?: string | null;
}

export interface TaskDecisionResponse {
  task_id: string;
  approval_id: string;
  decision: ApprovalDecision;
  status: TaskStatus;
  celery_task_id: string | null;
  message: string;
  updated_at: string;
}

export interface ApprovalRequestResponse {
  id: string;
  task_id: string;
  approval_step: string;
  conversation_id: string | null;
  action_type: string;
  action_summary: string;
  requested_by_agent: string;
  status: ApprovalStatus;
  expires_at: string;
  created_at: string;
  decided_at: string | null;
}

export interface ApprovalRequestDetail extends ApprovalRequestResponse {
  action_payload: Record<string, unknown>;
  decision_note: string | null;
  decided_by: string | null;
}

export interface ApprovalDecisionRequest {
  decision: ApprovalDecision;
  decision_note?: string | null;
  decided_by?: string | null;
}

export interface ApprovalDecisionResponse extends ApprovalRequestDetail {
  workflow_status: string | null;
  resume_error: string | null;
}

export interface ApprovalListResponse {
  items: ApprovalRequestResponse[];
  total: number;
  skip: number;
  limit: number;
}

export type UserRole = 'user' | 'approver' | 'admin';

export interface AuthUser {
  id: string;
  email: string;
  role: UserRole;
  is_active: boolean;
  created_at: string;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface LogoutResponse {
  message: string;
}
