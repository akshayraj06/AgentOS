import { apiPost } from './client';
import type { ResearchRequest, ResearchResponse } from '../types/api';

export function runResearchAgent(
  payload: ResearchRequest,
  signal?: AbortSignal,
): Promise<ResearchResponse> {
  return apiPost<ResearchResponse, ResearchRequest>(
    '/api/agents/research',
    payload,
    signal,
  );
}
