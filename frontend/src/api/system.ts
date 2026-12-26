import { apiGet } from './client';
import type { HealthResponse, ProviderDiagnosticsResponse } from '../types/api';

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return apiGet<HealthResponse>('/health', signal);
}

export function getProviderDiagnostics(
  signal?: AbortSignal,
): Promise<ProviderDiagnosticsResponse> {
  return apiGet<ProviderDiagnosticsResponse>('/health/providers', signal);
}
