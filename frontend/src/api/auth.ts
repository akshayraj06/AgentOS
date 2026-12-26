import type { AuthUser, LoginRequest, LogoutResponse } from '../types/api';
import { apiGet, apiPost } from './client';

export function login(payload: LoginRequest, signal?: AbortSignal): Promise<AuthUser> {
  return apiPost<AuthUser, LoginRequest>('/api/auth/login', payload, signal);
}

export function logout(signal?: AbortSignal): Promise<LogoutResponse> {
  return apiPost<LogoutResponse, Record<string, never>>('/api/auth/logout', {}, signal);
}

export function getCurrentUser(signal?: AbortSignal): Promise<AuthUser> {
  return apiGet<AuthUser>('/api/auth/me', signal);
}
