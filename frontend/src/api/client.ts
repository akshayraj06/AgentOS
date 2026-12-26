const API_BASE_URL = '';

const UNAUTHORIZED_EXCLUDED_PATHS: ReadonlySet<string> = new Set([
  '/api/auth/login',
  '/api/auth/me',
  '/api/auth/logout',
]);

let unauthorizedHandler: (() => void) | null = null;
let handlingUnauthorized = false;

export function setUnauthorizedHandler(handler: (() => void) | null): void {
  unauthorizedHandler = handler;
}

function normalizePath(path: string): string {
  const withSlash = path.startsWith('/') ? path : `/${path}`;
  const queryIndex = withSlash.indexOf('?');
  return queryIndex >= 0 ? withSlash.slice(0, queryIndex) : withSlash;
}

function notifyUnauthorized(path: string): void {
  if (!unauthorizedHandler || handlingUnauthorized) {
    return;
  }
  const normalized = normalizePath(path);
  if (UNAUTHORIZED_EXCLUDED_PATHS.has(normalized)) {
    return;
  }
  handlingUnauthorized = true;
  try {
    unauthorizedHandler();
  } finally {
    handlingUnauthorized = false;
  }
}

export class ApiError extends Error {
  readonly status: number;
  readonly isNetworkError: boolean;

  constructor(message: string, status = 0, isNetworkError = false) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.isNetworkError = isNetworkError;
  }
}

function extractErrorDetail(body: unknown, fallback: string): string {
  if (typeof body === 'string' && body.trim()) {
    return body.trim();
  }
  if (body && typeof body === 'object') {
    const record = body as Record<string, unknown>;
    if (typeof record.detail === 'string' && record.detail.trim()) {
      return record.detail.trim();
    }
    if (Array.isArray(record.detail) && record.detail.length > 0) {
      const first = record.detail[0];
      if (first && typeof first === 'object' && 'msg' in first) {
        return String((first as { msg: unknown }).msg);
      }
    }
  }
  return fallback;
}

async function parseJsonSafely(response: Response): Promise<unknown> {
  const contentType = response.headers.get('content-type') ?? '';
  const text = await response.text();
  if (!text.trim()) {
    return null;
  }
  if (contentType.includes('application/json')) {
    try {
      return JSON.parse(text) as unknown;
    } catch {
      return null;
    }
  }
  return text;
}

function buildUrl(path: string): string {
  return `${API_BASE_URL}${path.startsWith('/') ? path : `/${path}`}`;
}

async function request<T>(path: string, init: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(buildUrl(path), {
      ...init,
      credentials: 'include',
    });
  } catch {
    throw new ApiError(
      'Unable to reach the AgentOS backend. Confirm FastAPI is running on port 8000.',
      0,
      true,
    );
  }

  const body = await parseJsonSafely(response);
  if (!response.ok) {
    if (response.status === 401) {
      notifyUnauthorized(path);
    }
    const fallback = `Request failed with HTTP ${response.status}.`;
    throw new ApiError(extractErrorDetail(body, fallback), response.status, false);
  }

  if (body === null) {
    throw new ApiError('Server returned an empty response.', response.status, false);
  }
  return body as T;
}

export function apiGet<T>(path: string, signal?: AbortSignal): Promise<T> {
  return request<T>(path, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  });
}

export function apiPost<TResponse, TBody = unknown>(
  path: string,
  payload: TBody,
  signal?: AbortSignal,
): Promise<TResponse> {
  return request<TResponse>(path, {
    method: 'POST',
    headers: {
      Accept: 'application/json',
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
    signal,
  });
}
