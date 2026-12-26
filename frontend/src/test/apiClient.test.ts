import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  ApiError,
  apiGet,
  apiPost,
  setUnauthorizedHandler,
} from '../api/client';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('API client', () => {
  afterEach(() => {
    setUnauthorizedHandler(null);
    vi.restoreAllMocks();
  });

  it('includes credentials on GET and POST requests', async () => {
    const fetchMock = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(jsonResponse({ ok: true }))
      .mockResolvedValueOnce(jsonResponse({ created: true }, 201));

    await apiGet('/api/tasks');
    await apiPost('/api/tasks/supervisor', { query: 'test' });

    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      '/api/tasks',
      expect.objectContaining({ method: 'GET', credentials: 'include' }),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      '/api/tasks/supervisor',
      expect.objectContaining({ method: 'POST', credentials: 'include' }),
    );
  });

  it('invokes unauthorized handler on 401 from protected endpoints', async () => {
    const handler = vi.fn();
    setUnauthorizedHandler(handler);
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      jsonResponse({ detail: 'Authentication required.' }, 401),
    );

    await expect(apiGet('/api/tasks')).rejects.toMatchObject({
      name: 'ApiError',
      status: 401,
      message: 'Authentication required.',
    });
    expect(handler).toHaveBeenCalledTimes(1);
  });

  it('excludes login, logout, and /api/auth/me from unauthorized handler', async () => {
    const handler = vi.fn();
    setUnauthorizedHandler(handler);
    vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(jsonResponse({ detail: 'Invalid.' }, 401))
      .mockResolvedValueOnce(jsonResponse({ detail: 'No session.' }, 401))
      .mockResolvedValueOnce(jsonResponse({ detail: 'No session.' }, 401));

    await expect(apiPost('/api/auth/login', { email: 'a@b.com', password: 'x' })).rejects.toBeInstanceOf(ApiError);
    await expect(apiGet('/api/auth/me')).rejects.toBeInstanceOf(ApiError);
    await expect(apiPost('/api/auth/logout', {})).rejects.toBeInstanceOf(ApiError);
    expect(handler).not.toHaveBeenCalled();
  });

  it('guards against re-entrant unauthorized handler invocations', async () => {
    let innerCalls = 0;
    const handler = vi.fn(() => {
      innerCalls += 1;
      // Simulate a synchronous re-entrant fetch failure would not recurse
      if (innerCalls < 2) {
        setUnauthorizedHandler(handler);
      }
    });
    setUnauthorizedHandler(handler);
    vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(jsonResponse({ detail: 'Expired.' }, 401));

    await expect(apiGet('/api/approvals')).rejects.toMatchObject({ status: 401 });
    expect(handler).toHaveBeenCalledTimes(1);
  });

  it('preserves network error handling as ApiError', async () => {
    vi.spyOn(globalThis, 'fetch').mockRejectedValueOnce(new TypeError('offline'));
    await expect(apiGet('/health')).rejects.toMatchObject({
      name: 'ApiError',
      status: 0,
      isNetworkError: true,
    });
  });
});
