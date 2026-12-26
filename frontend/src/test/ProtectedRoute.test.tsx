import { render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ProtectedRoute } from '../components/auth/ProtectedRoute';
import { AuthProvider } from '../context/AuthContext';
import { ApiError } from '../api/client';
import * as authApi from '../api/auth';
import type { AuthUser } from '../types/api';

const fakeUser: AuthUser = {
  id: '00000000-0000-0000-0000-0000000000b1',
  email: 'alice@example.com',
  role: 'user',
  is_active: true,
  created_at: '2026-12-26T00:00:00Z',
};

function LoginDestinationProbe() {
  const loc = useLocation();
  const fromPath = (loc.state as { from?: { pathname?: string } } | null)?.from?.pathname ?? '';
  return <div data-testid="login-page">Login target={fromPath}</div>;
}

describe('ProtectedRoute', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('shows loading state without prematurely redirecting', () => {
    vi.spyOn(authApi, 'getCurrentUser').mockReturnValueOnce(new Promise(() => undefined));

    render(
      <AuthProvider>
        <MemoryRouter initialEntries={['/tasks']}>
          <Routes>
            <Route path="/login" element={<LoginDestinationProbe />} />
            <Route element={<ProtectedRoute />}>
              <Route path="/tasks" element={<div>Tasks Content</div>} />
            </Route>
          </Routes>
        </MemoryRouter>
      </AuthProvider>,
    );

    expect(screen.getByText('Verifying session...')).toBeInTheDocument();
    expect(screen.queryByTestId('login-page')).not.toBeInTheDocument();
  });

  it('redirects unauthenticated users to /login and preserves intended destination', async () => {
    vi.spyOn(authApi, 'getCurrentUser').mockRejectedValueOnce(
      new ApiError('Authentication required.', 401),
    );

    render(
      <AuthProvider>
        <MemoryRouter initialEntries={['/tasks']}>
          <Routes>
            <Route path="/login" element={<LoginDestinationProbe />} />
            <Route element={<ProtectedRoute />}>
              <Route path="/tasks" element={<div>Tasks Content</div>} />
            </Route>
          </Routes>
        </MemoryRouter>
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(screen.getByTestId('login-page')).toBeInTheDocument();
    });
    expect(screen.getByTestId('login-page')).toHaveTextContent('target=/tasks');
  });

  it('renders protected content for authenticated user', async () => {
    vi.spyOn(authApi, 'getCurrentUser').mockResolvedValueOnce(fakeUser);

    render(
      <AuthProvider>
        <MemoryRouter initialEntries={['/tasks']}>
          <Routes>
            <Route path="/login" element={<LoginDestinationProbe />} />
            <Route element={<ProtectedRoute />}>
              <Route path="/tasks" element={<div>Tasks Content</div>} />
            </Route>
          </Routes>
        </MemoryRouter>
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText('Tasks Content')).toBeInTheDocument();
    });
  });
});
