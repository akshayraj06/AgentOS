import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AuthProvider, useAuth } from '../context/AuthContext';
import { ApiError } from '../api/client';
import type { AuthUser } from '../types/api';
import * as authApi from '../api/auth';

const fakeUser: AuthUser = {
  id: '00000000-0000-0000-0000-0000000000a1',
  email: 'user@example.com',
  role: 'user',
  is_active: true,
  created_at: '2026-12-26T00:00:00Z',
};

function Probe() {
  const { user, loading, error, login, logout } = useAuth();
  return (
    <div>
      <p data-testid="loading">{String(loading)}</p>
      <p data-testid="user">{user ? `${user.email}:${user.role}` : 'none'}</p>
      <p data-testid="error">{error ?? ''}</p>
      <button
        type="button"
        onClick={() => {
          void login({ email: 'user@example.com', password: 'pw' }).catch(() => undefined);
        }}
      >
        do-login
      </button>
      <button type="button" onClick={() => void logout()}>
        do-logout
      </button>
    </div>
  );
}

describe('AuthContext', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('starts in loading state and bootstraps authenticated session from /api/auth/me', async () => {
    let resolveMe!: (u: AuthUser) => void;
    vi.spyOn(authApi, 'getCurrentUser').mockReturnValueOnce(
      new Promise<AuthUser>((resolve) => {
        resolveMe = resolve;
      }),
    );

    render(
      <AuthProvider>
        <Probe />
      </AuthProvider>,
    );

    expect(screen.getByTestId('loading')).toHaveTextContent('true');
    resolveMe(fakeUser);

    await waitFor(() => {
      expect(screen.getByTestId('loading')).toHaveTextContent('false');
    });
    expect(screen.getByTestId('user')).toHaveTextContent('user@example.com:user');
    expect(screen.getByTestId('error')).toHaveTextContent('');
  });

  it('handles unauthenticated 401 on bootstrap silently', async () => {
    vi.spyOn(authApi, 'getCurrentUser').mockRejectedValueOnce(
      new ApiError('Authentication required.', 401),
    );

    render(
      <AuthProvider>
        <Probe />
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(screen.getByTestId('loading')).toHaveTextContent('false');
    });
    expect(screen.getByTestId('user')).toHaveTextContent('none');
    expect(screen.getByTestId('error')).toHaveTextContent('');
  });

  it('logs in successfully, displays safe error on failure, and clears user on logout', async () => {
    const user = userEvent.setup();
    vi.spyOn(authApi, 'getCurrentUser').mockRejectedValueOnce(
      new ApiError('Authentication required.', 401),
    );
    const loginSpy = vi
      .spyOn(authApi, 'login')
      .mockRejectedValueOnce(new ApiError('secret backend detail', 401))
      .mockResolvedValueOnce(fakeUser);
    const logoutSpy = vi
      .spyOn(authApi, 'logout')
      .mockResolvedValueOnce({ message: 'Logged out.' });

    render(
      <AuthProvider>
        <Probe />
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(screen.getByTestId('loading')).toHaveTextContent('false');
    });

    // Failed login -> safe generic error
    await user.click(screen.getByRole('button', { name: 'do-login' }));
    await waitFor(() => {
      expect(screen.getByTestId('error')).toHaveTextContent('Invalid email or password.');
    });
    expect(screen.getByTestId('user')).toHaveTextContent('none');

    // Successful login -> sets user
    await user.click(screen.getByRole('button', { name: 'do-login' }));
    await waitFor(() => {
      expect(screen.getByTestId('user')).toHaveTextContent('user@example.com:user');
    });
    expect(loginSpy).toHaveBeenCalledTimes(2);

    // Logout -> clears user
    await user.click(screen.getByRole('button', { name: 'do-logout' }));
    await waitFor(() => {
      expect(screen.getByTestId('user')).toHaveTextContent('none');
    });
    expect(logoutSpy).toHaveBeenCalledTimes(1);
  });

  it('ignores stale /api/auth/me response after logout', async () => {
    const user = userEvent.setup();
    let resolveBootstrap!: (u: AuthUser) => void;
    vi.spyOn(authApi, 'getCurrentUser').mockReturnValueOnce(
      new Promise<AuthUser>((resolve) => {
        resolveBootstrap = resolve;
      }),
    );
    vi.spyOn(authApi, 'logout').mockResolvedValueOnce({ message: 'Logged out.' });

    render(
      <AuthProvider>
        <Probe />
      </AuthProvider>,
    );

    await user.click(screen.getByRole('button', { name: 'do-logout' }));
    await waitFor(() => {
      expect(screen.getByTestId('loading')).toHaveTextContent('false');
    });

    resolveBootstrap(fakeUser);
    await waitFor(() => {
      expect(screen.getByTestId('user')).toHaveTextContent('none');
    });
  });
});
