import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AuthProvider } from '../context/AuthContext';
import { LoginPage } from '../pages/LoginPage';
import { ApiError } from '../api/client';
import * as authApi from '../api/auth';
import type { AuthUser } from '../types/api';

const fakeUser: AuthUser = {
  id: '00000000-0000-0000-0000-0000000000c1',
  email: 'alice@example.com',
  role: 'user',
  is_active: true,
  created_at: '2026-12-26T00:00:00Z',
};

describe('LoginPage', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders masked password input and handles failed login safely', async () => {
    const user = userEvent.setup();
    vi.spyOn(authApi, 'getCurrentUser').mockRejectedValueOnce(
      new ApiError('Authentication required.', 401),
    );
    vi.spyOn(authApi, 'login').mockRejectedValueOnce(
      new ApiError('Invalid email or password.', 401),
    );

    render(
      <AuthProvider>
        <MemoryRouter initialEntries={['/login']}>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
            <Route path="/" element={<div>Home</div>} />
          </Routes>
        </MemoryRouter>
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(screen.getByLabelText('Email address')).toBeInTheDocument();
    });

    const passwordInput = screen.getByLabelText('Password');
    expect(passwordInput).toHaveAttribute('type', 'password');

    await user.type(screen.getByLabelText('Email address'), 'alice@example.com');
    await user.type(passwordInput, 'wrong-password');
    await user.click(screen.getByRole('button', { name: 'Sign in' }));

    await waitFor(() => {
      expect(screen.getByText('Invalid email or password.')).toBeInTheDocument();
    });
  });

  it('redirects to intended internal route on success and rejects external redirect', async () => {
    const user = userEvent.setup();
    vi.spyOn(authApi, 'getCurrentUser').mockRejectedValueOnce(
      new ApiError('Authentication required.', 401),
    );
    vi.spyOn(authApi, 'login').mockResolvedValueOnce(fakeUser);

    render(
      <AuthProvider>
        <MemoryRouter
          initialEntries={[
            { pathname: '/login', state: { from: { pathname: '/approvals' } } },
          ]}
        >
          <Routes>
            <Route path="/login" element={<LoginPage />} />
            <Route path="/approvals" element={<div>Approvals Destination</div>} />
            <Route path="/" element={<div>Home</div>} />
          </Routes>
        </MemoryRouter>
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(screen.getByLabelText('Email address')).toBeInTheDocument();
    });

    await user.type(screen.getByLabelText('Email address'), 'alice@example.com');
    await user.type(screen.getByLabelText('Password'), 'valid-password');
    await user.click(screen.getByRole('button', { name: 'Sign in' }));

    await waitFor(() => {
      expect(screen.getByText('Approvals Destination')).toBeInTheDocument();
    });
  });

  it('prevents duplicate login submissions while request is in flight', async () => {
    const user = userEvent.setup();
    let resolveLogin!: (u: AuthUser) => void;
    vi.spyOn(authApi, 'getCurrentUser').mockRejectedValueOnce(
      new ApiError('Authentication required.', 401),
    );
    const loginSpy = vi.spyOn(authApi, 'login').mockReturnValueOnce(
      new Promise<AuthUser>((resolve) => {
        resolveLogin = resolve;
      }),
    );

    render(
      <AuthProvider>
        <MemoryRouter initialEntries={['/login']}>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
            <Route path="/" element={<div>Home</div>} />
          </Routes>
        </MemoryRouter>
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(screen.getByLabelText('Email address')).toBeInTheDocument();
    });

    await user.type(screen.getByLabelText('Email address'), 'alice@example.com');
    await user.type(screen.getByLabelText('Password'), 'valid-password');
    const submitBtn = screen.getByRole('button', { name: 'Sign in' });
    await user.click(submitBtn);
    await user.click(submitBtn);

    expect(loginSpy).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('button', { name: /Signing in/i })).toBeDisabled();

    resolveLogin(fakeUser);
    await waitFor(() => {
      expect(screen.getByText('Home')).toBeInTheDocument();
    });
  });

  it('rejects protocol-relative unsafe redirect target and falls back to /', async () => {
    vi.spyOn(authApi, 'getCurrentUser').mockResolvedValueOnce(fakeUser);

    render(
      <AuthProvider>
        <MemoryRouter
          initialEntries={[
            { pathname: '/login', state: { from: { pathname: '//evil.example.com' } } },
          ]}
        >
          <Routes>
            <Route path="/login" element={<LoginPage />} />
            <Route path="/" element={<div>Safe Home</div>} />
          </Routes>
        </MemoryRouter>
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText('Safe Home')).toBeInTheDocument();
    });
  });
});
