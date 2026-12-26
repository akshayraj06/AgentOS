import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import {
  getCurrentUser,
  login as loginRequest,
  logout as logoutRequest,
} from '../api/auth';
import { ApiError, setUnauthorizedHandler } from '../api/client';
import type { AuthUser, LoginRequest } from '../types/api';

export interface AuthContextValue {
  user: AuthUser | null;
  loading: boolean;
  error: string | null;
  login: (payload: LoginRequest) => Promise<AuthUser>;
  logout: () => Promise<void>;
  refreshSession: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export interface AuthProviderProps {
  children: ReactNode;
}

export function AuthProvider({ children }: AuthProviderProps) {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Monotonic epoch prevents stale async responses from restoring state after
  // logout, session expiry, or a newer auth transition.
  const epochRef = useRef(0);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const clearAuthenticatedUser = useCallback((message: string | null = null) => {
    epochRef.current += 1;
    if (!mountedRef.current) {
      return;
    }
    setUser(null);
    setError(message);
    setLoading(false);
  }, []);

  const refreshSession = useCallback(async () => {
    const currentEpoch = ++epochRef.current;
    setLoading(true);
    try {
      const currentUser = await getCurrentUser();
      if (!mountedRef.current || epochRef.current !== currentEpoch) {
        return;
      }
      setUser(currentUser);
      setError(null);
    } catch (err) {
      if (!mountedRef.current || epochRef.current !== currentEpoch) {
        return;
      }
      setUser(null);
      if (err instanceof ApiError && err.status === 401) {
        setError(null);
      } else {
        setError(
          err instanceof Error
            ? err.message
            : 'Unable to verify authentication session.',
        );
      }
    } finally {
      if (mountedRef.current && epochRef.current === currentEpoch) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(() => {
      clearAuthenticatedUser('Your session has expired. Please sign in again.');
    });
    return () => {
      setUnauthorizedHandler(null);
    };
  }, [clearAuthenticatedUser]);

  useEffect(() => {
    const controller = new AbortController();
    const currentEpoch = ++epochRef.current;
    setLoading(true);

    getCurrentUser(controller.signal)
      .then((currentUser) => {
        if (controller.signal.aborted || !mountedRef.current || epochRef.current !== currentEpoch) {
          return;
        }
        setUser(currentUser);
        setError(null);
      })
      .catch((err) => {
        if (controller.signal.aborted || !mountedRef.current || epochRef.current !== currentEpoch) {
          return;
        }
        setUser(null);
        if (err instanceof ApiError && err.status === 401) {
          setError(null);
        } else {
          setError(
            err instanceof Error
              ? err.message
              : 'Unable to verify authentication session.',
          );
        }
      })
      .finally(() => {
        if (!controller.signal.aborted && mountedRef.current && epochRef.current === currentEpoch) {
          setLoading(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, []);

  const login = useCallback(async (payload: LoginRequest): Promise<AuthUser> => {
    const currentEpoch = ++epochRef.current;
    setError(null);
    try {
      const authenticatedUser = await loginRequest(payload);
      if (!mountedRef.current || epochRef.current !== currentEpoch) {
        return authenticatedUser;
      }
      setUser(authenticatedUser);
      setError(null);
      setLoading(false);
      return authenticatedUser;
    } catch (err) {
      const safeMessage =
        err instanceof ApiError
          ? err.status === 401
            ? 'Invalid email or password.'
            : err.message
          : 'Unable to sign in right now. Please try again.';
      if (mountedRef.current && epochRef.current === currentEpoch) {
        setUser(null);
        setError(safeMessage);
        setLoading(false);
      }
      throw new ApiError(
        safeMessage,
        err instanceof ApiError ? err.status : 0,
        err instanceof ApiError ? err.isNetworkError : false,
      );
    }
  }, []);

  const logout = useCallback(async (): Promise<void> => {
    epochRef.current += 1;
    try {
      await logoutRequest();
    } catch {
      // Clear local session state even if the server session was already gone.
    } finally {
      if (mountedRef.current) {
        setUser(null);
        setError(null);
        setLoading(false);
      }
    }
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({ user, loading, error, login, logout, refreshSession }),
    [user, loading, error, login, logout, refreshSession],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used within an AuthProvider.');
  }
  return ctx;
}
