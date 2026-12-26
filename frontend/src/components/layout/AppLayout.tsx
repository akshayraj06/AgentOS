import { useCallback, useEffect, useState } from 'react';
import { Outlet, useNavigate } from 'react-router-dom';
import { listApprovals } from '../../api/approvals';
import { getHealth } from '../../api/system';
import { useAuth } from '../../context/AuthContext';
import type { HealthResponse } from '../../types/api';
import { Header } from './Header';
import { Sidebar } from './Sidebar';

export interface AppLayoutOutletContext {
  health: HealthResponse | null;
  healthError: string | null;
  refreshHealth: () => void;
  pendingApprovalCount: number | null;
  refreshPendingCount: () => void;
}

export function AppLayout() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [checkingHealth, setCheckingHealth] = useState(false);
  const [pendingApprovalCount, setPendingApprovalCount] = useState<number | null>(null);
  const [loggingOut, setLoggingOut] = useState(false);

  const handleLogout = useCallback(async () => {
    if (loggingOut) {
      return;
    }
    setLoggingOut(true);
    try {
      await logout();
      navigate('/login', { replace: true });
    } finally {
      setLoggingOut(false);
    }
  }, [loggingOut, logout, navigate]);

  const refreshPendingCount = useCallback(() => {
    listApprovals({ status: 'pending', skip: 0, limit: 1 })
      .then((res) => setPendingApprovalCount(res.total))
      .catch(() => setPendingApprovalCount(null));
  }, []);

  const refreshHealth = useCallback(() => {
    setCheckingHealth(true);
    getHealth()
      .then((res) => {
        setHealth(res);
        setHealthError(null);
      })
      .catch((err) => {
        setHealth(null);
        setHealthError(err instanceof Error ? err.message : 'Backend unavailable.');
      })
      .finally(() => {
        setCheckingHealth(false);
      });
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setCheckingHealth(true);
    getHealth(controller.signal)
      .then((res) => {
        setHealth(res);
        setHealthError(null);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setHealth(null);
        setHealthError(err instanceof Error ? err.message : 'Backend unavailable.');
      })
      .finally(() => {
        if (!controller.signal.aborted) setCheckingHealth(false);
      });
    listApprovals({ status: 'pending', skip: 0, limit: 1 }, controller.signal)
      .then((res) => setPendingApprovalCount(res.total))
      .catch(() => {
        if (!controller.signal.aborted) setPendingApprovalCount(null);
      });
    return () => controller.abort();
  }, []);

  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-100">
      <Sidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        pendingApprovalCount={pendingApprovalCount}
      />
      <div className="flex min-w-0 flex-1 flex-col">
        <Header
          onMenuClick={() => setSidebarOpen(true)}
          health={health}
          healthError={healthError}
          checkingHealth={checkingHealth}
          onRefreshHealth={refreshHealth}
          user={user}
          loggingOut={loggingOut}
          onLogout={() => {
            void handleLogout();
          }}
        />
        <main className="flex-1 p-4 sm:p-6 lg:p-8">
          <div className="mx-auto max-w-6xl">
            <Outlet
              context={
                {
                  health,
                  healthError,
                  refreshHealth,
                  pendingApprovalCount,
                  refreshPendingCount,
                } satisfies AppLayoutOutletContext
              }
            />
          </div>
        </main>
      </div>
    </div>
  );
}
