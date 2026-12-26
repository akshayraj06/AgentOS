import { Link } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';

export function NotFoundPage() {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-slate-800/80 bg-slate-900/50 px-6 py-16 text-center">
      <p className="text-sm font-semibold text-blue-400">404</p>
      <h2 className="mt-2 text-2xl font-semibold text-slate-100">
        Page not found
      </h2>
      <p className="mt-2 max-w-sm text-sm text-slate-400">
        The route you requested does not exist in the AgentOS dashboard.
      </p>
      <Link
        to="/"
        className="mt-6 inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-blue-500"
      >
        <ArrowLeft className="h-4 w-4" />
        Back to Dashboard
      </Link>
    </div>
  );
}
