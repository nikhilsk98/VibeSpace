import { useState } from "react";
import { Navigate, useLocation } from "react-router-dom";
import { messageOf } from "@/lib/errors";
import { useServices } from "@/services";
import { useAuthStore } from "@/store/auth";

export default function SignInPage() {
  const { auth } = useServices();
  const status = useAuthStore((s) => s.status);
  const location = useLocation();
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const from = (location.state as { from?: string } | null)?.from ?? "/mood";

  if (status === "signed-in") return <Navigate to={from} replace />;

  async function signIn() {
    setPending(true);
    setError(null);
    try {
      await auth.signInWithGoogle();
    } catch (e) {
      setError(messageOf(e));
    } finally {
      setPending(false);
    }
  }

  return (
    <main
      id="main"
      className="mx-auto flex min-h-dvh max-w-md flex-col items-center justify-center gap-6 px-6 text-center"
    >
      <h1 className="text-4xl font-extrabold tracking-tight text-violet-700 dark:text-violet-300">
        VibeSpace
      </h1>
      <p className="text-lg text-slate-700 dark:text-slate-200">
        Pick a mood, swipe a few movies, and VibeSpace learns what you feel like watching tonight — alone or
        with friends.
      </p>
      <button
        type="button"
        className="btn-primary w-full py-3 text-base"
        onClick={signIn}
        disabled={pending || status === "loading"}
      >
        {pending ? "Signing in…" : "Continue with Google"}
      </button>
      {error && (
        <p role="alert" className="text-sm text-red-700 dark:text-red-300">
          {error}
        </p>
      )}
      <p className="text-xs text-slate-500 dark:text-slate-400">
        We store only your swipes and likes. You can delete them any time in Settings.
      </p>
    </main>
  );
}
