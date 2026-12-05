import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ErrorState } from "@/components/States";
import { useDeleteMe } from "@/hooks/api";
import { useServices } from "@/services";
import { useAuthStore } from "@/store/auth";
import { useThemeStore, type Theme } from "@/store/theme";

export default function SettingsPage() {
  const { auth } = useServices();
  const user = useAuthStore((s) => s.user);
  const { theme, setTheme } = useThemeStore();
  const del = useDeleteMe();
  const qc = useQueryClient();
  const [confirming, setConfirming] = useState(false);

  function deleteData() {
    del.mutate(undefined, {
      onSuccess: async () => {
        qc.clear();
        await auth.signOut();
      },
    });
  }

  return (
    <div className="space-y-8">
      <h1 className="text-2xl font-bold">Settings</h1>
      <section aria-labelledby="account" className="space-y-2">
        <h2 id="account" className="text-lg font-semibold">
          Account
        </h2>
        <p className="text-sm">Signed in as {user?.email ?? user?.displayName ?? "you"}</p>
        <button type="button" className="btn-secondary" onClick={() => void auth.signOut()}>
          Sign out
        </button>
      </section>
      <section aria-labelledby="appearance" className="space-y-2">
        <h2 id="appearance" className="text-lg font-semibold">
          Appearance
        </h2>
        <label className="block text-sm font-semibold">
          Theme
          <select
            value={theme}
            onChange={(e) => setTheme(e.target.value as Theme)}
            className="input mt-1 max-w-xs"
          >
            <option value="system">System</option>
            <option value="light">Light</option>
            <option value="dark">Dark</option>
          </select>
        </label>
      </section>
      <section aria-labelledby="danger" className="space-y-2">
        <h2 id="danger" className="text-lg font-semibold">
          Delete my data
        </h2>
        <p className="text-sm text-slate-600 dark:text-slate-300">
          Removes your swipes, likes, taste profile and room memberships. This cannot be undone.
        </p>
        {!confirming ? (
          <button
            type="button"
            className="btn-secondary border-red-300 text-red-700 dark:text-red-300"
            onClick={() => setConfirming(true)}
          >
            Delete my data
          </button>
        ) : (
          <div
            role="alertdialog"
            aria-labelledby="confirm-title"
            className="space-y-2 rounded-2xl border border-red-300 p-3"
          >
            <p id="confirm-title" className="font-semibold">
              Delete everything VibeSpace stores about you?
            </p>
            <div className="flex gap-2">
              <button
                type="button"
                className="btn-primary bg-red-600 hover:bg-red-700"
                onClick={deleteData}
                disabled={del.isPending}
              >
                {del.isPending ? "Deleting…" : "Yes, delete"}
              </button>
              <button type="button" className="btn-secondary" onClick={() => setConfirming(false)}>
                Cancel
              </button>
            </div>
          </div>
        )}
        {del.isError && <ErrorState error={del.error} />}
      </section>
    </div>
  );
}
