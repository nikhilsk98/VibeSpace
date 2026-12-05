/** The signed-in person's saved list (+ Save). Guests are asked to sign in. */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { SavedList } from "@/api/types";
import { getApi } from "@/services";
import { useAuth } from "@/store/auth";
import { useUi } from "@/store/ui";

export function useSaved() {
  const uid = useAuth((s) => s.user?.uid ?? null);
  const client = useQueryClient();
  const key = ["saved", uid];
  const list = useQuery({
    queryKey: key,
    queryFn: () => getApi().saved(),
    enabled: !!uid,
    staleTime: 60_000,
  });
  const ids = new Set((list.data?.items ?? []).map((i) => i.movie.id));

  const toggle = useMutation({
    mutationFn: async ({ id, saved }: { id: number; saved: boolean }) => {
      if (saved) await getApi().unsave(id);
      else await getApi().save(id);
      return { id, saved: !saved };
    },
    onSuccess: ({ saved }) => {
      useUi.getState().showToast(saved ? "Saved for later" : "Removed from saved");
      void client.invalidateQueries({ queryKey: key });
    },
    onError: () => useUi.getState().showToast("Couldn't save. Try again."),
    onMutate: async ({ id, saved }) => {
      await client.cancelQueries({ queryKey: key });
      const before = client.getQueryData<SavedList>(key);
      if (before && saved)
        client.setQueryData<SavedList>(key, { items: before.items.filter((i) => i.movie.id !== id) });
      return { before };
    },
  });

  return {
    signedIn: !!uid,
    list,
    isSaved: (id: number) => ids.has(id),
    toggle(id: number) {
      if (!uid) {
        useUi.getState().openSignIn("Sign in to save movies for later.");
        return;
      }
      toggle.mutate({ id, saved: ids.has(id) });
    },
    pending: toggle.isPending,
  };
}
