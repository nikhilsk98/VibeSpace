import { EmptyState, ErrorState, Loading } from "@/components/States";
import { TasteRadar } from "@/components/TasteRadar";
import { useLikes, useMe } from "@/hooks/api";

export default function ProfilePage() {
  const me = useMe();
  const likes = useLikes();
  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold">Your profile</h1>
      {me.isPending && <Loading label="Loading your profile" />}
      {me.isError && <ErrorState error={me.error} onRetry={() => void me.refetch()} />}
      {me.data && (
        <section aria-labelledby="taste" className="space-y-2">
          <h2 id="taste" className="text-lg font-semibold">
            Taste · {me.data.n_likes} likes in {me.data.n_sessions} sessions
          </h2>
          {me.data.profile_dna ? (
            <TasteRadar dna={me.data.profile_dna} />
          ) : (
            <EmptyState title="No taste profile yet">Like a few movies to build it.</EmptyState>
          )}
        </section>
      )}
      <section aria-labelledby="liked" className="space-y-2">
        <h2 id="liked" className="text-lg font-semibold">
          Liked movies
        </h2>
        {likes.isPending && <Loading label="Loading your likes" />}
        {likes.isError && <ErrorState error={likes.error} onRetry={() => void likes.refetch()} />}
        {likes.data && likes.data.likes.length === 0 && (
          <EmptyState title="Nothing liked yet">Swipe right on a movie you'd watch.</EmptyState>
        )}
        {likes.data && likes.data.likes.length > 0 && (
          <ul className="divide-y divide-slate-200 dark:divide-slate-800" data-testid="likes-list">
            {likes.data.likes.map((l) => (
              <li key={l.movie_id} className="flex items-center gap-3 py-2">
                <span aria-hidden="true">{l.action === "love" ? "♥" : "✓"}</span>
                <span className="font-medium">{l.title}</span>
                <span className="text-sm text-slate-500 dark:text-slate-400">{l.year ?? ""}</span>
                <span className="ml-auto text-xs capitalize text-slate-500 dark:text-slate-400">
                  {l.genres.slice(0, 2).join(", ").replace(/_/g, " ")}
                </span>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
