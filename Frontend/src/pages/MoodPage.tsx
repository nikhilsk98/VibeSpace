import { useNavigate } from "react-router-dom";
import { MoodForm, type MoodChoice } from "@/components/MoodForm";
import { ErrorState, Loading } from "@/components/States";
import { useCreateSession, useMoods } from "@/hooks/api";
import { useDeckStore } from "@/store/deck";

export default function MoodPage() {
  const moods = useMoods();
  const create = useCreateSession();
  const setCards = useDeckStore((s) => s.setCards);
  const navigate = useNavigate();

  function start(choice: MoodChoice) {
    create.mutate(
      { ...choice, k: 10 },
      {
        onSuccess: (session) => {
          setCards(session.session_id, session.cards);
          navigate(`/deck/${session.session_id}`);
        },
      },
    );
  }

  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-bold">Pick a mood</h1>
      {moods.isPending && <Loading label="Loading moods" />}
      {moods.isError && <ErrorState error={moods.error} onRetry={() => void moods.refetch()} />}
      {moods.data && (
        <MoodForm
          moods={moods.data}
          submitLabel="Start swiping"
          pending={create.isPending}
          onSubmit={start}
        />
      )}
      {create.isError && <ErrorState error={create.error} />}
    </div>
  );
}
