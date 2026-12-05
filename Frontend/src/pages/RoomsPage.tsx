import { useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { MoodForm, type MoodChoice } from "@/components/MoodForm";
import { ErrorState, Loading } from "@/components/States";
import { useCreateRoom, useJoinRoom, useMoods } from "@/hooks/api";

export default function RoomsPage() {
  const moods = useMoods();
  const create = useCreateRoom();
  const join = useJoinRoom();
  const navigate = useNavigate();
  const [code, setCode] = useState("");

  function onCreate(choice: MoodChoice) {
    create.mutate({ ...choice, k: 10 }, { onSuccess: (room) => navigate(`/rooms/${room.code}`) });
  }
  function onJoin(e: FormEvent) {
    e.preventDefault();
    join.mutate(code.trim().toUpperCase(), { onSuccess: (room) => navigate(`/rooms/${room.code}`) });
  }

  return (
    <div className="space-y-8">
      <h1 className="text-2xl font-bold">Group rooms</h1>
      <section aria-labelledby="join" className="space-y-2">
        <h2 id="join" className="text-lg font-semibold">
          Join a room
        </h2>
        <form onSubmit={onJoin} className="flex gap-2">
          <label htmlFor="room-code" className="sr-only">
            Room code
          </label>
          <input
            id="room-code"
            value={code}
            onChange={(e) => setCode(e.target.value)}
            placeholder="Room code"
            autoComplete="off"
            className="input uppercase"
            minLength={4}
            maxLength={12}
            required
          />
          <button type="submit" className="btn-primary" disabled={join.isPending}>
            {join.isPending ? "Joining…" : "Join"}
          </button>
        </form>
        {join.isError && <ErrorState error={join.error} />}
      </section>
      <section aria-labelledby="create" className="space-y-2">
        <h2 id="create" className="text-lg font-semibold">
          Create a room
        </h2>
        {moods.isPending && <Loading label="Loading moods" />}
        {moods.isError && <ErrorState error={moods.error} onRetry={() => void moods.refetch()} />}
        {moods.data && (
          <MoodForm
            moods={moods.data}
            submitLabel="Create room"
            pending={create.isPending}
            onSubmit={onCreate}
          />
        )}
        {create.isError && <ErrorState error={create.error} />}
      </section>
    </div>
  );
}
