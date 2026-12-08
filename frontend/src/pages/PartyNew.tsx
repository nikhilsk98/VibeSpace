/** Watch party, step 1: name yourself and start a party with tonight's moods. */
import { useState, type FormEvent } from "react";
import { Navigate, useNavigate } from "react-router-dom";
import { partyApi, partyErrorText } from "@/api/party";
import { Frame, LaptopHeader, Wordmark } from "@/components/Layout";
import { moodsText } from "@/lib/moods";
import { useAuth } from "@/store/auth";
import { usePartyStore } from "@/store/party";
import { useSession } from "@/store/session";
import { useSettings } from "@/store/settings";

export function NameForm({
  submit,
  busy,
  error,
  onSubmit,
}: {
  submit: string;
  busy: boolean;
  error: string | null;
  onSubmit: (name: string) => void;
}) {
  // signed in: start with the account's name (still editable)
  const [name, setName] = useState(() => (useAuth.getState().user?.displayName ?? "").slice(0, 24));
  const clean = name.trim();
  const send = (e: FormEvent) => {
    e.preventDefault();
    if (clean && !busy) onSubmit(clean);
  };
  return (
    <form onSubmit={send} style={{ display: "flex", flexDirection: "column", gap: 12, width: "100%" }}>
      <label htmlFor="party-name" style={{ fontWeight: 700, color: "var(--title)" }}>
        Your name
      </label>
      <input
        id="party-name"
        className="field"
        value={name}
        maxLength={24}
        required
        autoComplete="nickname"
        placeholder="So friends know it's you"
        onChange={(e) => setName(e.target.value)}
      />
      {error ? (
        <p className="formerr" role="alert">
          {error}
        </p>
      ) : null}
      <button type="submit" className="cta" disabled={!clean || busy}>
        {busy ? "One moment…" : submit}
      </button>
    </form>
  );
}

export default function PartyNew() {
  const navigate = useNavigate();
  const moods = useSession((s) => s.moods);
  const feeling = useSession((s) => s.feeling);
  const services = useSettings((s) => s.services);
  const join = usePartyStore((s) => s.join);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!moods.length) return <Navigate to="/mood" replace />;

  const start = async (name: string) => {
    setBusy(true);
    setError(null);
    try {
      const res = await partyApi.create({ moods, feeling, name, services: [...services] });
      join(res.code, res.token, res.member_id);
      navigate(`/party/${encodeURIComponent(res.code)}`);
    } catch (e) {
      setError(partyErrorText(e));
      setBusy(false);
    }
  };

  return (
    <Frame tabs={false} header={<LaptopHeader />}>
      <div className="page party" style={{ gap: 14 }}>
        <div className="bar phone-only">
          <Wordmark />
        </div>
        <h1 className="h" style={{ fontSize: 27, marginTop: 18 }}>
          Start a watch party
        </h1>
        <p style={{ margin: 0, color: "var(--muted-text)" }}>
          Everyone swipes on their own phone. VibeSpace finds the movie the whole group likes.
        </p>
        <p className="moodpill" style={{ alignSelf: "flex-start", margin: 0 }}>
          <span>{moodsText(moods)}</span>
        </p>
        <NameForm submit="Start party" busy={busy} error={error} onSubmit={(n) => void start(n)} />
      </div>
    </Frame>
  );
}
