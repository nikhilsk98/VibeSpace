/** Page 2: mood check. Up to 3 moods (a 4th replaces the oldest) and an optional "right now" feeling. */
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Frame, LaptopHeader, Who, Wordmark } from "@/components/Layout";
import { LAPTOP, useMedia } from "@/hooks/useMedia";
import { FEELINGS, MOODS, toggleMood } from "@/lib/moods";
import { useDeck } from "@/store/deck";
import { useSession } from "@/store/session";
import { useUi } from "@/store/ui";

export default function Mood() {
  const laptop = useMedia(LAPTOP);
  const navigate = useNavigate();
  const moods = useSession((s) => s.moods);
  const feeling = useSession((s) => s.feeling);
  const setMoods = useSession((s) => s.setMoods);
  const setFeeling = useSession((s) => s.setFeeling);
  const [nowOpen, setNowOpen] = useState(feeling !== null);

  return (
    <Frame tabs={false} header={<LaptopHeader right={<Who guest="pill" />} />}>
      <div
        className="page"
        style={laptop ? { alignItems: "center", gap: 16, paddingTop: 70, maxWidth: "none" } : { gap: 14 }}
      >
        <div className="bar phone-only">
          <Wordmark />
          <Who guest="pill" />
        </div>
        <h1 className="h" style={{ fontSize: laptop ? 34 : 27, marginTop: laptop ? 0 : 18 }}>
          How do you want to feel tonight?
        </h1>
        <p
          id="mood-hint"
          style={{
            margin: laptop ? "-6px 0 8px" : "-4px 0 4px",
            fontSize: laptop ? 14 : 13,
            color: "var(--muted-text)",
          }}
        >
          Pick up to 3.
        </p>
        <div className="moodgrid" role="group" aria-label="Moods" aria-describedby="mood-hint">
          {MOODS.map((m) => (
            <button
              key={m.id}
              type="button"
              className="mood"
              aria-pressed={moods.includes(m.id)}
              onClick={() => {
                const hadSwipes = useSession.getState().swipes.length > 0;
                setMoods(toggleMood(moods, m.id));
                if (hadSwipes && useSession.getState().swipes.length === 0) {
                  useDeck.setState({ cards: [], key: "" });
                  useUi.getState().showToast("New mood, fresh deck: tonight's swipes start over");
                }
              }}
            >
              {m.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="link"
          aria-expanded={nowOpen}
          aria-controls="now-row"
          style={{ marginTop: laptop ? 14 : 10 }}
          onClick={() => {
            if (nowOpen) setFeeling(null);
            setNowOpen(!nowOpen);
          }}
        >
          {nowOpen ? "Right now I feel (optional)" : "+ Add how you feel right now (optional)"}
        </button>
        {nowOpen ? (
          <div
            className="nowrow"
            id="now-row"
            role="group"
            aria-label="Right now I feel"
            style={laptop ? { maxWidth: 640, flexWrap: "wrap", justifyContent: "center" } : undefined}
          >
            {FEELINGS.map((f) => (
              <button
                key={f.id}
                type="button"
                aria-pressed={feeling === f.id}
                onClick={() => setFeeling(feeling === f.id ? null : f.id)}
              >
                {f.label}
              </button>
            ))}
          </div>
        ) : null}
        <div style={laptop ? { marginTop: 22 } : { marginTop: "auto" }}>
          <button
            type="button"
            className="cta"
            style={laptop ? { width: 280 } : undefined}
            disabled={moods.length === 0}
            onClick={() => navigate("/swipe")}
          >
            Start swiping
          </button>
          {moods.length === 0 ? (
            <p className="note" role="status">
              Pick at least one mood to start.
            </p>
          ) : null}
        </div>
      </div>
    </Frame>
  );
}
