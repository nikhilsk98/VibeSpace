/**
 * Page 8: Profile. Profile card (guest or signed in), Appearance (Dark | Light), My streaming services (ticks on every
 * card), Trailers (play automatically, start with sound) and Account. Settings live on the device and, when signed
 * in, in the account too.
 */
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";
import type { MeUpdate } from "@/api/types";
import { Confirm } from "@/components/Confirm";
import { HowItWorks } from "@/components/HowItWorks";
import { Frame, LaptopHeader, Wordmark } from "@/components/Layout";
import { Skeleton } from "@/components/States";
import { LAPTOP, useMedia } from "@/hooks/useMedia";
import { clearUserState } from "@/lib/account";
import { flush } from "@/lib/swipeSync";
import { getApi, getAuth } from "@/services";
import { useAuth } from "@/store/auth";
import { refill, useDeck } from "@/store/deck";
import { useSession } from "@/store/session";
import { useSettings, type Theme } from "@/store/settings";
import { useUi } from "@/store/ui";

/** The design's first row of services; the rest are one tap away. */
const MAIN_SERVICES = 8;

/** Save a setting to the account (signed in only; the device keeps it either way). */
function saveToAccount(update: MeUpdate): void {
  if (!useAuth.getState().user) return;
  void getApi()
    .updateMe(update)
    .catch(() => useUi.getState().showToast("Couldn't save to your account. It's kept on this device."));
}

function Switch({ label, on, onChange }: { label: string; on: boolean; onChange: (on: boolean) => void }) {
  return (
    <div className="rowm">
      <span>{label}</span>
      <button
        type="button"
        className="sw"
        role="switch"
        aria-checked={on}
        aria-label={label}
        onClick={() => onChange(!on)}
      />
    </div>
  );
}

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="grp" aria-label={title}>
      <h2>{title}</h2>
      {children}
    </section>
  );
}

function ProfileCard() {
  const user = useAuth((s) => s.user);
  if (!user) {
    return (
      <div className="prof">
        <span className="av g" aria-hidden="true">
          ?
        </span>
        <div>
          <strong>Guest</strong>
          <small>Nothing is saved after you leave</small>
        </div>
        <button type="button" onClick={() => useUi.getState().openSignIn()}>
          Sign in
        </button>
      </div>
    );
  }
  const name = user.displayName || user.email?.split("@")[0] || "Signed in";
  return (
    <div className="prof">
      <span className="av" aria-hidden="true">
        {user.photoURL ? (
          <img src={user.photoURL} alt="" referrerPolicy="no-referrer" />
        ) : (
          name.trim()[0]?.toUpperCase()
        )}
      </span>
      <div>
        <strong>{name}</strong>
        {user.email ? <small>{user.email}</small> : null}
      </div>
    </div>
  );
}

export default function Profile() {
  const laptop = useMedia(LAPTOP);
  const client = useQueryClient();
  const signedIn = useAuth((s) => !!s.user);
  const { theme, autoplay, sound, services } = useSettings();
  const [sheet, setSheet] = useState<"how" | "clear" | "reset" | null>(null);
  const [allServices, setAllServices] = useState(false);
  const list = useQuery({ queryKey: ["services"], queryFn: () => getApi().services(), staleTime: 3_600_000 });

  const setTheme = (t: Theme) => {
    useSettings.getState().setTheme(t);
    saveToAccount({ theme: t });
  };
  const toggleService = (id: number) => {
    useSettings.getState().toggleService(id);
    saveToAccount({ services: useSettings.getState().services });
  };

  const appearance = (
    <Group title="Appearance">
      <div className="rowm">
        <span id="theme-label">Theme</span>
        <div className="seg3" role="group" aria-labelledby="theme-label">
          {(["dark", "light"] as const).map((t) => (
            <button key={t} type="button" aria-pressed={theme === t} onClick={() => setTheme(t)}>
              {t === "dark" ? "Dark" : "Light"}
            </button>
          ))}
        </div>
      </div>
    </Group>
  );
  const streaming = (
    <Group title="My streaming services">
      {list.data ? (
        <>
          <div className="svcs" role="group" aria-label="My streaming services" id="svcs">
            {list.data.providers
              .filter((p, i) => allServices || i < MAIN_SERVICES || services.includes(p.id))
              .map((p) => (
                <button
                  key={p.id}
                  type="button"
                  aria-pressed={services.includes(p.id)}
                  onClick={() => toggleService(p.id)}
                >
                  {p.name}
                </button>
              ))}
          </div>
          {list.data.providers.length > MAIN_SERVICES ? (
            <button
              type="button"
              className="link"
              aria-expanded={allServices}
              aria-controls="svcs"
              style={{ alignSelf: "flex-start", fontSize: 12.5 }}
              onClick={() => setAllServices(!allServices)}
            >
              {allServices ? "Show fewer" : `Show all ${list.data.providers.length} services`}
            </button>
          ) : null}
        </>
      ) : list.isError ? (
        <p style={{ margin: 0, fontSize: 12.5 }}>
          We couldn&apos;t load the services.{" "}
          <button type="button" className="link" onClick={() => void list.refetch()}>
            Try again
          </button>
        </p>
      ) : (
        <Skeleton style={{ height: 76, borderRadius: 10 }} />
      )}
      <p style={{ margin: "0 0 10px", fontSize: 11.5, color: "var(--muted-text)" }}>
        We tick these on every movie so you know what you can watch.
      </p>
    </Group>
  );
  const trailers = (
    <Group title="Trailers">
      <Switch
        label="Play trailers automatically"
        on={autoplay}
        onChange={(on) => {
          useSettings.getState().setAutoplay(on);
          saveToAccount({ trailer_autoplay: on });
        }}
      />
      <Switch
        label="Start with sound on"
        on={sound}
        onChange={(on) => {
          useSettings.getState().setSound(on);
          saveToAccount({ trailer_sound: on });
        }}
      />
    </Group>
  );
  const row = (label: ReactNode, onClick: () => void, danger = false) => (
    <button type="button" className="linkrow" onClick={onClick}>
      <span className={danger ? "danger" : undefined}>{label}</span>
      <span aria-hidden="true">{danger ? "" : "›"}</span>
    </button>
  );
  const account = (
    <Group title="Account">
      {signedIn ? (
        <>
          {row("Reset my taste", () => setSheet("reset"))}
          {row("How VibeSpace works", () => setSheet("how"))}
          {row(
            "Sign out",
            () =>
              // send the held-back swipe while it is still this account's, then sign out; the account's state is
              // wiped from the device by useAccountSync (lib/account) as soon as the sign-out lands
              void flush(0)
                .then(() => getAuth().signOut())
                .then(() => {
                  clearUserState(client);
                  useUi.getState().showToast("Signed out");
                }),
            true,
          )}
        </>
      ) : (
        <>
          {row("Clear tonight's swipes", () => setSheet("clear"))}
          {row("How VibeSpace works", () => setSheet("how"))}
        </>
      )}
    </Group>
  );

  const clearTonight = () => {
    useSession.getState().clearTonight();
    useDeck.setState({ cards: [], key: "" });
    void refill();
    setSheet(null);
    useUi.getState().showToast("Tonight's swipes are cleared");
  };
  const resetTaste = async () => {
    setSheet(null);
    try {
      await getApi().resetTaste();
      useSession.getState().clearTonight();
      useDeck.setState({ cards: [], key: "" });
      useUi.getState().showToast("Your taste is reset. Swipe to start fresh.");
    } catch {
      useUi.getState().showToast("Couldn't reset. Try again.");
    }
  };

  return (
    <Frame header={<LaptopHeader />}>
      <div
        className="page scroll"
        style={
          laptop ? { maxWidth: 900, margin: "0 auto", width: "100%", paddingTop: 30, gap: 16 } : { gap: 12 }
        }
      >
        <div className="bar phone-only">
          <Wordmark />
        </div>
        <h1 className="h" style={{ fontSize: laptop ? 30 : 26, marginTop: laptop ? 0 : 2 }}>
          Profile
        </h1>
        {laptop ? (
          <div className="lprof">
            <div>
              <ProfileCard />
              {appearance}
              {trailers}
            </div>
            <div>
              {streaming}
              {account}
            </div>
          </div>
        ) : (
          <div className="mesc">
            <ProfileCard />
            {appearance}
            {streaming}
            {trailers}
            {account}
          </div>
        )}
      </div>
      {sheet === "how" ? <HowItWorks onClose={() => setSheet(null)} /> : null}
      {sheet === "clear" ? (
        <Confirm
          title="Clear tonight's swipes?"
          text="Your likes, passes and tonight's match are removed from this device. Your mood stays."
          yes="Clear tonight"
          onYes={clearTonight}
          onClose={() => setSheet(null)}
        />
      ) : null}
      {sheet === "reset" ? (
        <Confirm
          title="Reset your taste?"
          text="We forget every swipe and rating on your account and start learning again. Saved movies and past matches stay."
          yes="Reset my taste"
          onYes={() => void resetTaste()}
          onClose={() => setSheet(null)}
        />
      ) : null}
    </Frame>
  );
}
