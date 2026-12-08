/** "Sign in to VibeSpace": Google in one tap or a passwordless email link; "Not now" keeps guest mode. */
import { useState, type FormEvent } from "react";
import { authErrorText } from "@/lib/auth";
import { getAuth } from "@/services";
import { useAuth } from "@/store/auth";
import { useUi } from "@/store/ui";
import { Sheet } from "./Sheet";

export { EMAIL_KEY } from "@/lib/account";
import { EMAIL_KEY } from "@/lib/account";

export function SignInSheet() {
  const { signInOpen, signInReason, closeSignIn, showToast } = useUi();
  const available = useAuth((s) => s.available);
  const [email, setEmail] = useState("");
  const [busy, setBusy] = useState<"google" | "email" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sent, setSent] = useState(false);
  if (!signInOpen) return null;

  const close = () => {
    setError(null);
    setSent(false);
    closeSignIn();
  };
  const google = async () => {
    setBusy("google");
    setError(null);
    try {
      await getAuth().signInWithGoogle();
      close();
      showToast("Signed in");
    } catch (e) {
      setError(authErrorText(e));
    } finally {
      setBusy(null);
    }
  };
  const emailLink = async (e: FormEvent) => {
    e.preventDefault();
    const value = email.trim();
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(value)) {
      setError("Enter your email address.");
      return;
    }
    setBusy("email");
    setError(null);
    try {
      await getAuth().sendEmailLink(value, `${window.location.origin}/auth/finish`);
      window.localStorage.setItem(EMAIL_KEY, value);
      setSent(true);
    } catch (err) {
      setError(authErrorText(err));
    } finally {
      setBusy(null);
    }
  };

  return (
    <Sheet label="Sign in to VibeSpace" onClose={close} initialFocus=".google">
      <h2>Sign in to VibeSpace</h2>
      {signInReason ? <p style={{ fontSize: 13 }}>{signInReason}</p> : null}
      <ul className="perks">
        <li>Keep your matches and watchlist</li>
        <li>Remember your streaming services</li>
        <li>Better picks the more you swipe</li>
      </ul>
      <button type="button" className="google" onClick={google} disabled={!available || busy !== null}>
        <b aria-hidden="true">G</b>
        {busy === "google" ? "Opening Google…" : "Continue with Google"}
      </button>
      <div className="or">or</div>
      {sent ? (
        <p className="formok" role="status">
          Link sent. Check your inbox at {email.trim()}.
        </p>
      ) : (
        <form onSubmit={emailLink} style={{ display: "flex", flexDirection: "column", gap: 12 }} noValidate>
          <label htmlFor="signin-email" className="sr-only">
            Email
          </label>
          <input
            id="signin-email"
            className="field"
            type="email"
            autoComplete="email"
            placeholder="you@school.edu"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            disabled={!available}
          />
          <button type="submit" className="outline" disabled={!available || busy !== null}>
            {busy === "email" ? "Sending…" : "Email me a sign-in link"}
          </button>
        </form>
      )}
      {error ? (
        <p className="formerr" role="alert">
          {error}
        </p>
      ) : null}
      {!available ? (
        <p className="legal">Sign-in isn't available right now. You can keep using guest mode.</p>
      ) : null}
      <button type="button" className="textlink" onClick={close}>
        Not now, keep guest mode
      </button>
      <p className="legal">No password needed. We only use your email to sign you in.</p>
    </Sheet>
  );
}
