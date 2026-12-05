/**
 * The page a passwordless sign-in link opens (`/auth/finish?...`). It finishes the sign-in with the email saved when
 * the link was sent; on another device it asks for the email first. Then it goes back to the swipe flow, where the
 * guest's night is synced to the account (`useAccountSync`).
 */
import { useEffect, useRef, useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { Frame, Wordmark } from "@/components/Layout";
import { EMAIL_KEY } from "@/components/SignInSheet";
import { authErrorText } from "@/lib/auth";
import { getAuth } from "@/services";
import { useAuth } from "@/store/auth";
import { useSession } from "@/store/session";
import { useUi } from "@/store/ui";

type Step = "checking" | "ask" | "working" | "invalid" | "failed";

export default function AuthFinish() {
  const navigate = useNavigate();
  const ready = useAuth((s) => s.ready);
  const [step, setStep] = useState<Step>("checking");
  const [email, setEmail] = useState("");
  const [error, setError] = useState<string | null>(null);
  const started = useRef(false);

  const finish = async (address: string) => {
    setStep("working");
    setError(null);
    try {
      await getAuth().completeEmailLink(address, window.location.href);
      window.localStorage.removeItem(EMAIL_KEY);
      useUi.getState().showToast("Signed in");
      navigate(useSession.getState().moods.length ? "/swipe" : "/mood", { replace: true });
    } catch (e) {
      setError(authErrorText(e));
      setStep("failed");
    }
  };

  useEffect(() => {
    if (!ready || started.current) return;
    started.current = true;
    void (async () => {
      if (!(await getAuth().isEmailLink(window.location.href))) {
        setStep("invalid");
        return;
      }
      const saved = window.localStorage.getItem(EMAIL_KEY);
      if (saved) await finish(saved);
      else setStep("ask");
    })();
    // finish only reads stable values; the effect runs once when auth is ready
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready]);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const value = email.trim();
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(value)) {
      setError("Enter the email address the link was sent to.");
      return;
    }
    void finish(value);
  };
  const again = () => {
    navigate("/", { replace: true });
    useUi.getState().openSignIn();
  };

  return (
    <Frame>
      <div className="page finish">
        <div className="bar">
          <Wordmark />
        </div>
        <div className="finish-body">
          {step === "checking" || step === "working" ? (
            <div role="status" className="finish-wait">
              <span className="spin" aria-hidden="true" />
              <h1 className="h">Signing you in…</h1>
            </div>
          ) : step === "ask" || (step === "failed" && email) ? (
            <form onSubmit={submit} noValidate>
              <h1 className="h">Confirm your email</h1>
              <p>You opened the link on a different device or browser. Enter the email you asked it for.</p>
              <label htmlFor="finish-email" className="sr-only">
                Email
              </label>
              <input
                id="finish-email"
                className="field"
                type="email"
                autoComplete="email"
                placeholder="you@school.edu"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
              {error ? (
                <p className="formerr" role="alert">
                  {error}
                </p>
              ) : null}
              <button type="submit" className="cta">
                Finish signing in
              </button>
            </form>
          ) : (
            <div>
              <h1 className="h">
                {step === "invalid" ? "This link doesn't sign you in" : "We couldn't sign you in"}
              </h1>
              <p role={step === "failed" ? "alert" : undefined}>
                {step === "invalid"
                  ? "It isn't a VibeSpace sign-in link, or it was cut short. Ask for a new one."
                  : error}
              </p>
              <button type="button" className="cta" onClick={again}>
                Send a new link
              </button>
              <button type="button" className="textlink" onClick={() => navigate("/", { replace: true })}>
                Keep guest mode
              </button>
            </div>
          )}
        </div>
      </div>
    </Frame>
  );
}
