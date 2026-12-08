/** Watch party pieces shared by the party and match screens: the invite QR, "End party" and the ended screen. */
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { inviteLink, partyApi } from "@/api/party";
import { Confirm } from "@/components/Confirm";
import { Empty } from "@/components/States";
import { useUi } from "@/store/ui";

/** The invite link as a QR code ("Show QR"); the qrcode library loads only when it is opened. */
export function InviteQr({ code }: { code: string }) {
  const [open, setOpen] = useState(false);
  const [src, setSrc] = useState<string | null>(null);
  useEffect(() => {
    if (!open || src) return;
    let stop = false;
    import("qrcode")
      .then((qr) => qr.toDataURL(inviteLink(code), { margin: 1, width: 220 }))
      .then(
        (url) => {
          if (!stop) setSrc(url);
        },
        () => undefined,
      );
    return () => {
      stop = true;
    };
  }, [open, src, code]);
  return (
    <>
      <button type="button" className="link" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? "Hide QR" : "Show QR"}
      </button>
      {open ? (
        <div className="pqr">
          {src ? (
            <img src={src} alt={`QR code to join party ${code}`} width={180} height={180} />
          ) : (
            <span>Making the QR code…</span>
          )}
        </div>
      ) : null}
    </>
  );
}

/** Host only: end the party for everyone (asks first). */
export function EndParty({ code, token, onEnded }: { code: string; token: string; onEnded: () => void }) {
  const [asking, setAsking] = useState(false);
  const showToast = useUi((s) => s.showToast);
  const end = async () => {
    setAsking(false);
    try {
      await partyApi.close(code, token);
      onEnded();
    } catch (e) {
      showToast(e instanceof Error ? e.message : "Could not end the party");
    }
  };
  return (
    <>
      <button type="button" className="textlink" onClick={() => setAsking(true)}>
        End party
      </button>
      {asking ? (
        <Confirm
          title="End this party?"
          text="Everyone in the party stops swiping and sees that you ended it."
          yes="End party"
          onYes={() => void end()}
          onClose={() => setAsking(false)}
        />
      ) : null}
    </>
  );
}

export function PartyClosed({ host = false, expired = false }: { host?: boolean; expired?: boolean }) {
  return (
    <div className="page party" style={{ gap: 14 }}>
      <Empty
        title={expired ? "This party has ended" : host ? "You ended this party" : "The host ended this party"}
      >
        <span>Thanks for swiping together.</span>
        <Link to="/mood" className="cta" style={{ width: 220 }}>
          Start your own
        </Link>
      </Empty>
    </div>
  );
}
