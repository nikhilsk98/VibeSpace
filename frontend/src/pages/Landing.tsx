/** Page 1: landing. "Find my movie" starts guest mode; "Sign in" opens the sign-in sheet. */
import { Link } from "react-router-dom";
import { LaptopHeader, Who, Wordmark } from "@/components/Layout";
import { PosterWall } from "@/components/PosterWall";
import { LAPTOP, useMedia } from "@/hooks/useMedia";

export default function Landing() {
  const laptop = useMedia(LAPTOP);
  return (
    <div className="shell relative overflow-hidden">
      <PosterWall columns={laptop ? 5 : 3} />
      <div className="fade" />
      <LaptopHeader nav={false} />
      <main
        id="main"
        className="page relative z-[2]"
        style={laptop ? { maxWidth: "none", padding: 0 } : { paddingBottom: 26 }}
      >
        <div className="bar phone-only">
          <Wordmark />
          <Who />
        </div>
        <div
          className="mt-auto lap:mt-0"
          style={laptop ? { padding: "110px 60px", maxWidth: 560 } : undefined}
        >
          <h1 className="h" style={{ fontSize: laptop ? 48 : 31 }}>
            Pick a mood.
            <br />
            We&apos;ll pick the movie.
          </h1>
          <p style={{ margin: laptop ? "14px 0 28px" : "10px 0 20px", fontSize: laptop ? 16 : 13.5 }}>
            Swipe through trailers matched to how you want to feel.
          </p>
          <Link to="/mood" className="cta" style={laptop ? { width: 260 } : undefined}>
            Find my movie
          </Link>
          <p className="note" style={laptop ? { textAlign: "left" } : undefined}>
            Starts in <b>guest mode</b>. Sign in anytime to save your matches.
          </p>
        </div>
      </main>
    </div>
  );
}
