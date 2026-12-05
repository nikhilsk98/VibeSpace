/** Any unknown path: a short note and the way back into the flow. */
import { Link } from "react-router-dom";
import { Frame, LaptopHeader, Wordmark } from "@/components/Layout";
import { useSession } from "@/store/session";

export default function NotFound() {
  const hasMoods = useSession((s) => s.moods.length > 0);
  return (
    <Frame header={<LaptopHeader />}>
      <div className="page finish">
        <div className="bar phone-only">
          <Wordmark />
        </div>
        <div className="finish-body">
          <div>
            <p className="nf-code" aria-hidden="true">
              404
            </p>
            <h1 className="h">This page isn&apos;t here</h1>
            <p>The link may be old or mistyped. Your swipes are safe.</p>
            <Link className="cta" to={hasMoods ? "/swipe" : "/mood"}>
              {hasMoods ? "Back to swiping" : "Pick a mood"}
            </Link>
            <Link className="textlink" to="/">
              Go to the start
            </Link>
          </div>
        </div>
      </div>
    </Frame>
  );
}
