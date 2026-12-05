import { Link } from "react-router-dom";

export default function NotFoundPage() {
  return (
    <div className="space-y-3 text-center">
      <h1 className="text-2xl font-bold">Page not found</h1>
      <Link to="/mood" className="font-semibold text-violet-700 underline dark:text-violet-300">
        Back to moods
      </Link>
    </div>
  );
}
