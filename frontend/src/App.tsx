import { lazy, Suspense } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { SeenSheet } from "@/components/SeenSheet";
import { SignInSheet } from "@/components/SignInSheet";
import { Toast } from "@/components/Toast";
import { useAccountSync, useAuthBridge, useTheme } from "@/hooks/useAppEffects";

const Landing = lazy(() => import("@/pages/Landing"));
const Mood = lazy(() => import("@/pages/Mood"));
const Swipe = lazy(() => import("@/pages/Swipe"));
const Details = lazy(() => import("@/pages/Details"));
const Match = lazy(() => import("@/pages/Match"));
const Matches = lazy(() => import("@/pages/Matches"));
const Profile = lazy(() => import("@/pages/Profile"));
const AuthFinish = lazy(() => import("@/pages/AuthFinish"));
const NotFound = lazy(() => import("@/pages/NotFound"));
const PartyNew = lazy(() => import("@/pages/PartyNew"));
const Party = lazy(() => import("@/pages/Party"));
const PartyMatch = lazy(() => import("@/pages/PartyMatch"));

export default function App() {
  useTheme();
  useAuthBridge();
  useAccountSync();
  return (
    <>
      <a href="#main" className="sr-only focus:not-sr-only">
        Skip to content
      </a>
      <Suspense fallback={<div className="shell" aria-busy="true" />}>
        <Routes>
          <Route path="/" element={<Landing />} />
          <Route path="/mood" element={<Mood />} />
          <Route path="/swipe" element={<Swipe />} />
          <Route path="/movie/:idSlug" element={<Details />} />
          <Route path="/match" element={<Match />} />
          <Route path="/matches" element={<Matches />} />
          <Route path="/profile" element={<Profile />} />
          <Route path="/party/new" element={<PartyNew />} />
          <Route path="/party/:code" element={<Party />} />
          <Route path="/party/:code/match" element={<PartyMatch />} />
          <Route path="/auth/finish" element={<AuthFinish />} />
          <Route path="/home" element={<Navigate to="/" replace />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </Suspense>
      <SeenSheet />
      <SignInSheet />
      <Toast />
    </>
  );
}
