import { lazy, Suspense } from "react";
import { Navigate, type RouteObject } from "react-router-dom";
import { Layout } from "@/components/Layout";
import { RequireAuth } from "@/components/RequireAuth";
import { Loading } from "@/components/States";

const SignInPage = lazy(() => import("@/pages/SignInPage"));
const MoodPage = lazy(() => import("@/pages/MoodPage"));
const DeckPage = lazy(() => import("@/pages/DeckPage"));
const ProfilePage = lazy(() => import("@/pages/ProfilePage"));
const RoomsPage = lazy(() => import("@/pages/RoomsPage"));
const RoomPage = lazy(() => import("@/pages/RoomPage"));
const JoinPage = lazy(() => import("@/pages/JoinPage"));
const SettingsPage = lazy(() => import("@/pages/SettingsPage"));
const NotFoundPage = lazy(() => import("@/pages/NotFoundPage"));

const page = (el: JSX.Element) => <Suspense fallback={<Loading />}>{el}</Suspense>;

export const routes: RouteObject[] = [
  { path: "/sign-in", element: page(<SignInPage />) },
  {
    element: <RequireAuth />,
    children: [
      {
        element: <Layout />,
        children: [
          { path: "/", element: <Navigate to="/mood" replace /> },
          { path: "/mood", element: page(<MoodPage />) },
          { path: "/deck/:sessionId", element: page(<DeckPage />) },
          { path: "/profile", element: page(<ProfilePage />) },
          { path: "/rooms", element: page(<RoomsPage />) },
          { path: "/rooms/:roomId", element: page(<RoomPage />) },
          { path: "/join/:code", element: page(<JoinPage />) },
          { path: "/settings", element: page(<SettingsPage />) },
          { path: "*", element: page(<NotFoundPage />) },
        ],
      },
    ],
  },
];
