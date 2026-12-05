import { create } from "zustand";
import type { AuthUser } from "@/lib/auth";

export type AuthStatus = "loading" | "signed-in" | "signed-out";

interface AuthState {
  status: AuthStatus;
  user: AuthUser | null;
  setUser(user: AuthUser | null): void;
}

export const useAuthStore = create<AuthState>((set) => ({
  status: "loading",
  user: null,
  setUser: (user) => set({ user, status: user ? "signed-in" : "signed-out" }),
}));
