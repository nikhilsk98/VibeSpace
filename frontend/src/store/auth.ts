/** Who is signed in (null = guest); `ready` turns true once the auth state is known. */
import { create } from "zustand";
import type { AuthUser } from "@/lib/auth";

export interface AuthState {
  user: AuthUser | null;
  ready: boolean;
  available: boolean;
  set(user: AuthUser | null): void;
  setAvailable(available: boolean): void;
}

export const useAuth = create<AuthState>()((set) => ({
  user: null,
  ready: false,
  available: false,
  set: (user) => set({ user, ready: true }),
  setAvailable: (available) => set({ available }),
}));
