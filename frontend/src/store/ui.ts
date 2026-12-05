/** Transient UI state: the sign-in sheet, toasts, the movie being rated as seen. */
import { create } from "zustand";
import type { Card } from "@/api/types";

export interface UiState {
  signInOpen: boolean;
  signInReason: string | null;
  toast: string | null;
  seenCard: Card | null;
  openSignIn(reason?: string | null): void;
  closeSignIn(): void;
  showToast(text: string): void;
  clearToast(): void;
  openSeen(card: Card | null): void;
}

let toastTimer: ReturnType<typeof setTimeout> | undefined;

export const useUi = create<UiState>()((set) => ({
  signInOpen: false,
  signInReason: null,
  toast: null,
  seenCard: null,
  openSignIn: (reason = null) => set({ signInOpen: true, signInReason: reason }),
  closeSignIn: () => set({ signInOpen: false, signInReason: null }),
  showToast: (toast) => {
    clearTimeout(toastTimer);
    set({ toast });
    toastTimer = setTimeout(() => set({ toast: null }), 2600);
  },
  clearToast: () => set({ toast: null }),
  openSeen: (seenCard) => set({ seenCard }),
}));
