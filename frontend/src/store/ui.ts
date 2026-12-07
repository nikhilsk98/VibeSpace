/** Transient UI state: the sign-in sheet, toasts, the movie being rated as seen, the card trailers' sound. */
import { create } from "zustand";
import type { Card } from "@/api/types";

export interface UiState {
  signInOpen: boolean;
  signInReason: string | null;
  toast: string | null;
  seenCard: Card | null;
  /** Sound on the swipe cards' trailers for this visit (the card's sound button); null follows the Sound setting. */
  cardSound: boolean | null;
  openSignIn(reason?: string | null): void;
  closeSignIn(): void;
  showToast(text: string): void;
  clearToast(): void;
  openSeen(card: Card | null): void;
  setCardSound(on: boolean): void;
}

let toastTimer: ReturnType<typeof setTimeout> | undefined;

export const useUi = create<UiState>()((set) => ({
  signInOpen: false,
  signInReason: null,
  toast: null,
  seenCard: null,
  cardSound: null,
  openSignIn: (reason = null) => set({ signInOpen: true, signInReason: reason }),
  closeSignIn: () => set({ signInOpen: false, signInReason: null }),
  showToast: (toast) => {
    clearTimeout(toastTimer);
    set({ toast });
    toastTimer = setTimeout(() => set({ toast: null }), 2600);
  },
  clearToast: () => set({ toast: null }),
  openSeen: (seenCard) => set({ seenCard }),
  setCardSound: (cardSound) => set({ cardSound }),
}));
