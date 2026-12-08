/** Watch party membership on this device: the member token per party code (localStorage), and the group match each
 *  party already showed (so "Keep swiping" does not jump back to the same match). */
import { create } from "zustand";
import { persist } from "zustand/middleware";

const key = (code: string) => code.trim().toUpperCase();

export interface PartyMembership {
  token: string;
  member_id: string;
  /** the match this device already showed (see `matchKey`) */
  shownMatch?: string | number | null;
}

export interface PartyStore {
  parties: Record<string, PartyMembership>;
  join(code: string, token: string, memberId: string): void;
  leave(code: string): void;
  markShown(code: string, key: string): void;
}

export const usePartyStore = create<PartyStore>()(
  persist(
    (set) => ({
      parties: {},
      join: (code, token, member_id) =>
        set((s) => ({ parties: { ...s.parties, [key(code)]: { token, member_id, shownMatch: null } } })),
      leave: (code) =>
        set((s) => ({
          parties: Object.fromEntries(Object.entries(s.parties).filter(([k]) => k !== key(code))),
        })),
      markShown: (code, match) =>
        set((s) => {
          const p = s.parties[key(code)];
          return p ? { parties: { ...s.parties, [key(code)]: { ...p, shownMatch: match } } } : {};
        }),
    }),
    { name: "vibespace-party", version: 1 },
  ),
);
