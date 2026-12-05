/** TanStack Query hooks for every API call the screens use. */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { Room, RoomCreate, SessionCreate, SwipeAction } from "@/api/types";
import { useServices } from "@/services";
import { useAuthStore } from "@/store/auth";

export const keys = {
  moods: ["moods"] as const,
  me: (uid: string) => ["me", uid] as const,
  likes: (uid: string) => ["likes", uid] as const,
  sessionCards: (id: string) => ["session-cards", id] as const,
  room: (code: string) => ["room", code] as const,
  roomResults: (code: string) => ["room-results", code] as const,
};

function useUid(): string {
  return useAuthStore((s) => s.user?.uid ?? "anonymous");
}

export function useMoods() {
  const { api } = useServices();
  return useQuery({ queryKey: keys.moods, queryFn: () => api.moods(), staleTime: 3_600_000 });
}

export function useMe() {
  const { api } = useServices();
  const uid = useUid();
  return useQuery({ queryKey: keys.me(uid), queryFn: () => api.me() });
}

export function useLikes() {
  const { api } = useServices();
  const uid = useUid();
  return useQuery({ queryKey: keys.likes(uid), queryFn: () => api.likes() });
}

export function useCreateSession() {
  const { api } = useServices();
  return useMutation({ mutationFn: (body: SessionCreate) => api.createSession(body) });
}

export function useSessionCards(sessionId: string, enabled: boolean) {
  const { api } = useServices();
  return useQuery({
    queryKey: keys.sessionCards(sessionId),
    queryFn: () => api.sessionCards(sessionId),
    enabled,
  });
}

export function useSwipe(sessionId: string) {
  const { api } = useServices();
  const qc = useQueryClient();
  const uid = useUid();
  return useMutation({
    mutationFn: ({ movieId, action }: { movieId: number; action: SwipeAction }) =>
      api.swipe(sessionId, movieId, action),
    onSuccess: (_data, vars) => {
      if (vars.action !== "skip") {
        void qc.invalidateQueries({ queryKey: keys.likes(uid) });
        void qc.invalidateQueries({ queryKey: keys.me(uid) });
      }
    },
  });
}

export function useDeleteMe() {
  const { api } = useServices();
  return useMutation({ mutationFn: () => api.deleteMe() });
}

export function useCreateRoom() {
  const { api } = useServices();
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: RoomCreate) => api.createRoom(body),
    onSuccess: (room: Room) => qc.setQueryData(keys.room(room.code), room),
  });
}

export function useJoinRoom() {
  const { api } = useServices();
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (code: string) => api.joinRoom(code),
    onSuccess: (room: Room) => qc.setQueryData(keys.room(room.code), room),
  });
}

/**
 * The room as this member sees it (members, status and their cards). There is no read-only room endpoint:
 * joining is idempotent, so opening a room page (or reloading it) joins and returns the member's cards.
 */
export function useRoom(code: string) {
  const { api } = useServices();
  return useQuery({ queryKey: keys.room(code), queryFn: () => api.joinRoom(code), staleTime: Infinity });
}

/** Members and the live group results refresh every few seconds while the room page is open. */
export function useRoomResults(code: string, live = true) {
  const { api } = useServices();
  return useQuery({
    queryKey: keys.roomResults(code),
    queryFn: () => api.roomResults(code),
    refetchInterval: live ? 3000 : false,
  });
}

export function useRoomSwipe(code: string) {
  const { api } = useServices();
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ movieId, action }: { movieId: number; action: SwipeAction }) =>
      api.roomSwipe(code, movieId, action),
    onSuccess: () => void qc.invalidateQueries({ queryKey: keys.roomResults(code) }),
  });
}
