/** TanStack Query hooks for every API call the screens use. */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { RoomCreate, SessionCreate, SwipeAction } from "@/api/types";
import { useServices } from "@/services";
import { useAuthStore } from "@/store/auth";

export const keys = {
  moods: ["moods"] as const,
  me: (uid: string) => ["me", uid] as const,
  likes: (uid: string) => ["likes", uid] as const,
  sessionCards: (id: string) => ["session-cards", id] as const,
  room: (id: string) => ["room", id] as const,
  roomCards: (id: string) => ["room-cards", id] as const,
  roomResults: (id: string) => ["room-results", id] as const,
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
  return useMutation({ mutationFn: (body: RoomCreate) => api.createRoom(body) });
}

export function useJoinRoom() {
  const { api } = useServices();
  return useMutation({ mutationFn: (code: string) => api.joinRoom(code) });
}

/** The room and its live results refresh every few seconds while the page is open. */
export function useRoom(roomId: string, live = true) {
  const { api } = useServices();
  return useQuery({
    queryKey: keys.room(roomId),
    queryFn: () => api.room(roomId),
    refetchInterval: live ? 3000 : false,
  });
}

export function useRoomCards(roomId: string) {
  const { api } = useServices();
  return useQuery({ queryKey: keys.roomCards(roomId), queryFn: () => api.roomCards(roomId) });
}

export function useRoomResults(roomId: string, live = true) {
  const { api } = useServices();
  return useQuery({
    queryKey: keys.roomResults(roomId),
    queryFn: () => api.roomResults(roomId),
    refetchInterval: live ? 3000 : false,
  });
}

export function useRoomSwipe(roomId: string) {
  const { api } = useServices();
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ movieId, action }: { movieId: number; action: SwipeAction }) =>
      api.roomSwipe(roomId, movieId, action),
    onSuccess: () => void qc.invalidateQueries({ queryKey: keys.roomResults(roomId) }),
  });
}
