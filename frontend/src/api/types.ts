/** Names for the API shapes (generated from Deployment/openapi.json into schema.d.ts by `npm run gen:api`). */
import type { components } from "./schema";

type S = components["schemas"];
export type Card = S["CardOut"];
export type Trailer = S["TrailerOut"];
export type Provider = S["ProviderOut"];
export type Providers = S["ProvidersOut"];
/** The match meter: v2.0 APIs send `{ percent, ready, lead }`; v2.1 adds `reason` and `components` (see `lib/meter`). */
export interface MeterV20 {
  percent: number;
  ready: boolean;
  lead: number;
}
/** v2.1 (contract D2): the top-level `lead` is deprecated and may be absent. */
export type Meter = (Omit<S["MeterOut"], "lead"> & { lead?: number }) | MeterV20;
/** Model versions reported by newer APIs in `/api/health` and `/model-info`. */
export interface ModelVersions {
  movie_dna?: string | null;
  two_tower?: string | null;
  ranker?: string | null;
  catalog_dna?: string | null;
  signals?: string | null;
}
/** `model_versions` is optional here: an older API (v2.0) does not send it. */
export type ApiHealth = Omit<S["ApiHealthOut"], "model_versions"> & { model_versions?: ModelVersions | null };
export type RecommendationsRequest = S["RecommendationsRequest"];
export type RecommendationsResponse = Omit<S["RecommendationsOut"], "meter"> & { meter: Meter };
export type SessionState = S["SessionState"];
export type OptionalSessionState = S["OptionalSessionState"];
export type MatchResponse = S["MatchOut"];
export type Why = S["WhyOut"];
export type MovieDetails = S["MovieDetailsOut"];
export type SimilarResponse = S["SimilarOut"];
export type MoodsResponse = S["MoodsOut"];
export type Service = S["ServiceOut"];
export type ServicesResponse = S["ProvidersListOut"];
export type PostersResponse = S["PostersOut"];
export type ClientConfig = S["ClientConfigOut"];
export type FirebaseWebConfig = S["FirebaseWebConfig"];
export type ShareRequest = S["ShareIn"];
export type ShareResponse = S["ShareOut"];
export type EventRequest = S["EventIn"];
export type Me = S["MeOut"];
export type MeUpdate = S["MeIn"];
export type SavedItem = S["SavedOut"];
export type SavedList = S["SavedListOut"];
export type MatchRecord = S["MatchRecordOut"];
export type History = S["HistoryOut"];
export type MatchRequest = S["MatchIn"];
export type SwipeBatch = S["SwipeBatchIn"];
export type SwipeBatchResult = S["SwipeBatchOut"];
export type SeenAnswer = S["SeenAnswer"];
export type MoodId = SessionState["moods"][number];
export type FeelingId = NonNullable<SessionState["feeling"]>;
export type SeenRating = NonNullable<SeenAnswer["rating"]>;
