/** Names for the API shapes (generated from Deployment/openapi.json into schema.d.ts by `npm run gen:api`). */
import type { components } from "./schema";

type S = components["schemas"];
export type Card = S["CardOut"];
export type Trailer = S["TrailerOut"];
export type Provider = S["ProviderOut"];
export type Providers = S["ProvidersOut"];
/** The match meter: older APIs send `{ percent, ready, lead }`, newer ones the v2.1 shape (see `lib/meter`). */
export interface MeterV21 {
  percent: number;
  ready: boolean;
  reason: string;
  components: { fit: number; consistency: number; lead: number };
}
export type Meter = S["MeterOut"] | MeterV21;
/** Model versions reported by newer APIs in `/api/health` and `/model-info`. */
export interface ModelVersions {
  movie_dna?: string | null;
  two_tower?: string | null;
  ranker?: string | null;
  catalog_dna?: string | null;
  signals?: string | null;
}
export type ApiHealth = S["ApiHealthOut"] & { model_versions?: ModelVersions | null };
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
