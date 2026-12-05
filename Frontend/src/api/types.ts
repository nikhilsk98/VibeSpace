/** Friendly names for the generated contract types (src/api/schema.d.ts, from Deployment/openapi.json, C4). */
import type { components } from "./schema";

type S = components["schemas"];

export type DnaScores = S["DnaScores"];
export type Dimension = keyof DnaScores;
export type Reason = S["app__v2__schemas__Reason"];
export type Card = S["Card"];
export type CardsMeta = S["CardsMeta"];
export type Filters = S["Filters"];
export type Session = S["SessionResponse"];
export type SessionCreate = S["SessionCreate"];
export type SwipeAction = S["SwipeCreate"]["action"];
export type SwipeResult = S["SwipeResponse"];
export type CardsResponse = S["CardsResponse"];
export type Me = S["MeResponse"];
export type Like = S["LikeItem"];
export type LikesResponse = S["LikesResponse"];
export type Room = S["RoomResponse"];
export type RoomCreate = S["RoomCreate"];
export type RoomSwipeResult = S["RoomSwipeResponse"];
export type Member = S["MemberOut"];
export type MemberMatch = S["MemberMatch"];
export type RoomResult = S["RoomResult"];
export type RoomResults = S["RoomResultsResponse"];
export type MoodInfo = S["MoodInfo"];
export type CurrentMoodInfo = S["CurrentMoodInfo"];
export type MoodsResponse = S["MoodsResponse"];
export type Health = S["V2HealthResponse"];
export type Movie = S["MovieResponse"];
