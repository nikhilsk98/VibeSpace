/** Friendly names for the generated contract types (src/api/schema.d.ts, from the OpenAPI document). */
import type { components } from "./schema";

type S = components["schemas"];

export type DnaScores = S["DnaScores"];
export type Dimension = keyof DnaScores;
export type Reason = S["Reason"];
export type Card = S["Card"];
export type Filters = S["Filters"];
export type Session = S["Session"];
export type SessionCreate = S["SessionCreate"];
export type SwipeAction = S["SwipeCreate"]["action"];
export type SwipeResult = S["SwipeResult"];
export type CardsResponse = S["CardsResponse"];
export type Me = S["Me"];
export type Like = S["Like"];
export type LikesResponse = S["LikesResponse"];
export type Room = S["Room"];
export type RoomCreate = S["RoomCreate"];
export type RoomResult = S["RoomResult"];
export type RoomResults = S["RoomResults"];
export type MoodInfo = S["MoodInfo"];
export type CurrentMoodInfo = S["CurrentMoodInfo"];
export type MoodsResponse = S["MoodsResponse"];
export type Health = S["HealthResponse"];
