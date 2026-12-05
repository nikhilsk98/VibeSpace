# VibeSpace frontend: design spec

The approved mockup is `design/vibespace-flow.html` (open it in a browser). This file lists every decision so the build matches it exactly. When the two disagree, follow this file.

## Stack

- React + TypeScript, built with Vite
- Tailwind CSS (palette below as theme tokens)
- Framer Motion for swipe gestures, card throws and the match reveal
- One responsive app: phone layout under 900px wide, laptop layout above
- Built to static files and served by the existing FastAPI service (single URL)
- The frontend calls only our own API. The backend calls TMDB, so no TMDB key in the browser.

## Palette (Cobalt, dark)

| Token | Value | Use |
|---|---|---|
| main | #6B93FF | buttons, match ring, likes, active tab, user's services |
| second | #C4B5FD | super like |
| background | #03050C | app background |
| text | #A6AAB5 | body text |
| text-muted | #62656E | secondary text |
| title | #C9CDD6 | headings, movie titles |
| button-text | #000000 | text on main-color buttons |
| pass | #E8857A | pass / NOPE |
| seen | #9A9EA8 | seen it |
| line | rgba(107,147,255,0.20) | borders |
| panel | #070B18 | cards and panels |

- Glow: single Cobalt glow at 40% strength (no two-tone)
- Light mode (Profile switch): bg #F3F5FA, text #3C4250, muted #717784, title #151A26, panel #FFFFFF, main #3F66E0

## Type and sizing

- Font: Manrope (400, 600, 700, 800)
- Keep everything compact: main buttons 44px tall, mood buttons 40px, Seen it buttons 46px, small buttons 32–38px
- Headings: landing 31px, page titles 26–28px, movie title on card 27px
- Body 13–13.5px, labels 11–12px

## Navigation

- Bottom tabs on phone, top nav on laptop: **Swipe, Matches, Profile**
- No DNA Lab tab

## Pages

### 1. Landing
- Background: three columns of posters drifting slowly (opposite directions), dimmed into the dark at the bottom. Real app uses TMDB posters.
- Headline "Pick a mood. We'll pick the movie.", one line of supporting text
- Main button **Find my movie** → mood check in guest mode
- Note under it: "Starts in **guest mode**. Sign in anytime to save your matches."
- **Sign in** button top right → sign-in sheet on the FIRST tap

### 1b. Sign-in sheet (bottom sheet on phone, modal on laptop)
- Title "Sign in to VibeSpace", three perks: keep matches, remember streaming services, better picks
- Continue with Google; or email → "Email me a sign-in link" (no passwords)
- "Not now, keep guest mode" closes it; tap outside or Escape also closes

### 2. Mood check
- "How do you want to feel tonight?" / "Pick up to 3."
- 8 moods in a 2-column grid (4 columns on laptop): Hyped, Cozy, Inspired, Scared, Laughing, Mind-blown, In love, Thoughtful
- All moods use the same Cobalt glow; selected = brighter glow, blue border, small ✓. Picking a 4th replaces the oldest.
- Optional link "+ Add how you feel right now (optional)" opens one scrollable row: Drained, Stressed, Bored, Restless, Heartbroken, Fine, actually (single select). Confirm with backend.
- No streaming line, no filters on this page
- Button **Start swiping**

### 3. Swipe deck
- Top bar: logo, **Match meter** pill (ring + %), shortlist button with count
- Mood pill under the top bar: "Hyped + Inspired · Change" → back to mood check
- Card: muted trailer in background, "Tap for details" chip, match ring (%), title, year/runtime/genres, two-line intro, 2–3 vibe tags (plain words from top DNA dimensions), cast circles, "Where to watch" (all services; user's own ticked in Cobalt; rentals dimmed). Information only, no deep links.
- Gestures (drag, buttons, arrow keys on laptop): right LIKE (Cobalt), left NOPE (coral), up SUPER LIKE (lavender), down SEEN IT (gray). Card edge and stamp light up in that color while dragging.
- Buttons left to right: undo, pass, super like, like, seen it
- Tap card (Enter on laptop) → details
- **First-time tutorial** overlay: demo card swipes each direction with a caption; dots; **Skip** top right; **Start swiping** bottom. Show once (localStorage).
- Match meter: like +4, super like +8. At 75% show the match automatically. Tapping the meter pill opens a sheet: "Your match is N% ready", explanation, **Reveal my match now**, **Keep swiping**.
- Deck never hard-ends; people can keep swiping.

### 4. Movie details (scrolling page)
- Top: 30-second trailer preview with sound control (no full-screen button), progress bar + timer ABOVE the genre/rating chips, title, year, runtime, director
- **▶ Watch full trailer** (opens the YouTube trailer), then **+ Save** and **Seen it**
- Ratings tiles: Your match, IMDb, TMDB
- Why we picked this (one reason + related titles)
- Story, directed by, written by; cast row with character names
- Where to watch: Stream / Rent / Buy rows, user's services ticked, "Availability by JustWatch"
- More like this: 2×2 posters with match % and availability; "Swipe more like [title]" button
- Tags and one line of facts at the bottom
- Slim sticky header (title + match %, close, share) appears after scrolling past the trailer
- No DNA bars anywhere for users

### 5. Seen it (bottom sheet on phone, small modal on laptop)
- Small poster, "SEEN IT", title, "How was it?"
- **Loved it** (Cobalt, heart) and **Not for me** (coral outline, ✕), 46px, icon beside text
- "Rate later" link. The movie never shows again.

### 6. Movie match (minimal)
- "It's a movie match"; share and close icons top right
- Two circles slide together: left "Your mood" + selected moods (lavender ring), right movie title + year (Cobalt ring); score pill counts up to the % and sits BELOW the circles
- One sentence on why it fits (generated by backend from top vibe tags + swipes)
- One line: "On Prime Video ✓ and Max"
- **▶ Watch full trailer**, then a "Keep swiping" text link
- Share: native share sheet on phone (Web Share API), copy text + link on laptop

### 7. Matches
- Two sections: **Tonight** and **Saved**
- Tonight: tonight's match pinned on top, then "You liked tonight" (likes with heart, super likes with star), each with availability and %
- Saved: signed-in only. "Saved for later" (+ Save and super likes) and "Past matches" (date · mood). Guests see "Nothing saved in guest mode" + Sign in.
- Guest banner on Tonight: "You're in guest mode. Sign in to keep these after you leave."

### 8. Profile
- Profile card: guest ("Nothing is saved after you leave" + Sign in) or avatar, name, email
- Appearance: Dark | Light
- My streaming services (multi-select chips) → drives the ticks on every card
- Trailers: Play automatically (on), Start with sound on (off)
- Account: guest → Clear tonight's swipes, How VibeSpace works; signed in → Reset my taste, How VibeSpace works, Sign out
- "How VibeSpace works" opens a sheet with 4 steps (Pick a mood, Swipe trailers + gesture guide, We learn your vibe, Get your match), TMDB/JustWatch credits, "Got it"

## Where actions go

| Action | Effect | Shows in |
|---|---|---|
| Like | taste signal | Tonight (heart) |
| Super like | strong taste signal | Tonight (star) + Saved when signed in |
| Pass | taste signal | nowhere |
| Seen it | Loved it / Not for me | never shown again |
| Final match | — | top of Tonight, then Saved → Past matches |
| + Save | keep for later | Saved → Saved for later (guests: opens sign-in) |

## Laptop layouts
- Landing: posters on the right, headline and button on the left
- Mood: centered, moods 4×2
- Swipe: three columns. Left: mood + Change mood, your services. Center: phone-sized card, buttons, keyboard hints. Right: You liked tonight, match meter + Reveal my match now.
- Details: two columns (trailer, buttons, ratings, reason | story, cast, where to watch)
- Seen it: centered modal
- Match: same minimal screen, larger
- Matches: Tonight/Saved switch, lists in two columns
- Profile: two columns of settings

## Accessibility and motion
- Every swipe action also has a button and a keyboard shortcut
- Respect prefers-reduced-motion (no drifting wall, no card flying)
- Visible focus rings; sheets close with Escape and return focus

## Data the UI needs per movie
id, title, year, runtime, genres, rating (PG etc.), overview, short intro, director, writer, cast (name, character, photo), trailer YouTube key, poster, backdrop, match %, vibe tags, providers (stream/rent/buy with name and logo), IMDb and TMDB ratings, "why we picked this" text, more-like-this ids.
