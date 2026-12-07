# Trailer coverage report

Playable = a YouTube candidate that oEmbed says can be embedded. Candidates: Trailer, then Teaser, then Clip/Featurette; official first; English, then the original language, then others. Produced by the DVC stage `enrich_catalog_details`.

| | Before | After |
|---|---|---|
| Playable | 28777 | 40167 |
| With candidates | 35902 | 40985 |
| No candidates | 25502 | 20419 |
| Not embeddable | 533 | 818 |
| Unknown | 6592 | 0 |

Playable trailers: **28777 -> 40167** of 61404 movies (46.9% -> 65.4%).

Extra video lookups (movies without a playable trailer): 32627 requested, 11464 from cache, 21162 fetched, 0 failed.

## By TMDB vote count

| Votes | Movies | Playable | Share |
|---|---|---|---|
| 0 | 369 | 90 | 24.4% |
| 1-19 | 20743 | 7771 | 37.5% |
| 20-199 | 28625 | 20969 | 73.3% |
| 200+ | 11667 | 11337 | 97.2% |
