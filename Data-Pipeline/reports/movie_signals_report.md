# Movie signals report

Signals version `1.0`: `complexity_kw_score` from TMDB keywords (57 positive, 12 negative keywords; method in `docs/movie_signals.md`). Produced by the DVC stage `build_movie_signals`.

## Acceptance checks

| Check | Value | Target | Result |
|---|---|---|---|
| Genre AUC (Mystery/Sci-Fi vs rest) | 0.969 | >= 0.7 | pass |
| Curated complex vs simple accuracy (90 films, threshold 0.5) | 0.9667 | >= 0.9 | pass |
| Great Expectations suite `movie_signals` | success | success | pass |

Overall: **pass**.

## Honest reading of the numbers

- Leave-one-out curated accuracy (each film removed from the keyword derivation before it is scored): **0.9111**. The in-sample figure above is optimistic because the curated films also chose the keywords.
- Genre AUC from the keywords alone (no genre prior): **0.5684**; movies that have TMDB keywords: 0.9605. Most of the genre AUC comes from the small genre prior (it ranks Mystery/Sci-Fi/Thriller films above other films with no evidence). The keywords target *mind-bending* films, a small subset of Mystery/Sci-Fi, so they add precision at the top rather than recall over the whole genre.
- Correlation with the existing Tag Genome complexity label (13666 movies): Spearman 0.2394, Pearson 0.29; mean score 0.2949 in the label's top decile vs 0.08 for the rest. The two signals agree on direction but measure different things (the genome label also rewards serious dramas, politics and courtroom films).

## Coverage

| Metric | Value |
|---|---|
| Movies | 61404 |
| With any TMDB keyword | 0.7803 |
| With at least one complexity keyword | 0.0541 |
| `mindbend_flag` (score >= 0.6 and >= 2 keywords) | 735 (0.012) |
| Score mean / median / p90 / p99 | 0.0485 / 0.0 / 0.1 / 0.809 |

## Most matched keywords

| Keyword | Weight | Movies |
|---|---|---|
| dystopia | 0.68 | 360 |
| neo-noir | 0.91 | 323 |
| surrealism | 0.83 | 311 |
| future | 0.62 | 203 |
| mental illness | 0.79 | 177 |
| depression | 0.69 | 173 |
| psychological thriller | 0.9 | 166 |
| whodunit | 0.98 | 166 |
| psychiatrist | 0.69 | 156 |
| paranoia | 0.88 | 152 |
| cyberpunk | 0.82 | 117 |
| hallucination | 0.84 | 113 |
| complex | 0.85 | 111 |
| surreal | 0.96 | 109 |
| insanity | 0.85 | 102 |

## Curated films (score)

| Film | Group | Score | Keywords |
|---|---|---|---|
| Dark City | complex | 1.000 | tech noir, memory, neo-noir, paranoia |
| Memento | complex | 1.000 | nonlinear timeline, whodunit, memory, neo-noir |
| Twelve Monkeys | complex | 0.999 | nonlinear timeline, paranoia, insanity, cyberpunk |
| Ex Machina | complex | 0.999 | existentialism, man vs machine, artificial intelligence (a.i.), manipulation |
| Mulholland Drive | complex | 0.999 | surreal, neo-noir, loss of sense of reality, hallucination |
| Blade Runner | complex | 0.998 | tech noir, neo-noir, humanity, cyberpunk |
| Synecdoche, New York | complex | 0.997 | existentialism, surreal, philosophy, nihilism |
| Pi | complex | 0.997 | mathematics, avant garde, paranoia, insanity |
| Lost Highway | complex | 0.996 | psychological thriller, paranoia, insanity, hallucination |
| The Matrix | complex | 0.995 | philosophy, cyberpunk, man vs machine, artificial intelligence (a.i.) |
| Fight Club | complex | 0.993 | dissociative identity disorder, nihilism, rage and hate, dystopia |
| Identity | complex | 0.991 | whodunit, psychological thriller, dissociative identity disorder, psychiatrist |
| Enemy | complex | 0.990 | psychological drama, paranoia, surrealism, mental illness |
| Minority Report | complex | 0.988 | tech noir, cyberpunk, critical, dystopia |
| Vanilla Sky | complex | 0.987 | surreal, time, heartbreak, confusion |
| Moon | complex | 0.985 | psychological thriller, artificial intelligence (a.i.), isolation, dystopia |
| Eternal Sunshine of the Spotless Mind | complex | 0.981 | nonlinear timeline, memory, psychological drama, heartbreak |
| The Sixth Sense | complex | 0.978 | psychological thriller, plot twist, psychology, psychological horror |
| Donnie Darko | complex | 0.975 | psychological thriller, surrealism, mental illness, mysterious |
| Source Code | complex | 0.969 | surrealism, identity, virtual reality, time loop |
| The Usual Suspects | complex | 0.958 | whodunit, neo-noir, plot twist |
| Annihilation | complex | 0.954 | depression, psychological horror, dreary, lovecraftian |
| Shutter Island | complex | 0.953 | neo-noir, psychological thriller, complex |
| Coherence | complex | 0.948 | psychological thriller, paranoia, parallel world |
| Cube | complex | 0.944 | mathematics, psychology, mysterious |
| Inception | complex | 0.940 | memory, manipulation, allegory |
| Inland Empire | complex | 0.939 | surrealism, identity, parallel world |
| Oldboy | complex | 0.938 | neo-noir, rage and hate, time |
| Primer | complex | 0.933 | mathematics, distrust, identity crisis |
| Arrival | complex | 0.932 | complex, time, heartbreak |
| Total Recall | complex | 0.925 | cyberpunk, false memory, dystopia |
| Looper | complex | 0.923 | neo-noir, dystopia, future |
| 2001: A Space Odyssey | complex | 0.921 | man vs machine, artificial intelligence (a.i.), space mission |
| Stalker | complex | 0.887 | existentialism, complex |
| Solaris | complex | 0.873 | loss of sense of reality, hallucination |
| Paprika | complex | 0.862 | avant garde, parallel world |
| Interstellar | complex | 0.812 | artificial intelligence (a.i.), dystopia |
| Gattaca | complex | 0.788 | dystopia, space mission |
| Being John Malkovich | complex | 0.598 | identity |
| The Machinist | complex | 0.568 | insomnia |
| The Others | complex | 0.568 | dreary |
| Triangle | complex | 0.563 | time loop |
| Predestination | complex | 0.120 |  |
| The Prestige | complex | 0.120 |  |
| Upstream Color | complex | 0.100 |  |
| Ace Ventura: Pet Detective | simple | 0.060 |  |
| Bad Boys | simple | 0.040 |  |
| Kindergarten Cop | simple | 0.040 |  |
| Rush Hour | simple | 0.040 |  |
| The Fast and the Furious | simple | 0.040 |  |
| 27 Dresses | simple | 0.000 |  |
| 50 First Dates | simple | 0.000 |  |
| Air Bud | simple | 0.000 |  |
| Beethoven | simple | 0.000 |  |
| Big Momma's House | simple | 0.000 |  |
| Blended | simple | 0.000 |  |
| Bride Wars | simple | 0.000 |  |
| Bridesmaids | simple | 0.000 |  |
| Cheaper by the Dozen | simple | 0.000 |  |
| Click | simple | 0.000 |  |
| Daddy Day Care | simple | 0.000 |  |
| Dumb and Dumber | simple | 0.000 |  |
| Elf | simple | 0.000 |  |
| Free Willy | simple | 0.000 |  |
| Grown Ups | simple | 0.000 |  |
| Happy Gilmore | simple | 0.000 |  |
| Hitch | simple | 0.000 |  |
| Home Alone | simple | 0.000 |  |
| How to Lose a Guy in 10 Days | simple | 0.000 |  |
| Jingle All the Way | simple | 0.000 |  |
| Just Go with It | simple | 0.000 |  |
| Legally Blonde | simple | 0.000 |  |
| Mean Girls | simple | 0.000 |  |
| Miss Congeniality | simple | 0.000 |  |
| Mr. Deeds | simple | 0.000 |  |
| Night at the Museum | simple | 0.000 |  |
| Notting Hill | simple | 0.000 |  |
| Paul Blart: Mall Cop | simple | 0.000 |  |
| Pretty Woman | simple | 0.000 |  |
| Scary Movie | simple | 0.000 |  |
| Shrek | simple | 0.000 |  |
| Sleepless in Seattle | simple | 0.000 |  |
| Step Brothers | simple | 0.000 |  |
| Talladega Nights: The Ballad of Ricky Bobby | simple | 0.000 |  |
| The Hangover | simple | 0.000 |  |
| The Pacifier | simple | 0.000 |  |
| The Proposal | simple | 0.000 |  |
| The Wedding Planner | simple | 0.000 |  |
| Wedding Crashers | simple | 0.000 |  |
| White Chicks | simple | 0.000 |  |
