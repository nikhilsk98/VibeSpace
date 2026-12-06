# Provider tiers report

242 canonical US providers in `movie_details.parquet` (61404 movies); tiers from `configs/provider_tiers.yaml`. Produced by the DVC stage `build_provider_tiers`.

Unmapped providers: **0**.

| Tier | Providers | Movies streamable on one |
|---|---|---|
| major_subscription | 13 | 23.4% |
| free_ad_supported | 32 | 33.0% |
| library | 2 | 19.4% |
| other | 195 | 35.6% |

## Top 30 providers by coverage

| # | Id | Provider | Tier | Movies | Streaming movies | Lists |
|---|---|---|---|---|---|---|
| 1 | 10 | Amazon | other | 27867 | 0 | rent,buy |
| 2 | 192 | YouTube | other | 22604 | 4888 | flatrate,free,ads,rent,buy |
| 3 | 2 | Apple TV | other | 22218 | 0 | rent,buy |
| 4 | 7 | Fandango at Home | other | 21443 | 4020 | ads,rent,buy |
| 5 | 3 | Google Play | other | 21030 | 0 | rent,buy |
| 6 | 73 | Tubi | free_ad_supported | 14560 | 14560 | free,ads |
| 7 | 2409 | Fawesome | free_ad_supported | 8914 | 8914 | free |
| 8 | 538 | Plex | free_ad_supported | 8883 | 8015 | free,ads,rent |
| 9 | 212 | Hoopla | library | 8212 | 8212 | flatrate,free |
| 10 | 9 | Prime Video | major_subscription | 8189 | 8187 | flatrate,free,ads,rent,buy |
| 11 | 207 | The Roku Channel | free_ad_supported | 6653 | 6653 | flatrate,ads |
| 12 | 191 | Kanopy | library | 6616 | 6616 | flatrate,free |
| 13 | 257 | fuboTV | other | 4222 | 4222 | flatrate |
| 14 | 2383 | Philo | other | 4202 | 4202 | flatrate,ads |
| 15 | 1898 | Amazon MX Player | free_ad_supported | 4039 | 4039 | ads |
| 16 | 300 | Pluto TV | free_ad_supported | 3168 | 3168 | free,ads |
| 17 | 1957 | Cineverse | free_ad_supported | 2566 | 2565 | flatrate,ads,rent |
| 18 | 331 | FlixFling | other | 1927 | 1243 | flatrate,rent,buy |
| 19 | 258 | Criterion Channel | other | 1696 | 1696 | flatrate |
| 20 | 34 | MGM+ | major_subscription | 1545 | 1545 | flatrate |
| 21 | 1963 | Xumo Play | free_ad_supported | 1540 | 1540 | ads |
| 22 | 2754 | Howdy | other | 1386 | 1386 | flatrate |
| 23 | 2533 | Mometu | free_ad_supported | 1344 | 1344 | ads |
| 24 | 486 | Spectrum On Demand | other | 1297 | 0 | rent |
| 25 | 600 | Shout! Factory | other | 1215 | 1215 | flatrate |
| 26 | 83 | The CW | free_ad_supported | 1185 | 1185 | free,ads |
| 27 | 8 | Netflix | major_subscription | 1175 | 1175 | flatrate |
| 28 | 1899 | Max | major_subscription | 1105 | 1105 | flatrate |
| 29 | 337 | Disney+ | major_subscription | 1050 | 1050 | flatrate |
| 30 | 2704 | Cineverse | other | 986 | 986 | flatrate |

Movies = movies listing the provider in any list (stream, rent or buy); streaming movies = flatrate, free or ads lists only.
