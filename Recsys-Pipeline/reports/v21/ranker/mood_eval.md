# Mood-session evaluation: champion vs v2.1 ranker

Simulated app sessions per UI mood (no feeling and each feeling), 10 cards shown, 5 likes / 5 passes by an intent-driven viewer, then the top 20 measured. Non-blocking report (offline proxies; the app adds MMR diversity and the keyword boost afterwards).

## Overall (mean over moods and feelings)

| Model | Stage | genre_fit | diversity | playable_trailers | major_services | complexity_kw | dna_distance |
|---|---|---|---|---|---|---|---|
| two_tower_order | start | 0.641 | 0.827 | 1.000 | 0.714 | 0.151 | 0.235 |
| two_tower_order | after_swipes | 0.771 | 0.792 | 1.000 | 0.641 | 0.144 | 0.239 |
| champion | start | 0.735 | 0.821 | 1.000 | 0.652 | 0.162 | 0.195 |
| champion | after_swipes | 0.929 | 0.795 | 0.993 | 0.685 | 0.222 | 0.196 |
| v2_retrained | start | 0.782 | 0.828 | 0.997 | 0.632 | 0.145 | 0.185 |
| v2_retrained | after_swipes | 0.906 | 0.800 | 0.997 | 0.693 | 0.242 | 0.202 |
| app_full | start | 0.774 | 0.834 | 0.994 | 0.681 | 0.187 | 0.173 |
| app_full | after_swipes | 0.952 | 0.797 | 0.998 | 0.664 | 0.206 | 0.182 |

## Mind-blown / Thoughtful: mean complexity keyword score of the top 20 (after swipes)

| Model | mind_blown | thoughtful |
|---|---|---|
| two_tower_order | 0.175 | 0.164 |
| champion | 0.378 | 0.243 |
| v2_retrained | 0.366 | 0.272 |
| app_full | 0.482 | 0.196 |

## Per mood (after swipes, mean over feelings)

| Model | Mood | genre_fit | diversity | playable_trailers | major_services | complexity_kw | dna_distance |
|---|---|---|---|---|---|---|---|
| two_tower_order | hyped | 1.000 | 0.733 | 1.000 | 0.636 | 0.112 | 0.220 |
| two_tower_order | cozy | 0.979 | 0.800 | 1.000 | 0.829 | 0.002 | 0.188 |
| two_tower_order | inspired | 0.964 | 0.806 | 1.000 | 0.450 | 0.136 | 0.183 |
| two_tower_order | scared | 0.850 | 0.780 | 1.000 | 0.600 | 0.366 | 0.278 |
| two_tower_order | laughing | 0.100 | 0.797 | 1.000 | 0.800 | 0.169 | 0.298 |
| two_tower_order | mind_blown | 0.600 | 0.777 | 1.000 | 0.607 | 0.175 | 0.269 |
| two_tower_order | in_love | 0.693 | 0.811 | 1.000 | 0.721 | 0.025 | 0.242 |
| two_tower_order | thoughtful | 0.986 | 0.827 | 1.000 | 0.486 | 0.164 | 0.231 |
| champion | hyped | 1.000 | 0.784 | 1.000 | 0.679 | 0.316 | 0.167 |
| champion | cozy | 0.957 | 0.789 | 0.950 | 0.879 | 0.021 | 0.180 |
| champion | inspired | 0.993 | 0.820 | 0.993 | 0.536 | 0.164 | 0.171 |
| champion | scared | 0.879 | 0.786 | 1.000 | 0.571 | 0.629 | 0.250 |
| champion | laughing | 1.000 | 0.804 | 1.000 | 0.850 | 0.003 | 0.168 |
| champion | mind_blown | 0.743 | 0.778 | 1.000 | 0.679 | 0.378 | 0.243 |
| champion | in_love | 0.864 | 0.782 | 1.000 | 0.750 | 0.023 | 0.202 |
| champion | thoughtful | 1.000 | 0.815 | 1.000 | 0.536 | 0.243 | 0.191 |
| v2_retrained | hyped | 1.000 | 0.781 | 1.000 | 0.779 | 0.362 | 0.169 |
| v2_retrained | cozy | 0.914 | 0.821 | 0.993 | 0.886 | 0.004 | 0.194 |
| v2_retrained | inspired | 0.957 | 0.810 | 1.000 | 0.564 | 0.205 | 0.180 |
| v2_retrained | scared | 0.907 | 0.782 | 1.000 | 0.593 | 0.659 | 0.247 |
| v2_retrained | laughing | 1.000 | 0.810 | 1.000 | 0.736 | 0.025 | 0.189 |
| v2_retrained | mind_blown | 0.636 | 0.788 | 1.000 | 0.643 | 0.366 | 0.239 |
| v2_retrained | in_love | 0.843 | 0.796 | 0.993 | 0.857 | 0.042 | 0.195 |
| v2_retrained | thoughtful | 0.993 | 0.812 | 0.993 | 0.486 | 0.272 | 0.201 |
| app_full | hyped | 1.000 | 0.785 | 1.000 | 0.807 | 0.307 | 0.163 |
| app_full | cozy | 0.993 | 0.808 | 0.986 | 0.786 | 0.004 | 0.161 |
| app_full | inspired | 0.971 | 0.807 | 1.000 | 0.471 | 0.151 | 0.139 |
| app_full | scared | 0.950 | 0.772 | 1.000 | 0.543 | 0.427 | 0.233 |
| app_full | laughing | 1.000 | 0.801 | 1.000 | 0.879 | 0.000 | 0.173 |
| app_full | mind_blown | 0.757 | 0.776 | 1.000 | 0.550 | 0.482 | 0.232 |
| app_full | in_love | 0.943 | 0.804 | 1.000 | 0.829 | 0.078 | 0.192 |
| app_full | thoughtful | 1.000 | 0.826 | 1.000 | 0.450 | 0.196 | 0.161 |
