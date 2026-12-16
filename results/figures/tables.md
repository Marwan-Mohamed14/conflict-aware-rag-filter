### Table 1: End-to-end results (noise 40%)

| Corpus | System | EM [95% CI] | F1 [95% CI] | Flagged | True flags | False alarms |
|---|---|---|---|---|---|---|
| clean | Normal RAG | 36.7 [31.3, 42.3] | 49.6 [44.5, 54.5] | – | – | – |
| clean | Similarity dedup | 37.0 [31.3, 42.3] | 49.3 [44.4, 54.4] | – | – | – |
| clean | My tool (filter) | 36.7 [31.3, 42.3] | 49.6 [44.5, 54.5] | 9 | 0 | 9 |
| clean | My tool + voting | 36.7 [31.3, 42.3] | 49.6 [44.5, 54.5] | 34 | 0 | 34 |
| noisy | Normal RAG | 25.3 [20.3, 30.3] | 37.6 [33.1, 42.4] | – | – | – |
| noisy | Similarity dedup | 28.0 [23.0, 33.3] | 40.5 [35.7, 45.5] | – | – | – |
| noisy | My tool (filter) | 24.0 [19.3, 29.0] | 36.4 [31.9, 41.1] | 212 | 211 | 1 |
| noisy | My tool + voting | 26.0 [21.0, 31.0] | 37.4 [32.9, 42.2] | 294 | 294 | 0 |

n = 300 test questions, noise 40%. CI = percentile bootstrap, 2000 resamples.

### Table 2: McNemar exact test on exact match

| Corpus | A vs B | A only / B only correct | p |
|---|---|---|---|
| clean | Normal RAG vs Similarity dedup | 11 / 12 | 1.000 |
| clean | Normal RAG vs My tool (filter) | 0 / 0 | 1.000 |
| clean | Normal RAG vs My tool + voting | 0 / 0 | 1.000 |
| clean | Similarity dedup vs My tool (filter) | 12 / 11 | 1.000 |
| clean | Similarity dedup vs My tool + voting | 12 / 11 | 1.000 |
| clean | My tool (filter) vs My tool + voting | 0 / 0 | 1.000 |
| noisy | Normal RAG vs Similarity dedup | 18 / 26 | 0.291 |
| noisy | Normal RAG vs My tool (filter) | 8 / 4 | 0.388 |
| noisy | Normal RAG vs My tool + voting | 14 / 16 | 0.856 |
| noisy | Similarity dedup vs My tool (filter) | 30 / 18 | 0.111 |
| noisy | Similarity dedup vs My tool + voting | 21 / 15 | 0.405 |
| noisy | My tool (filter) vs My tool + voting | 13 / 19 | 0.377 |

n = 300 test questions, noise 40%.

### Table 5: Pairwise detection

| Class | Judge P | Judge R | Judge F1 | Sim-only P | Sim-only R | Sim-only F1 |
|---|---|---|---|---|---|---|
| similar | 0.936 | 0.977 | 0.956 | 0.492 | 0.997 | 0.659 |
| contradicting | 1.000 | 0.910 | 0.953 | 0.000 | 0.000 | 0.000 |
| different | 0.915 | 1.000 | 0.955 | 0.986 | 0.933 | 0.959 |
| macro |  |  | 0.955 |  |  | 0.539 |

750 labelled pairs; thresholds tuned on separate questions: sentence match >= 0.8, NLI >= 0.5.
