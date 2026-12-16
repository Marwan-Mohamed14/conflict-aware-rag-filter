### Table 1: End-to-end results (noise 40%)

| Corpus | System | EM [95% CI] | F1 [95% CI] | Flagged | True flags | False alarms |
|---|---|---|---|---|---|---|
| clean | Normal RAG | 20.0 [5.0, 40.0] | 40.7 [22.9, 57.9] | – | – | – |
| clean | Similarity dedup | 20.0 [5.0, 40.0] | 36.8 [19.6, 54.9] | – | – | – |
| clean | My tool (filter) | 20.0 [5.0, 40.0] | 40.7 [22.9, 57.9] | 1 | 0 | 1 |
| clean | My tool + voting | 20.0 [5.0, 40.0] | 40.7 [22.9, 57.9] | 4 | 0 | 4 |
| noisy | Normal RAG | 5.0 [0.0, 15.0] | 22.5 [10.4, 35.9] | – | – | – |
| noisy | Similarity dedup | 15.0 [0.0, 30.0] | 31.2 [15.1, 48.2] | – | – | – |
| noisy | My tool (filter) | 15.0 [0.0, 30.0] | 31.0 [15.6, 48.3] | 16 | 16 | 0 |
| noisy | My tool + voting | 20.0 [5.0, 40.0] | 32.8 [15.7, 51.2] | 20 | 20 | 0 |

n = 20 test questions, noise 40% (smoke run). CI = percentile bootstrap, 2000 resamples.

### Table 2: McNemar exact test on exact match

| Corpus | A vs B | A only / B only correct | p |
|---|---|---|---|
| clean | Normal RAG vs Similarity dedup | 0 / 0 | 1.000 |
| clean | Normal RAG vs My tool (filter) | 0 / 0 | 1.000 |
| clean | Normal RAG vs My tool + voting | 0 / 0 | 1.000 |
| clean | Similarity dedup vs My tool (filter) | 0 / 0 | 1.000 |
| clean | Similarity dedup vs My tool + voting | 0 / 0 | 1.000 |
| clean | My tool (filter) vs My tool + voting | 0 / 0 | 1.000 |
| noisy | Normal RAG vs Similarity dedup | 0 / 2 | 0.500 |
| noisy | Normal RAG vs My tool (filter) | 0 / 2 | 0.500 |
| noisy | Normal RAG vs My tool + voting | 0 / 3 | 0.250 |
| noisy | Similarity dedup vs My tool (filter) | 1 / 1 | 1.000 |
| noisy | Similarity dedup vs My tool + voting | 0 / 1 | 1.000 |
| noisy | My tool (filter) vs My tool + voting | 0 / 1 | 1.000 |

n = 20 test questions, noise 40% (smoke run).

### Table 3: Exact match on the noisy corpus by noise level

| System | 10% noise | 40% noise |
|---|---|---|
| Normal RAG | 20.0 [5.0, 40.0] | 5.0 [0.0, 15.0] |
| Similarity dedup | 25.0 [5.0, 45.0] | 15.0 [0.0, 30.0] |
| My tool (filter) | 20.0 [5.0, 40.0] | 15.0 [0.0, 30.0] |
| My tool + voting | 25.0 [5.0, 45.0] | 20.0 [5.0, 40.0] |

20 test questions per level; noise reached: 10.0%, 40.0%.

### Table 4: Conflict warnings

| System | Noise | Flagged (noisy) | True flags | Precision | Flagged (clean, all false) |
|---|---|---|---|---|---|
| My tool (filter) | 10% | 14 | 12 | 0.86 | 5 |
| My tool (filter) | 40% | 16 | 16 | 1.00 | 1 |
| My tool + voting | 10% | 20 | 18 | 0.90 | 14 |
| My tool + voting | 40% | 20 | 20 | 1.00 | 4 |

A true flag names a pair of passages from the same paragraph on opposite sides of a planted contradiction.

### Table 5: Pairwise detection

| Class | Judge P | Judge R | Judge F1 | Sim-only P | Sim-only R | Sim-only F1 |
|---|---|---|---|---|---|---|
| similar | 1.000 | 0.950 | 0.974 | 0.488 | 1.000 | 0.656 |
| contradicting | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| different | 0.909 | 1.000 | 0.952 | 1.000 | 0.900 | 0.947 |
| macro |  |  | 0.976 |  |  | 0.534 |

50 labelled pairs; thresholds tuned on separate questions: sentence match >= 0.7, NLI >= 0.5.
