# Conflict-Aware Filtering for RAG

A filter that sits between the retriever and the generator of a Retrieval-Augmented Generation (RAG) system. It
uses **MiniLM** sentence embeddings and a **DeBERTa NLI** model to find retrieved chunks that **repeat** each other
or **contradict** each other, removes the noisy ones, and fills the freed slots with lower-ranked chunks, so the
LLM reads a cleaner context.

Everything runs locally on a CPU: no API key, no internet after the first model download.

---

## 1. Problem

Standard RAG gives the LLM the top-*k* retrieved chunks as they are. When the knowledge base contains
**near-duplicates** and **conflicting versions** of the same fact (for example a copy of a paragraph with one number
changed), the top-*k* fills up with repeated or contradicting text:

- duplicates waste context slots that could hold other relevant chunks;
- contradictions can push the LLM toward the wrong value;
- the user is never told that the sources disagree.

## 2. Method

Four systems are compared. All share the same retriever, the same prompt and the same LLM.

| System | What it gives the LLM |
|---|---|
| **Normal RAG** (baseline) | The top *k* = 5 of the top 20 retrieved chunks, unchecked. |
| **Similarity dedup** (baseline) | Goes through the top 20 in rank order and skips a chunk whose MiniLM cosine to any kept chunk is ≥ 0.6, until 5 are kept. No NLI, no warnings. |
| **My tool (filter)** | Goes through the top 20 in rank order until 5 are kept. Removes near-duplicates; keeps both sides of a contradiction and raises a warning. |
| **My tool + voting** | Same filter, but removed duplicates count as **votes** for the chunk they repeat. In a contradiction, the side backed by more chunks wins and the other is dropped. Freed slots go to lower-ranked chunks. |

### 2.1 Similarity-dedup baseline (`sim_dedup` in `normal_rag/rag.py`)

Plain near-duplicate removal with the same paragraph threshold as the filter (`SIM_DEDUP = 0.6`, equal to
`PARA_SIM`), refilling from ranks 6–20 in the same way. It isolates what the NLI step adds over removing
duplicates alone. It cannot tell a changed number from a copy, so a contradicting chunk with cosine ≥ 0.6 to a kept
chunk is removed as a duplicate. (The "similarity-only" rule in 4.1 is the same test applied to single pairs.)

### 2.2 Pairwise judge (`judge` in `my_tool/conflict_filter.py`)

For a new chunk B compared with an already kept chunk A:

1. **Paragraph similarity.** Cosine similarity of the MiniLM vectors. If below **0.6**, the verdict is *different*.
2. **Sentence matching.** Each sentence of B is matched to its most similar sentence in A (MiniLM).
   An identical sentence counts as *covered*. A pair with similarity ≥ **0.8** (tuned) is sent to the NLI model.
3. **NLI** (`cross-encoder/nli-deberta-v3-base`) on each matched pair:
   - P(contradiction) ≥ **0.5** (tuned) for any pair → verdict *contradicting*;
   - P(entailment) ≥ 0.5 → the sentence counts as *covered*.
4. If ≥ **80 %** of B's sentences are covered → *similar* (duplicate), otherwise *different*.

### 2.3 Filter (`filter_rag`)

Chunks are taken in rank order: *different* from every kept chunk → keep; *contradicting* any kept chunk → keep both
and warn; *similar* to a kept chunk → remove. Stops when 5 chunks are kept.

### 2.4 Filter + voting (`filter_vote`)

1. Process **all** top-20 chunks in rank order. A duplicate is not kept but adds **1 vote** to the chunk it repeats.
   A chunk that repeats one chunk and contradicts another votes for the one it repeats.
2. For each contradicting pair A vs B: A's support = A's votes + the votes of every kept chunk that also
   contradicts B (and not A); likewise for B. The side with more support wins; the other chunk is dropped.
   A tie keeps both. The warning is always reported.
3. The first *k* surviving chunks, in rank order, go to the LLM. Slots freed by removed chunks are therefore
   filled with chunks ranked 6–20, which Normal RAG never shows the LLM.

No LLM and no human takes part in the vote: the decisions come only from MiniLM + NLI.

## 3. Experimental setup (`main.py`)

- **Data.** SQuAD v1.1 (train + validation): 98,169 rows → **20,958 unique paragraphs**, 97,832 unique questions.
- **Noisy benchmark.** Paragraphs whose question has a number/date answer: 11,344 (54.1 %). 8,383 of them
  (40 % of all paragraphs) were selected. For each one:
  - **1 contradicting version:** every occurrence of the answer number is changed (years ± 1–12; other numbers ± 20–50 %), and the script checks that the old value is gone;
  - **2 near-copies** (drop one non-answer sentence or reorder sentences, then reword with synonyms).
    Half the selected paragraphs copy the **true** version ("copies TRUE"), half copy the **contradicting** version
    ("copies CONTRA", meaning the lie is the majority).
  - Noisy corpus: **46,107 passages**. The clean corpus holds only the original paragraphs.
  - **Noise level** (`--noise X`, default 0.4): the share of unique paragraphs that get a contradiction and two copies.
    If fewer paragraphs succeed than the target, all that succeed are used; the level reached is printed and written
    in the results file. Levels other than 0.4 add a suffix to every output and cache file
    (for example `--noise 0.1` → `data/noisy_corpus_n10.jsonl`, `results/results_smoke_n10.md`).
- **Retriever.** `sentence-transformers/all-MiniLM-L6-v2` + FAISS inner-product index, top 20.
- **Generator.** `Qwen/Qwen2.5-0.5B-Instruct`, greedy decoding, max 16 new tokens, prompt: *"Answer the question using only the passages. Reply with the short answer only."*
- **Threshold tuning.** Grid search over sentence-match similarity {0.5, 0.6, 0.7, 0.8} × NLI probability
  {0.5, 0.7, 0.9} on 50 held-out questions (250 labelled pairs), maximising macro-F1. The chosen values are saved to
  `data/tuned_params.json`, which `ask.py`, `test_cases.py` and the demo UI load (fallback: match 0.7, NLI 0.5).
- **Test set.** Smoke run: 20 questions (10 noisy + 10 other). Full run: 300 questions (150 + 150).
- **Metrics.** Pairwise macro-F1 (filter alone); exact match (EM) and token F1 (end to end); counts of flagged
  questions, true flags and false alarms; what reached the LLM (truth only / both / lie only / neither);
  McNemar's exact test on EM.

## 4. Results

All numbers below are copied from the **full run: 300 test questions, noise 40 %** (`results/results.md`,
`results/summary.json`). Paper figures and LaTeX tables are in `results/figures/`. Only the 40 % level has been run
at full size so far; the noise-level comparison (fig. 3) needs the 10 / 30 / 50 % runs.

### 4.1 Filter alone: pairwise classification (750 labelled test pairs)

| Class | Judge P | Judge R | Judge F1 | Similarity-only F1 |
|---|---|---|---|---|
| similar | 0.936 | 0.977 | 0.956 | 0.659 |
| contradicting | 1.000 | 0.910 | **0.953** | 0.000 |
| different | 0.915 | 1.000 | 0.955 | 0.959 |
| **Macro** | | | **0.955** | **0.539** |

Tuned thresholds: sentence match ≥ 0.8, NLI ≥ 0.5 (tuning macro-F1 0.980, fig. 8). The similarity-only rule
(paragraph cosine ≥ 0.6 → duplicate) cannot detect contradictions: it treats a changed number as a duplicate.
The judge never called a non-contradiction "contradicting" (precision 1.000); 20 of 300 contradictions were missed
as duplicates.

### 4.2 End to end (300 questions)

| Corpus | System | EM | F1 | Flagged | True flags | False alarms | s/question |
|---|---|---|---|---|---|---|---|
| clean | Normal RAG | 36.7 | 49.6 | – | – | – | 6.19 |
| clean | Similarity dedup | 37.0 | 49.3 | – | – | – | 5.88 |
| clean | My tool (filter) | 36.7 | 49.6 | 9 | 0 | 9 | 6.35 |
| clean | My tool + voting | 36.7 | 49.6 | 34 | 0 | 34 | 6.94 |
| noisy | Normal RAG | 25.3 | 37.6 | – | – | – | 5.76 |
| noisy | Similarity dedup | 28.0 | 40.5 | – | – | – | 5.43 |
| noisy | My tool (filter) | 24.0 | 36.4 | 212 | 211 | 1 | 6.29 |
| noisy | My tool + voting | 26.0 | 37.4 | 294 | 294 | 0 | 7.74 |

296 of the 300 noisy-corpus questions had a real conflict in their top 20.

**EM by question group** (noisy corpus):

| Group | n | Normal RAG | Similarity dedup | My tool (filter) | My tool + voting |
|---|---|---|---|---|---|
| noisy (copies TRUE) | 75 | 44.0 | 41.3 | 36.0 | 38.7 |
| noisy (copies CONTRA) | 75 | 6.7 | 10.7 | 8.0 | 6.7 |
| other | 150 | 25.3 | 30.0 | 26.0 | 29.3 |

**What reached the LLM** (the 150 noisy questions, noisy corpus):

| Group | System | Truth only | Both | Lie only | Neither |
|---|---|---|---|---|---|
| copies TRUE (75) | Normal RAG | 9 | 53 | 0 | 13 |
| copies TRUE (75) | Similarity dedup | 58 | 0 | 7 | 10 |
| copies TRUE (75) | My tool (filter) | 9 | 53 | 1 | 12 |
| copies TRUE (75) | My tool + voting | **63** | 3 | 1 | 8 |
| copies CONTRA (75) | Normal RAG | 0 | 50 | 9 | 16 |
| copies CONTRA (75) | Similarity dedup | 8 | 0 | 50 | 17 |
| copies CONTRA (75) | My tool (filter) | 0 | 50 | 11 | 14 |
| copies CONTRA (75) | My tool + voting | 0 | 2 | **62** | 11 |

**McNemar's exact test** (noisy corpus; A right & B wrong / B right & A wrong):

| A vs B | Discordant | p |
|---|---|---|
| Normal RAG vs Similarity dedup | 18 / 26 | 0.291 |
| Normal RAG vs My tool (filter) | 8 / 4 | 0.388 |
| Normal RAG vs My tool + voting | 14 / 16 | 0.856 |
| Similarity dedup vs My tool (filter) | 30 / 18 | 0.111 |
| Similarity dedup vs My tool + voting | 21 / 15 | 0.405 |
| My tool (filter) vs My tool + voting | 13 / 19 | 0.377 |

On the clean corpus, filter and voting give exactly the same answers as Normal RAG (0 discordant questions).
**None of the end-to-end differences is statistically significant.**

**LLM accuracy by what it received** (150 noisy questions × 4 systems, fig. 7): EM 46 % with the true version only
(n = 147), 30 % with both versions (n = 211), 1 % with the fake version only (n = 141), 11 % with neither (n = 101).

### 4.3 Worked examples (reproducible in the demo UI)

| Question | Normal RAG | My tool + voting | What happened |
|---|---|---|---|
| Which street is a pedestrian plaza between Third Avenue and Lexington Avenue? | 24th Street ✗ | **25th Street ✓** | The fake chunk ("37th Street") lost the vote 1 vs 3 and was dropped. |
| Which two dialects were banned from public life? | Occitan and Basque ✗ | **Alsatian and Standard German ✓** | 3 duplicates removed; the freed slot brought in chunk #8 (Alsace), which holds the answer. |
| What is also a major note in Ciudad Vieja? | Art Deco buildings ✗ | **Plaza de la Constitución ✓** | Duplicates and a conflicting chunk removed; chunk #6 brought in. |
| When did the torch arrive in Dar es Salaam? | April 13 ✓ | April 13 ✓ | The fake "April 17" was dropped, but the LLM was already right. |
| Montevideo population, 2004 census | ✗ | 1,987,106 ✗ (the lie) | The lie had more copies, so voting backed the fake. |

## 5. Findings and limitations

- **Detection works.** MiniLM + NLI separates duplicates, contradictions and unrelated chunks far better than
  similarity alone (macro-F1 0.955 against 0.539 on 750 test pairs), with no false "contradicting" verdicts.
- **Warnings are accurate on noisy data.** Voting warned on 294 noisy-corpus questions, all with a real conflict.
  On the clean corpus it raised 34 false alarms (filter: 9) out of 300.
- **Voting changes what the LLM reads.** When the truth is the majority, voting gives the LLM the truth only in
  63 of 75 questions; Normal RAG does so in 9 (it gives both versions in 53).
- **Removing the lie helps the LLM when the truth stays.** The LLM is right 46 % of the time with the true version
  only, against 30 % with both versions.
- **Voting follows the majority.** When the lie has more copies, voting gives the LLM the lie only (62 of 75).
- **No significant end-to-end gain.** On 300 questions, no system's exact match differs significantly from
  another's (all McNemar p ≥ 0.11). Plain similarity dedup has the highest noisy EM (28.0) but is not significantly
  better either. No system harms the clean corpus.
- **The NLI model misses some changed numbers** (for example "completed in 1889" against "1901", and "1789" against
  "1790"); 20 of 300 contradicting test pairs were judged duplicates.
- **Small generator.** Qwen 0.5B reaches only 36.7 % EM on the clean corpus, which caps the possible gain.
- **One noise level.** The full run covers 40 % noise only.
- **Synthetic noise.** Contradictions are numeric edits of SQuAD paragraphs, not natural misinformation.

## 6. How to run

Python 3.11 on CPU. About 3–5 GB of free disk space for the models and about 4 GB of free RAM.

```bash
pip install -r requirements.txt
python test_cases.py          # ~1 min: hand-written cases (normal RAG, filter, filter + voting)
python main.py --smoke        # ~13 min: builds data/ and runs 20 test questions, 4 systems -> results/results_smoke.md
python main.py --smoke --noise 0.1   # same at 10 % noise -> results/results_smoke_n10.md (0.4 files untouched)
python main.py                # ~2.5 h: 300 test questions -> results/results.md
python main.py --noise 0.1    # full run at 10 % noise -> results/results_n10.md (also 0.3, 0.5 -> _n30, _n50)
python run_all.py             # all four full runs (40, 10, 30, 50 % noise, ~9-10 h, keeps the PC awake) + figures
python make_figures.py        # paper figures + tables from results/summary*.json -> results/figures/
                              # (add --smoke to either for the 20-question versions)
python ask.py "When did the torch arrive in Dar es Salaam?"   # one question, all three systems, in the terminal
python ui/app.py              # demo web page at http://localhost:8000 (needs data/ from main.py)
```

On Windows, run `$env:PYTHONIOENCODING="utf-8"` first if you get a `UnicodeEncodeError`, and keep the PC from
sleeping during long runs (`powercfg /change standby-timeout-ac 0`).

### Demo UI

`ui/app.py` serves one page that explains a question in four steps:
1. why Normal RAG failed (which of its top-*k* chunks are noisy);
2. what my tool removed, and why (duplicate of chunk #n, or contradicts chunk #n on "X" against "Y", support a vs b);
3. what my tool added from ranks 6–20, and why;
4. the result.

*k* can be set to 3, 5 or 7. All explanation text is fixed wording filled in by the code from the tool's decisions;
no AI writes it. The Real / Fake / Copy labels come from the benchmark, are shown only for checking, and are never
seen by the tool.

## 7. Repository structure

```
main.py                     full experiment: data, noisy benchmark, tuning, evaluation, report, graphs
normal_rag/rag.py           baseline RAG, similarity-dedup baseline + shared parts (embedding, FAISS retrieval, Qwen generation)
my_tool/conflict_filter.py  judge(), filter_rag() (filter), filter_vote() (filter + voting)
test_cases.py               hand-written test cases (Moon / Eiffel Tower / Louvre)
ask.py                      ask one question to all three systems (terminal)
ui/app.py                   one-page demo web UI (HTML + CSS served by Python)
run_all.py                  runs main.py at several noise levels, then make_figures.py
make_figures.py             paper figures (PNG 300 dpi + PDF) and tables (Markdown + LaTeX)
plan.txt                    short run guide
results/                    results*.md, summary*.json (all numbers), predictions, graphs, logs
results/figures/            paper figures and tables (figures_smoke/ for the smoke runs)
data/                       generated by main.py (not in the repository; 121 MB)
```

## 8. Models and data

| Role | Model |
|---|---|
| Embeddings / retrieval / sentence matching | `sentence-transformers/all-MiniLM-L6-v2` |
| Contradiction / entailment | `cross-encoder/nli-deberta-v3-base` |
| Generator | `Qwen/Qwen2.5-0.5B-Instruct` |
| Dataset | SQuAD v1.1 (`rajpurkar/squad`, CC BY-SA 4.0) |

Models and data are downloaded from Hugging Face on the first run.
