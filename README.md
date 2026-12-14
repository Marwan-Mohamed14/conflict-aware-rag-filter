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

Three systems are compared. All share the same retriever, the same prompt and the same LLM.

| System | What it gives the LLM |
|---|---|
| **Normal RAG** (baseline) | The top *k* = 5 of the top 20 retrieved chunks, unchecked. |
| **My tool (filter)** | Goes through the top 20 in rank order until 5 are kept. Removes near-duplicates; keeps both sides of a contradiction and raises a warning. |
| **My tool + voting** | Same filter, but removed duplicates count as **votes** for the chunk they repeat. In a contradiction, the side backed by more chunks wins and the other is dropped. Freed slots go to lower-ranked chunks. |

### 2.1 Pairwise judge (`judge` in `my_tool/conflict_filter.py`)

For a new chunk B compared with an already kept chunk A:

1. **Paragraph similarity.** Cosine similarity of the MiniLM vectors. If below **0.6**, the verdict is *different*.
2. **Sentence matching.** Each sentence of B is matched to its most similar sentence in A (MiniLM).
   An identical sentence counts as *covered*. A pair with similarity ≥ **0.7** (tuned) is sent to the NLI model.
3. **NLI** (`cross-encoder/nli-deberta-v3-base`) on each matched pair:
   - P(contradiction) ≥ **0.5** (tuned) for any pair → verdict *contradicting*;
   - P(entailment) ≥ 0.5 → the sentence counts as *covered*.
4. If ≥ **80 %** of B's sentences are covered → *similar* (duplicate), otherwise *different*.

### 2.2 Filter (`filter_rag`)

Chunks are taken in rank order: *different* from every kept chunk → keep; *contradicting* any kept chunk → keep both
and warn; *similar* to a kept chunk → remove. Stops when 5 chunks are kept.

### 2.3 Filter + voting (`filter_vote`)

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
- **Retriever.** `sentence-transformers/all-MiniLM-L6-v2` + FAISS inner-product index, top 20.
- **Generator.** `Qwen/Qwen2.5-0.5B-Instruct`, greedy decoding, max 16 new tokens, prompt: *"Answer the question using only the passages. Reply with the short answer only."*
- **Threshold tuning.** Grid search over sentence-match similarity {0.5, 0.6, 0.7, 0.8} × NLI probability
  {0.5, 0.7, 0.9} on 50 held-out questions (250 labelled pairs), maximising macro-F1.
- **Test set.** Smoke run: 20 questions (10 noisy + 10 other). Full run: 300 questions (150 + 150).
- **Metrics.** Pairwise macro-F1 (filter alone); exact match (EM) and token F1 (end to end); counts of flagged
  questions, true flags and false alarms; what reached the LLM (truth only / both / lie only / neither);
  McNemar's exact test on EM.

## 4. Results

> **Status.** The latest results come from the **smoke run (20 test questions)**, `results/results_smoke.md`,
> which compares all three systems. The full 300-question run with voting has not been completed yet. The earlier
> full run (filter only, without voting) is summarised in 4.4.

### 4.1 Filter alone: pairwise classification (50 labelled test pairs)

| Class | Filter P | Filter R | Filter F1 | Similarity-only F1 |
|---|---|---|---|---|
| similar | 1.000 | 0.950 | 0.974 | 0.656 |
| contradicting | 1.000 | 1.000 | **1.000** | 0.000 |
| different | 0.909 | 1.000 | 0.952 | 0.947 |
| **Macro** | | | **0.976** | **0.534** |

The similarity-only baseline (paragraph cosine ≥ 0.6 → duplicate) cannot detect contradictions: it treats a changed
number as a duplicate.

### 4.2 End to end (smoke run, 20 questions)

| Corpus | System | EM | F1 | Flagged | True flags | False alarms |
|---|---|---|---|---|---|---|
| clean | Normal RAG | 20.0 | 40.7 | – | – | – |
| clean | My tool (filter) | 20.0 | 40.7 | 1 | 0 | 1 |
| clean | My tool + voting | 20.0 | 40.7 | 4 | 0 | 4 |
| noisy | Normal RAG | 5.0 | 22.5 | – | – | – |
| noisy | My tool (filter) | 15.0 | 31.0 | 16 | 16 | 0 |
| noisy | My tool + voting | **20.0** | **32.8** | 20 | 20 | 0 |

**What reached the LLM** (the 10 noisy questions, noisy corpus):

| Group | System | Truth only | Both | Lie only | Neither |
|---|---|---|---|---|---|
| copies TRUE (5) | Normal RAG | 0 | 3 | 0 | 2 |
| copies TRUE (5) | My tool (filter) | 0 | 3 | 0 | 2 |
| copies TRUE (5) | My tool + voting | **3** | 0 | 0 | 2 |
| copies CONTRA (5) | Normal RAG | 0 | 4 | 0 | 1 |
| copies CONTRA (5) | My tool + voting | 0 | 0 | **4** | 1 |

**McNemar (noisy corpus).** Normal vs filter: 0 / 2 discordant, p = 0.50. Normal vs voting: 0 / 3, p = 0.25.
With 20 questions **none of the differences is statistically significant**.

### 4.3 Worked examples (reproducible in the demo UI)

| Question | Normal RAG | My tool + voting | What happened |
|---|---|---|---|
| Which street is a pedestrian plaza between Third Avenue and Lexington Avenue? | 24th Street ✗ | **25th Street ✓** | The fake chunk ("37th Street") lost the vote 1 vs 3 and was dropped. |
| Which two dialects were banned from public life? | Occitan and Basque ✗ | **Alsatian and Standard German ✓** | 3 duplicates removed; the freed slot brought in chunk #8 (Alsace), which holds the answer. |
| What is also a major note in Ciudad Vieja? | Art Deco buildings ✗ | **Plaza de la Constitución ✓** | Duplicates and a conflicting chunk removed; chunk #6 brought in. |
| When did the torch arrive in Dar es Salaam? | April 13 ✓ | April 13 ✓ | The fake "April 17" was dropped, but the LLM was already right. |
| Montevideo population, 2004 census | ✗ | 1,987,106 ✗ (the lie) | The lie had more copies, so voting backed the fake. |

### 4.4 Earlier full run (300 questions, filter **without** voting)

| | Normal RAG | My tool (filter) |
|---|---|---|
| EM, clean corpus | 36.7 | 36.7 |
| EM, noisy corpus | 25.3 | 24.0 (McNemar p = 0.39) |
| Filter-alone macro-F1 | 0.54 (similarity only) | 0.955 |
| Correct warnings (noisy) | – | 211 of 212 |

Without voting, the filter detects conflicts very well but does not improve the answers: it keeps both the truth
and the lie, and the LLM never sees the warning. This result motivated the voting step.

## 5. Findings and limitations

- **Detection works.** MiniLM + NLI separates duplicates, contradictions and unrelated chunks far better than
  similarity alone (macro-F1 0.976 against 0.534 on the smoke test pairs; 0.955 against 0.54 in the earlier full run).
- **Voting changes what the LLM reads.** When the truth is the majority, the LLM gets the truth only; Normal RAG
  gives it both versions. Removing duplicates also frees slots for lower-ranked chunks, which sometimes hold the answer.
- **Voting follows the majority.** When the lie has more copies, voting removes the truth.
- **The NLI model misses some changed numbers** (for example "completed in 1889" against "1901", and "1789" against
  "1790"). The two versions are then treated as duplicates, and the real one can be removed.
- **Small generator.** Qwen 0.5B reaches only 36.7 % EM on the clean corpus, which caps the possible gain.
- **No significance yet.** The voting results come from 20 questions; the 300-question run is needed.
- **Synthetic noise.** Contradictions are numeric edits of SQuAD paragraphs, not natural misinformation.

## 6. How to run

Python 3.11 on CPU. About 3–5 GB of free disk space for the models and about 4 GB of free RAM.

```bash
pip install -r requirements.txt
python test_cases.py          # ~1 min: hand-written cases, all three systems
python main.py --smoke        # ~10 min: builds data/ and runs 20 test questions -> results/results_smoke.md
python main.py                # ~2 h: 300 test questions -> results/results.md
python ask.py "When did the torch arrive in Dar es Salaam?"   # one question, all three systems, in the terminal
python ui/app.py              # demo web page at http://localhost:8000 (needs data/ from main.py)
```

On Windows, run `$env:PYTHONIOENCODING="utf-8"` first if you get a `UnicodeEncodeError`.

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
normal_rag/rag.py           baseline RAG + shared parts (embedding, FAISS retrieval, Qwen generation)
my_tool/conflict_filter.py  judge(), filter_rag() (filter), filter_vote() (filter + voting)
test_cases.py               hand-written test cases (Moon / Eiffel Tower / Louvre)
ask.py                      ask one question to all three systems (terminal)
ui/app.py                   one-page demo web UI (HTML + CSS served by Python)
plan.txt                    short run guide
results/                    results_smoke.md, graphs, predictions, logs, test case output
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
