# Conflict-Aware Filtering for RAG: results

Run: `python main.py --smoke` (20 questions), then `python main.py` (300). This file is from the SMOKE run.

**Noise level: 40%** of unique paragraphs targeted (8383); reached 8383 = 40.0%.

Hardware: CPU only. Generator: Qwen/Qwen2.5-0.5B-Instruct (greedy). Total runtime: 14.7 min.

## Data and benchmark

- SQuAD train+validation: 98169 rows -> 20958 unique paragraphs, 97832 unique questions, 103325 sentences.
- Paragraphs with a number/date answer (contains a digit): 11344 (54.1%).
- Selected (contradiction created, old value verified gone): 8383 = 40.0% of unique paragraphs.
- Noisy corpus: 46107 passages (original / 1 contradicting / 2 similar per selected paragraph; half the copies repeat the TRUE paragraph).
- Test: 20 questions (10 with noisy paragraphs, 10 without). Tuning: 50 other questions (250 pairs).

## Threshold tuning (tuning pairs only)

| sentence match sim | NLI prob | macro-F1 |
|---|---|---|
| 0.5 | 0.5 | 0.945 |
| 0.5 | 0.7 | 0.933 |
| 0.5 | 0.9 | 0.928 |
| 0.6 | 0.5 | 0.945 |
| 0.6 | 0.7 | 0.933 |
| 0.6 | 0.9 | 0.928 |
| 0.7 | 0.5 | 0.950 |
| 0.7 | 0.7 | 0.938 |
| 0.7 | 0.9 | 0.933 |
| 0.8 | 0.5 | 0.950 |
| 0.8 | 0.7 | 0.938 |
| 0.8 | 0.9 | 0.933 |

Chosen: sentence match >= 0.7, NLI prob >= 0.5. Fixed: paragraph sim 0.6, coverage 80%.

## Filter alone (50 labelled test pairs)

| class | filter P | filter R | filter F1 | sim-only P | sim-only R | sim-only F1 |
|---|---|---|---|---|---|---|
| similar | 1.000 | 0.950 | 0.974 | 0.488 | 1.000 | 0.656 |
| contradicting | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| different | 0.909 | 1.000 | 0.952 | 1.000 | 0.900 | 0.947 |
| **macro** | | | **0.976** | | | **0.534** |

Confusion matrices (rows = gold, columns = predicted: similar / contradicting / different):

| gold | filter | sim-only |
|---|---|---|
| similar | [19, 0, 1] | [20, 0, 0] |
| contradicting | [0, 20, 0] | [20, 0, 0] |
| different | [0, 0, 10] | [1, 0, 9] |

Similarity-only rule: paragraph sim >= 0.6 -> similar (removed), else different. It cannot output 'contradicting'.

## Full system

| corpus | system | EM | F1 | flagged Qs | true flags | false alarms | Qs with real conflict in top-20 | s/question |
|---|---|---|---|---|---|---|---|---|
| clean | Normal RAG | 20.0 | 40.7 | - | - | - | 0 | 7.94 |
| clean | Similarity dedup | 20.0 | 36.8 | - | - | - | 0 | 8.80 |
| clean | My tool (filter) | 20.0 | 40.7 | 1 | 0 | 1 | 0 | 8.23 |
| clean | My tool + voting | 20.0 | 40.7 | 4 | 0 | 4 | 0 | 9.04 |
| noisy | Normal RAG | 5.0 | 22.5 | - | - | - | 20 | 6.72 |
| noisy | Similarity dedup | 15.0 | 31.2 | - | - | - | 20 | 6.14 |
| noisy | My tool (filter) | 15.0 | 31.0 | 16 | 16 | 0 | 20 | 7.83 |
| noisy | My tool + voting | 20.0 | 32.8 | 20 | 20 | 0 | 20 | 8.90 |

Seconds/question = retrieval + filter + generation (generation time reused when both systems send identical passages).

### EM by question group

| corpus | group | n | normal EM | sim-dedup EM | filter EM | vote EM |
|---|---|---|---|---|---|---|
| clean | noisy (copies TRUE) | 5 | 20.0 | 20.0 | 20.0 | 20.0 |
| clean | noisy (copies CONTRA) | 5 | 40.0 | 40.0 | 40.0 | 40.0 |
| clean | other | 10 | 10.0 | 10.0 | 10.0 | 10.0 |
| noisy | noisy (copies TRUE) | 5 | 20.0 | 40.0 | 20.0 | 40.0 |
| noisy | noisy (copies CONTRA) | 5 | 0.0 | 0.0 | 0.0 | 0.0 |
| noisy | other | 10 | 0.0 | 10.0 | 20.0 | 20.0 |

### What reached the LLM (noisy questions, noisy corpus)

For each noisy question: did the passages given to the LLM contain the TRUE version of its paragraph, the LIE, both, or neither?

| group | system | truth only | both | lie only | neither |
|---|---|---|---|---|---|
| noisy (copies TRUE) | Normal RAG | 0 | 3 | 0 | 2 |
| noisy (copies TRUE) | Similarity dedup | 3 | 0 | 0 | 2 |
| noisy (copies TRUE) | My tool (filter) | 0 | 3 | 0 | 2 |
| noisy (copies TRUE) | My tool + voting | 3 | 0 | 0 | 2 |
| noisy (copies CONTRA) | Normal RAG | 0 | 4 | 0 | 1 |
| noisy (copies CONTRA) | Similarity dedup | 0 | 0 | 4 | 1 |
| noisy (copies CONTRA) | My tool (filter) | 0 | 4 | 0 | 1 |
| noisy (copies CONTRA) | My tool + voting | 0 | 0 | 4 | 1 |

## McNemar's test on exact match (exact binomial)

| corpus | A vs B | A right, B wrong | B right, A wrong | p-value |
|---|---|---|---|---|
| clean | Normal RAG vs Similarity dedup | 0 | 0 | 1.0000 |
| clean | Normal RAG vs My tool (filter) | 0 | 0 | 1.0000 |
| clean | Normal RAG vs My tool + voting | 0 | 0 | 1.0000 |
| clean | Similarity dedup vs My tool (filter) | 0 | 0 | 1.0000 |
| clean | Similarity dedup vs My tool + voting | 0 | 0 | 1.0000 |
| clean | My tool (filter) vs My tool + voting | 0 | 0 | 1.0000 |
| noisy | Normal RAG vs Similarity dedup | 0 | 2 | 0.5000 |
| noisy | Normal RAG vs My tool (filter) | 0 | 2 | 0.5000 |
| noisy | Normal RAG vs My tool + voting | 0 | 3 | 0.2500 |
| noisy | Similarity dedup vs My tool (filter) | 1 | 1 | 1.0000 |
| noisy | Similarity dedup vs My tool + voting | 0 | 1 | 1.0000 |
| noisy | My tool (filter) vs My tool + voting | 0 | 1 | 1.0000 |

## Traced examples (noisy corpus)

### Voting drops the lie and turns a wrong answer into a right one

- Question: Which street is a pedestrian plaza between Third Avenue and Lexington Avenue?
- Gold: ['25th Street']
- Planted contradicting value: 37th Street (copies repeat TRUE)
- Normal RAG top-5 labels: ['similar_true', 'original', 'similar_true', 'contradicting', 'original'] -> answer **24th Street** (EM 0)
- Similarity dedup kept labels: ['similar_true', 'similar_true', 'original', 'similar_true', 'similar_true'] -> answer **25th Street** (EM 1)
- Filter kept labels: ['similar_true', 'original', 'similar_true', 'contradicting', 'original'] -> answer **24th Street** (EM 0) + WARNING
- Filter + voting kept labels: ['similar_true', 'original', 'similar_true', 'original', 'similar_true'] -> answer **25th Street** (EM 1) + WARNING

Voting log:

```
  #1  similar_true           -> kept (new information)
  #2  original               -> kept (new information)
  #3  similar_true           -> kept (new information)
  #4  contradicting          -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "25th Street, which is in three parts, starts at FDR Drive, is a pedestrian plaza between Third Avenue and Lexington Avenue, and ends at Madison."
          this passage says: "37th Street, which is in three parts, starts at FDR Drive, is a pedestrian plaza between Third Avenue and Lexington Avenue, and ends at Madison."
        conflict found (NLI 100% sure):
          kept passage says: "Then West 24th and 25th Streets continue from Fifth Avenue to Eleventh Avenue (25th) or Twelfth Avenue (24th)."
          this passage says: "Then West 24th and 37th Streets continue from Fifth Avenue to Eleventh Avenue (37th) or Twelfth Avenue (24th)."
  #5  original               -> VOTE for #3 (same info as #3)
        conflict found (NLI 100% sure):
          kept passage says: "37th Street, which is in three parts, starts at FDR Drive, is a pedestrian plaza between Third Avenue and Lexington Avenue, and ends at Madison."
          this passage says: "25th Street, which is in three parts, starts at FDR Drive, is a pedestrian plaza between Third Avenue and Lexington Avenue, and ends at Madison."
        conflict found (NLI 93% sure):
          kept passage says: "Then West 24th and 37th Streets continue from Fifth Avenue to Eleventh Avenue (37th) or Twelfth Avenue (24th)."
          this passage says: "Then West 24th and 25th Streets continue from Fifth Avenue to Eleventh Avenue (25th) or Twelfth Avenue (24th)."
  #6  original               -> VOTE for #1 (same info as #1)
  #7  similar_true           -> VOTE for #3 (same info as #3)
        conflict found (NLI 100% sure):
          kept passage says: "37th Street, which is in three parts, starts at FDR Drive, is a pedestrian plaza between Third Avenue and Lexington Avenue, and ends at Madison."
          this passage says: "25th Street, which is in three parts, starts at FDR Drive, is a pedestrian plaza between Third Avenue and Lexington Avenue, and ends at Madison."
        conflict found (NLI 93% sure):
          kept passage says: "Then West 24th and 37th Streets continue from Fifth Avenue to Eleventh Avenue (37th) or Twelfth Avenue (24th)."
          this passage says: "Then West 24th and 25th Streets continue from Fifth Avenue to Eleventh Avenue (25th) or Twelfth Avenue (24th)."
  #8  original               -> kept (new information)
  #9  contradicting          -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 99% sure):
          kept passage says: "E 122nd Street runs four blocks (2,250 feet (690 m)) west from the intersection of Second Avenue and terminates at the intersection of Madison Avenue at Marcus "
          this passage says: "E 163nd Street runs four blocks (2,250 feet (690 m)) west from the intersection of Second Avenue and terminates at the intersection of Madison Avenue at Marcus "
  #10 similar_true           -> kept (new information)
  #11 original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 99% sure):
          kept passage says: "181st Street is a major thoroughfare running through the Washington Heights neighborhood."
          this passage says: "West of Fort Washington Avenue, 181st Street is largely residential, bordering Hudson Heights and having a few shops to serve the local residents."
  #12 similar_true           -> VOTE for #1 (same info as #1)
        conflict found (NLI 100% sure):
          kept passage says: "E 163nd Street runs four blocks (2,250 feet (690 m)) west from the intersection of Second Avenue and terminates at the intersection of Madison Avenue at Marcus "
          this passage says: "E 122nd Street runs four blocks (2,250 feet (690 m)) west from the intersection of Second Avenue and terminates at the intersection of Madison Avenue at Marcus "
  #13 similar_true           -> kept (new information)
  #14 similar_true           -> kept (new information)
  #15 similar_true           -> VOTE for #10 (same info as #10)
        conflict found (NLI 100% sure):
          kept passage says: "West of Fort Washington Avenue, 181st Street is largely residential, bordering Hudson Heights and having a few shops to serve the local residents."
          this passage says: "181st Street is a major thoroughfare running through the Washington Heights neighborhood."
  #16 original               -> kept (new information)
  #17 original               -> VOTE for #10 (same info as #10)
        conflict found (NLI 100% sure):
          kept passage says: "West of Fort Washington Avenue, 181st Street is largely residential, bordering Hudson Heights and having a few shops to serve the local residents."
          this passage says: "181st Street is a major thoroughfare running through the Washington Heights neighborhood."
  #18 similar_true           -> kept (new information)
  #19 original               -> kept (new information)
  #20 contradicting          -> kept (new information)
  CONFLICT #1 vs #9: votes 3 vs 1 -> #1 wins, #9 DROPPED
  CONFLICT #3 vs #4: votes 3 vs 1 -> #3 wins, #4 DROPPED
  CONFLICT #10 vs #11: votes 3 vs 1 -> #10 wins, #11 DROPPED
  given to the AI: #1, #2, #3, #8, #10
```

### Voting drops the lie (truth is the majority)

- Question: How many pages had Darwin's sketch grown to in 1844?
- Gold: ['230-page']
- Planted contradicting value: 141-page (copies repeat TRUE)
- Normal RAG top-5 labels: ['original', 'contradicting', 'similar_true', 'similar_true', 'similar_contra'] -> answer **230** (EM 0)
- Similarity dedup kept labels: ['original', 'similar_contra', 'original'] -> answer **230** (EM 0)
- Filter kept labels: ['original', 'contradicting', 'similar_true', 'similar_true', 'similar_contra'] -> answer **230** (EM 0) + WARNING
- Filter + voting kept labels: ['original', 'similar_contra', 'contradicting', 'original', 'original'] -> answer **230** (EM 0) + WARNING

Voting log:

```
  #1  original               -> kept (new information)
  #2  contradicting          -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 230-pag"
          this passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 141-pag"
  #3  similar_true           -> VOTE for #1 (same info as #1)
        conflict found (NLI 100% sure):
          kept passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 141-pag"
          this passage says: "Darwin started correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 230-p"
  #4  similar_true           -> VOTE for #1 (same info as #1)
        conflict found (NLI 100% sure):
          kept passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 141-pag"
          this passage says: "Darwin started correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 230-p"
  #5  similar_contra         -> kept (new information)
  #6  similar_contra         -> VOTE for #5 (same info as #5)
  #7  original               -> VOTE for #5 (same info as #5)
  #8  contradicting          -> VOTE for #5 (same info as #5)
  #9  original               -> kept (new information)
  #10 contradicting          -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "Gray managed to negotiate a 5% royalty with Appleton's of New York, who got their edition out in mid January 1860, and the other two withdrew."
          this passage says: "Gray managed to negotiate a 4% royalty with Appleton's of New York, who got their edition out in mid January 1860, and the other two withdrew."
  #11 original               -> kept (new information)
  #12 original               -> kept (new information)
  #13 original               -> kept (new information)
  #14 similar_contra         -> VOTE for #10 (same info as #10)
        conflict found (NLI 100% sure):
          kept passage says: "Gray managed to negotiate a 5% royalty with Appleton's of New York, who got their edition out in mid January 1860, and the other two withdrew."
          this passage says: "Gray managed to negotiate a 4% royalty with Appleton's of New York, who got their edition out in mid January 1860, and the other two withdrew."
  #15 similar_true           -> kept (new information)
  #16 contradicting          -> kept (new information)
  #17 original               -> kept (new information)
  #18 similar_true           -> kept (new information)
  #19 original               -> VOTE for #16 (same info as #16)
  #20 similar_contra         -> VOTE for #10 (same info as #10)
        conflict found (NLI 100% sure):
          kept passage says: "Gray managed to negotiate a 5% royalty with Appleton's of New York, who got their edition out in mid January 1860, and the other two withdrew."
          this passage says: "Gray managed to negotiate a 4% royalty with Appleton's of New York, who got their edition out in mid January 1860, and the other two withdrew."
  CONFLICT #1 vs #2: votes 3 vs 1 -> #1 wins, #2 DROPPED
  CONFLICT #9 vs #10: votes 1 vs 3 -> #10 wins, #9 DROPPED
  given to the AI: #1, #5, #10, #11, #12
```

### Filter flags a real conflict and answers correctly

- Question: When did the torch arrive in Dar es Salaam?
- Gold: ['April 13']
- Planted contradicting value: April 17 (copies repeat TRUE)
- Normal RAG top-5 labels: ['similar_true', 'original', 'contradicting', 'similar_true', 'similar_contra'] -> answer **April 13** (EM 1)
- Similarity dedup kept labels: ['similar_true', 'similar_contra', 'original', 'similar_true', 'similar_contra'] -> answer **April 13** (EM 1)
- Filter kept labels: ['similar_true', 'contradicting', 'similar_true', 'similar_contra', 'original'] -> answer **April 13** (EM 1) + WARNING
- Filter + voting kept labels: ['similar_true', 'similar_contra', 'similar_contra', 'original', 'similar_true'] -> answer **April 13** (EM 1) + WARNING

Voting log:

```
  #1  similar_true           -> kept (new information)
  #2  original               -> VOTE for #1 (same info as #1)
  #3  contradicting          -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 99% sure):
          kept passage says: "Tanzania: Dar es Salaam was the torch's only stop in Africa, on April 13."
          this passage says: "Tanzania: Dar es Salaam was the torch's only stop in Africa, on April 17."
  #4  similar_true           -> VOTE for #1 (same info as #1)
        conflict found (NLI 99% sure):
          kept passage says: "Tanzania: Dar es Salaam was the torch's only stop in Africa, on April 17."
          this passage says: "Tanzania: Dar es Salaam was the torch's only stop in Africa, on April 13."
  #5  similar_contra         -> kept (new information)
  #6  original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 98% sure):
          kept passage says: "Sultanate of Oman: Muscat was the torch's only stop in the Middle East, on April 11."
          this passage says: "Sultanate of Oman: Muscat was the torch's only stop in the Middle East, on April 14."
  #7  similar_contra         -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 99% sure):
          kept passage says: "Sultanate of Oman: Muscat was the torch's only stop in the Middle East, on April 14."
          this passage says: "Sultanate of Oman: Muscat was the torch's only stop in the Middle East, on April 11."
  #8  contradicting          -> VOTE for #7 (same info as #7)
        conflict found (NLI 99% sure):
          kept passage says: "Sultanate of Oman: Muscat was the torch's only stop in the Middle East, on April 14."
          this passage says: "Sultanate of Oman: Muscat was the torch's only stop in the Middle East, on April 11."
  #9  original               -> kept (new information)
  #10 similar_true           -> kept (new information)
  #11 similar_true           -> VOTE for #10 (same info as #10)
  #12 contradicting          -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "Argentina: The torch relay leg in Buenos Aires, Argentina, held on April 11, started with an artistic show at the Lola Mora amphitheatre in Costanera Sur."
          this passage says: "Argentina: The torch relay leg in Buenos Aires, Argentina, held on April 6, began with an artistic show at the Lola Mora amphitheatre in Costanera Sur."
  #13 original               -> VOTE for #10 (same info as #10)
        conflict found (NLI 100% sure):
          kept passage says: "Argentina: The torch relay leg in Buenos Aires, Argentina, held on April 6, began with an artistic show at the Lola Mora amphitheatre in Costanera Sur."
          this passage says: "Argentina: The torch relay leg in Buenos Aires, Argentina, held on April 11, began with an artistic show at the Lola Mora amphitheatre in Costanera Sur."
  #14 original               -> kept (new information)
  #15 similar_contra         -> kept (new information)
  #16 contradicting          -> kept (new information)
  #17 original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "The route ran 29 km from Medeo stadium to Astana Square."
          this passage says: "The route ran 20 km from Medeo stadium to Astana Square."
  #18 similar_true           -> VOTE for #17 (same info as #17)
        conflict found (NLI 100% sure):
          kept passage says: "The route ran 29 km from Medeo stadium to Astana Square."
          this passage says: "The route ran 20 km from Medeo stadium to Astana Square."
  #19 similar_true           -> kept (new information)
  #20 original               -> kept (new information)
  CONFLICT #1 vs #3: votes 3 vs 1 -> #1 wins, #3 DROPPED
  CONFLICT #5 vs #6: votes 3 vs 1 -> #5 wins, #6 DROPPED
  CONFLICT #6 vs #7: votes 1 vs 3 -> #7 wins, #6 DROPPED
  CONFLICT #10 vs #12: votes 3 vs 1 -> #10 wins, #12 DROPPED
  CONFLICT #16 vs #17: votes 1 vs 2 -> #17 wins, #16 DROPPED
  given to the AI: #1, #5, #7, #9, #10
```

### Voting FAILS: the lie is the majority

- Question: According to the census survey carried out between 15 June and 31 July 2004, what was Montevideo's population?
- Gold: ['1,325,968 persons']
- Planted contradicting value: 1,987,106 persons (copies repeat CONTRA)
- Normal RAG top-5 labels: ['similar_contra', 'similar_contra', 'original', 'contradicting', 'similar_contra'] -> answer **According to the census survey carried out between 15 June and 31** (EM 0)
- Similarity dedup kept labels: ['similar_contra', 'contradicting', 'similar_contra', 'similar_contra', 'similar_contra'] -> answer **1,987,106** (EM 0)
- Filter kept labels: ['similar_contra', 'original', 'contradicting', 'similar_contra', 'original'] -> answer **1,987,106** (EM 0) + WARNING
- Filter + voting kept labels: ['similar_contra', 'similar_contra', 'contradicting', 'similar_contra', 'similar_contra'] -> answer **1,987,106** (EM 0) + WARNING

Voting log:

```
  #1  similar_contra         -> kept (new information)
  #2  similar_contra         -> VOTE for #1 (same info as #1)
  #3  original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "According to the census survey carried out between 15 June and 31 July 2004, Montevideo had a population of 1,987,106 persons, compared to Uruguay's total popul"
          this passage says: "According to the census survey carried out between 15 June and 31 July 2004, Montevideo had a population of 1,325,968 persons, compared to Uruguay's total popul"
  #4  contradicting          -> VOTE for #1 (same info as #1)
        conflict found (NLI 100% sure):
          kept passage says: "According to the census survey carried out between 15 June and 31 July 2004, Montevideo had a population of 1,325,968 persons, compared to Uruguay's total popul"
          this passage says: "According to the census survey carried out between 15 June and 31 July 2004, Montevideo had a population of 1,987,106 persons, compared to Uruguay's total popul"
  #5  similar_contra         -> kept (new information)
  #6  similar_contra         -> VOTE for #5 (same info as #5)
  #7  original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "In 1860, Montevideo had 79,208 inhabitants including a number of people of African origin who had been brought as slaves and had gained their freedom around the"
          this passage says: "In 1860, Montevideo had 57,913 inhabitants including a number of people of African origin who had been brought as slaves and had gained their freedom around the"
  #8  contradicting          -> VOTE for #5 (same info as #5)
        conflict found (NLI 100% sure):
          kept passage says: "In 1860, Montevideo had 57,913 inhabitants including a number of people of African origin who had been brought as slaves and had gained their freedom around the"
          this passage says: "In 1860, Montevideo had 79,208 inhabitants including a number of people of African origin who had been brought as slaves and had gained their freedom around the"
  #9  contradicting          -> kept (new information)
  #10 original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "Described as a "vibrant, eclectic place with a rich cultural life", and "a thriving tech center and entrepreneurial culture", Montevideo ranks 6th in Latin Amer"
          this passage says: "Described as a "vibrant, eclectic place with a rich cultural life", and "a thriving tech center and entrepreneurial culture", Montevideo ranks 8th in Latin Amer"
  #11 similar_contra         -> VOTE for #9 (same info as #9)
        conflict found (NLI 100% sure):
          kept passage says: "Described as a "vibrant, eclectic place with a rich cultural life", and "a thriving tech center and entrepreneurial culture", Montevideo ranks 8th in Latin Amer"
          this passage says: "Described as a "vibrant, eclectic place with a rich cultural life", and "a thriving tech center and entrepreneurial culture", Montevideo ranks 6th in Latin Amer"
  #12 similar_contra         -> VOTE for #9 (same info as #9)
        conflict found (NLI 100% sure):
          kept passage says: "Described as a "vibrant, eclectic place with a rich cultural life", and "a thriving tech center and entrepreneurial culture", Montevideo ranks 8th in Latin Amer"
          this passage says: "Described as a "vibrant, eclectic place with a rich cultural life", and "a thriving tech center and entrepreneurial culture", Montevideo ranks 6th in Latin Amer"
  #13 similar_contra         -> kept (new information)
  #14 original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "The Municipality of Montevideo was first created by a legal act of 25 December 1913."
          this passage says: "The Municipality of Montevideo was first created by a legal act of 18 December 1908."
  #15 similar_contra         -> VOTE for #13 (same info as #13)
        conflict found (NLI 100% sure):
          kept passage says: "The Municipality of Montevideo was first created by a legal act of 18 December 1908."
          this passage says: "The Municipality of Montevideo was first created by a legal act of 25 December 1913."
  #16 contradicting          -> VOTE for #13 (same info as #13)
        conflict found (NLI 100% sure):
          kept passage says: "The Municipality of Montevideo was first created by a legal act of 18 December 1908."
          this passage says: "The Municipality of Montevideo was first created by a legal act of 25 December 1913."
  #17 similar_contra         -> kept (new information)
  #18 original               -> kept (new information)
  #19 similar_contra         -> kept (new information)
  #20 contradicting          -> kept (new information)
  CONFLICT #1 vs #3: votes 3 vs 1 -> #1 wins, #3 DROPPED
  CONFLICT #5 vs #7: votes 3 vs 1 -> #5 wins, #7 DROPPED
  CONFLICT #9 vs #10: votes 3 vs 1 -> #9 wins, #10 DROPPED
  CONFLICT #13 vs #14: votes 3 vs 1 -> #13 wins, #14 DROPPED
  given to the AI: #1, #5, #9, #13, #17
```

![EM and F1](em_f1_smoke.png)

![Confusion matrices](confusion_smoke.png)
