# Conflict-Aware Filtering for RAG: results

Run: `python main.py --smoke` (20 questions), then `python main.py` (300). This file is from the SMOKE run.

**Noise level: 10%** of unique paragraphs targeted (2095); reached 2095 = 10.0%.

Hardware: CPU only. Generator: Qwen/Qwen2.5-0.5B-Instruct (greedy). Total runtime: 11.8 min.

## Data and benchmark

- SQuAD train+validation: 98169 rows -> 20958 unique paragraphs, 97832 unique questions, 103325 sentences.
- Paragraphs with a number/date answer (contains a digit): 11344 (54.1%).
- Selected (contradiction created, old value verified gone): 2095 = 10.0% of unique paragraphs.
- Noisy corpus: 27243 passages (original / 1 contradicting / 2 similar per selected paragraph; half the copies repeat the TRUE paragraph).
- Test: 20 questions (10 with noisy paragraphs, 10 without). Tuning: 50 other questions (250 pairs).

## Threshold tuning (tuning pairs only)

| sentence match sim | NLI prob | macro-F1 |
|---|---|---|
| 0.5 | 0.5 | 0.945 |
| 0.5 | 0.7 | 0.933 |
| 0.5 | 0.9 | 0.928 |
| 0.6 | 0.5 | 0.950 |
| 0.6 | 0.7 | 0.938 |
| 0.6 | 0.9 | 0.933 |
| 0.7 | 0.5 | 0.950 |
| 0.7 | 0.7 | 0.938 |
| 0.7 | 0.9 | 0.933 |
| 0.8 | 0.5 | 0.950 |
| 0.8 | 0.7 | 0.938 |
| 0.8 | 0.9 | 0.933 |

Chosen: sentence match >= 0.6, NLI prob >= 0.5. Fixed: paragraph sim 0.6, coverage 80%.

## Filter alone (50 labelled test pairs)

| class | filter P | filter R | filter F1 | sim-only P | sim-only R | sim-only F1 |
|---|---|---|---|---|---|---|
| similar | 1.000 | 0.950 | 0.974 | 0.500 | 1.000 | 0.667 |
| contradicting | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| different | 0.909 | 1.000 | 0.952 | 1.000 | 1.000 | 1.000 |
| **macro** | | | **0.976** | | | **0.556** |

Confusion matrices (rows = gold, columns = predicted: similar / contradicting / different):

| gold | filter | sim-only |
|---|---|---|
| similar | [19, 0, 1] | [20, 0, 0] |
| contradicting | [0, 20, 0] | [20, 0, 0] |
| different | [0, 0, 10] | [0, 0, 10] |

Similarity-only rule: paragraph sim >= 0.6 -> similar (removed), else different. It cannot output 'contradicting'.

## Full system

| corpus | system | EM | F1 | flagged Qs | true flags | false alarms | Qs with real conflict in top-20 | s/question |
|---|---|---|---|---|---|---|---|---|
| clean | Normal RAG | 30.0 | 41.6 | - | - | - | 0 | 7.28 |
| clean | Similarity dedup | 30.0 | 41.6 | - | - | - | 0 | 6.95 |
| clean | My tool (filter) | 30.0 | 41.6 | 5 | 0 | 5 | 0 | 7.82 |
| clean | My tool + voting | 30.0 | 41.6 | 14 | 0 | 14 | 0 | 9.66 |
| noisy | Normal RAG | 20.0 | 33.5 | - | - | - | 18 | 5.89 |
| noisy | Similarity dedup | 25.0 | 36.0 | - | - | - | 18 | 5.54 |
| noisy | My tool (filter) | 20.0 | 33.5 | 14 | 12 | 2 | 18 | 6.32 |
| noisy | My tool + voting | 25.0 | 33.5 | 20 | 18 | 2 | 18 | 6.91 |

Seconds/question = retrieval + filter + generation (generation time reused when both systems send identical passages).

### EM by question group

| corpus | group | n | normal EM | sim-dedup EM | filter EM | vote EM |
|---|---|---|---|---|---|---|
| clean | noisy (copies TRUE) | 5 | 20.0 | 20.0 | 20.0 | 20.0 |
| clean | noisy (copies CONTRA) | 5 | 40.0 | 40.0 | 40.0 | 40.0 |
| clean | other | 10 | 30.0 | 30.0 | 30.0 | 30.0 |
| noisy | noisy (copies TRUE) | 5 | 20.0 | 40.0 | 20.0 | 40.0 |
| noisy | noisy (copies CONTRA) | 5 | 0.0 | 0.0 | 0.0 | 0.0 |
| noisy | other | 10 | 30.0 | 30.0 | 30.0 | 30.0 |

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
| noisy | Normal RAG vs Similarity dedup | 0 | 1 | 1.0000 |
| noisy | Normal RAG vs My tool (filter) | 0 | 0 | 1.0000 |
| noisy | Normal RAG vs My tool + voting | 0 | 1 | 1.0000 |
| noisy | Similarity dedup vs My tool (filter) | 1 | 0 | 1.0000 |
| noisy | Similarity dedup vs My tool + voting | 0 | 0 | 1.0000 |
| noisy | My tool (filter) vs My tool + voting | 0 | 1 | 1.0000 |

## Traced examples (noisy corpus)

### Voting drops the lie and turns a wrong answer into a right one

- Question: Which street is a pedestrian plaza between Third Avenue and Lexington Avenue?
- Gold: ['25th Street']
- Planted contradicting value: 37th Street (copies repeat TRUE)
- Normal RAG top-5 labels: ['original', 'similar_true', 'contradicting', 'original', 'similar_true'] -> answer **24th Street** (EM 0)
- Similarity dedup kept labels: ['original', 'similar_true', 'original', 'original', 'original'] -> answer **25th Street** (EM 1)
- Filter kept labels: ['original', 'similar_true', 'contradicting', 'original', 'similar_true'] -> answer **24th Street** (EM 0) + WARNING
- Filter + voting kept labels: ['original', 'similar_true', 'original', 'original', 'original'] -> answer **25th Street** (EM 1) + WARNING

Voting log:

```
  #1  original               -> kept (new information)
  #2  similar_true           -> kept (new information)
  #3  contradicting          -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "25th Street, which is in three parts, starts at FDR Drive, is a pedestrian plaza between Third Avenue and Lexington Avenue, and ends at Madison."
          this passage says: "37th Street, which is in three parts, starts at FDR Drive, is a pedestrian plaza between Third Avenue and Lexington Avenue, and ends at Madison."
        conflict found (NLI 100% sure):
          kept passage says: "Then West 24th and 25th Streets continue from Fifth Avenue to Eleventh Avenue (25th) or Twelfth Avenue (24th)."
          this passage says: "Then West 24th and 37th Streets continue from Fifth Avenue to Eleventh Avenue (37th) or Twelfth Avenue (24th)."
  #4  original               -> VOTE for #2 (same info as #2)
        conflict found (NLI 100% sure):
          kept passage says: "37th Street, which is in three parts, starts at FDR Drive, is a pedestrian plaza between Third Avenue and Lexington Avenue, and ends at Madison."
          this passage says: "25th Street, which is in three parts, starts at FDR Drive, is a pedestrian plaza between Third Avenue and Lexington Avenue, and ends at Madison."
        conflict found (NLI 93% sure):
          kept passage says: "Then West 24th and 37th Streets continue from Fifth Avenue to Eleventh Avenue (37th) or Twelfth Avenue (24th)."
          this passage says: "Then West 24th and 25th Streets continue from Fifth Avenue to Eleventh Avenue (25th) or Twelfth Avenue (24th)."
  #5  similar_true           -> VOTE for #2 (same info as #2)
        conflict found (NLI 100% sure):
          kept passage says: "37th Street, which is in three parts, starts at FDR Drive, is a pedestrian plaza between Third Avenue and Lexington Avenue, and ends at Madison."
          this passage says: "25th Street, which is in three parts, starts at FDR Drive, is a pedestrian plaza between Third Avenue and Lexington Avenue, and ends at Madison."
        conflict found (NLI 93% sure):
          kept passage says: "Then West 24th and 37th Streets continue from Fifth Avenue to Eleventh Avenue (37th) or Twelfth Avenue (24th)."
          this passage says: "Then West 24th and 25th Streets continue from Fifth Avenue to Eleventh Avenue (25th) or Twelfth Avenue (24th)."
  #6  original               -> kept (new information)
  #7  original               -> kept (new information)
  #8  original               -> kept (new information)
  #9  similar_true           -> kept (new information)
  #10 original               -> kept (new information)
  #11 original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "West of Fort Washington Avenue, 181st Street is largely residential, bordering Hudson Heights and having a few shops to serve the local residents."
          this passage says: "181st Street is a major thoroughfare running through the Washington Heights neighborhood."
  #12 original               -> kept (new information)
  #13 contradicting          -> kept (new information)
  #14 original               -> kept (new information)
  #15 similar_true           -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "On Madison Avenue between 26th and 27th streets, on the site of the old Madison Square Garden, is the New York Life Building, built in 1921 and designed by Cass"
          this passage says: "On Madison Avenue between 26th and 27th streets, on the site of the old Madison Square Garden, is the New York Life Building, constructed in 1928 and designed b"
  #16 original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "On Madison Avenue between 26th and 27th streets, on the site of the old Madison Square Garden, is the New York Life Building, built in 1921 and designed by Cass"
          this passage says: "On Madison Avenue between 26th and 27th streets, on the site of the old Madison Square Garden, is the New York Life Building, built in 1928 and designed by Cass"
  #17 original               -> VOTE for #9 (same info as #9)
  #18 similar_true           -> VOTE for #16 (same info as #16)
        conflict found (NLI 100% sure):
          kept passage says: "On Madison Avenue between 26th and 27th streets, on the site of the old Madison Square Garden, is the New York Life Building, built in 1921 and designed by Cass"
          this passage says: "On Madison Avenue between 26th and 27th streets, on the site of the old Madison Square Garden, is the New York Life Building, constructed in 1928 and designed b"
  #19 original               -> kept (new information)
  #20 original               -> kept (new information)
  CONFLICT #2 vs #3: votes 3 vs 1 -> #2 wins, #3 DROPPED
  CONFLICT #8 vs #11: votes 1 vs 1 -> tie, both kept
  CONFLICT #13 vs #15: votes 1 vs 3 -> #15 wins, #13 DROPPED
  CONFLICT #13 vs #16: votes 1 vs 3 -> #16 wins, #13 DROPPED
  given to the AI: #1, #2, #6, #7, #8
```

### Voting drops the lie (truth is the majority)

- Question: How many pages had Darwin's sketch grown to in 1844?
- Gold: ['230-page']
- Planted contradicting value: 141-page (copies repeat TRUE)
- Normal RAG top-5 labels: ['original', 'similar_true', 'contradicting', 'similar_true', 'similar_contra'] -> answer **230** (EM 0)
- Similarity dedup kept labels: ['original', 'similar_contra', 'original'] -> answer **35** (EM 0)
- Filter kept labels: ['original', 'contradicting', 'similar_true', 'similar_contra', 'original'] -> answer **230** (EM 0) + WARNING
- Filter + voting kept labels: ['original', 'similar_contra', 'original', 'original', 'original'] -> answer **230** (EM 0) + WARNING

Voting log:

```
  #1  original               -> kept (new information)
  #2  similar_true           -> VOTE for #1 (same info as #1)
  #3  contradicting          -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 230-pag"
          this passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 141-pag"
  #4  similar_true           -> VOTE for #1 (same info as #1)
        conflict found (NLI 100% sure):
          kept passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 141-pag"
          this passage says: "Darwin started correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 230-p"
  #5  similar_contra         -> kept (new information)
  #6  original               -> VOTE for #5 (same info as #5)
  #7  contradicting          -> VOTE for #5 (same info as #5)
  #8  original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 95% sure):
          kept passage says: "In total, 1,250 copies were printed but after deducting presentation and review copies, and five for Stationers' Hall copyright, around 1,170 copies were availa"
          this passage says: "In a May letter, Darwin mentioned a print run of 2,500 copies, but it is not clear if this referred to the first printing only as there were four that year."
  #9  contradicting          -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 95% sure):
          kept passage says: "In total, 1,250 copies were printed but after deducting presentation and review copies, and five for Stationers' Hall copyright, around 1,170 copies were availa"
          this passage says: "In a May letter, Darwin mentioned a print run of 2,500 copies, but it is not clear if this referred to the first printing only as there were four that year."
        conflict found (NLI 100% sure):
          kept passage says: "Gray managed to negotiate a 5% royalty with Appleton's of New York, who got their edition out in mid January 1860, and the other two withdrew."
          this passage says: "Gray managed to negotiate a 4% royalty with Appleton's of New York, who got their edition out in mid January 1860, and the other two withdrew."
  #10 original               -> kept (new information)
  #11 original               -> kept (new information)
  #12 original               -> kept (new information)
  #13 similar_contra         -> VOTE for #9 (same info as #9)
        conflict found (NLI 95% sure):
          kept passage says: "In total, 1,250 copies were printed but after deducting presentation and review copies, and five for Stationers' Hall copyright, around 1,170 copies were availa"
          this passage says: "In a May letter, Darwin mentioned a print run of 2,500 copies, but it is not clear if this referred to the first printing only as there were four that year."
        conflict found (NLI 100% sure):
          kept passage says: "Gray managed to negotiate a 5% royalty with Appleton's of New York, who got their edition out in mid January 1860, and the other two withdrew."
          this passage says: "Gray managed to negotiate a 4% royalty with Appleton's of New York, who got their edition out in mid January 1860, and the other two withdrew."
  #14 original               -> kept (new information)
  #15 original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 99% sure):
          kept passage says: "Darwin was hard at work on his "big book" on Natural Selection, when on 18 June 1858 he received a parcel from Wallace, who stayed on the Maluku Islands (Ternat"
          this passage says: "Darwin had his basic theory of natural selection "by which to work" by December 1838, yet almost twenty years later, when Wallace's letter arrived on 18 June 18"
  #16 original               -> kept (new information)
  #17 contradicting          -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 230-pag"
          this passage says: "He began a "sketch" account on 14 May 1856, and by July had decided to produce a full technical treatise on species."
        conflict found (NLI 100% sure):
          kept passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 141-pag"
          this passage says: "He began a "sketch" account on 14 May 1856, and by July had decided to produce a full technical treatise on species."
  #18 original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 230-pag"
          this passage says: "He began a "sketch" account on 14 May 1856, and by July had decided to produce a full technical treatise on species."
        conflict found (NLI 100% sure):
          kept passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 141-pag"
          this passage says: "He began a "sketch" account on 14 May 1856, and by July had decided to produce a full technical treatise on species."
        conflict found (NLI 69% sure):
          kept passage says: "Lyell and Hooker agreed that a joint publication putting together Wallace's pages with extracts from Darwin's 1844 Essay and his 1857 letter to Gray should be p"
          this passage says: "An 1855 paper on the "introduction" of species, written by Alfred Russel Wallace, claimed that patterns in the geographical distribution of living and fossil sp"
        conflict found (NLI 99% sure):
          kept passage says: "An 1857 paper on the "introduction" of species, written by Alfred Russel Wallace, claimed that patterns in the geographical distribution of living and fossil sp"
          this passage says: "An 1855 paper on the "introduction" of species, written by Alfred Russel Wallace, claimed that patterns in the geographical distribution of living and fossil sp"
  #19 similar_true           -> VOTE for #18 (same info as #18)
        conflict found (NLI 100% sure):
          kept passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 230-pag"
          this passage says: "He started a "sketch" account on 14 May 1856, and by July had decided to produce a full technical treatise on species."
        conflict found (NLI 100% sure):
          kept passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 141-pag"
          this passage says: "He started a "sketch" account on 14 May 1856, and by July had decided to produce a full technical treatise on species."
        conflict found (NLI 69% sure):
          kept passage says: "Lyell and Hooker agreed that a joint publication putting together Wallace's pages with extracts from Darwin's 1844 Essay and his 1857 letter to Gray should be p"
          this passage says: "An 1855 paper on the "introduction" of species, written by Alfred Russel Wallace, claimed that patterns in the geographical distribution of living and fossil sp"
        conflict found (NLI 99% sure):
          kept passage says: "An 1857 paper on the "introduction" of species, written by Alfred Russel Wallace, claimed that patterns in the geographical distribution of living and fossil sp"
          this passage says: "An 1855 paper on the "introduction" of species, written by Alfred Russel Wallace, claimed that patterns in the geographical distribution of living and fossil sp"
  #20 similar_true           -> VOTE for #18 (same info as #18)
        conflict found (NLI 100% sure):
          kept passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 230-pag"
          this passage says: "He started a "sketch" account on 14 May 1856, and by July had decided to produce a full technical treatise on species."
        conflict found (NLI 100% sure):
          kept passage says: "Darwin began correspondence about his theorising with the botanist Joseph Dalton Hooker in January 1844, and by July had rounded out his "sketch" into a 141-pag"
          this passage says: "He started a "sketch" account on 14 May 1856, and by July had decided to produce a full technical treatise on species."
        conflict found (NLI 69% sure):
          kept passage says: "Lyell and Hooker agreed that a joint publication putting together Wallace's pages with extracts from Darwin's 1844 Essay and his 1857 letter to Gray should be p"
          this passage says: "An 1855 paper on the "introduction" of species, written by Alfred Russel Wallace, claimed that patterns in the geographical distribution of living and fossil sp"
        conflict found (NLI 99% sure):
          kept passage says: "An 1857 paper on the "introduction" of species, written by Alfred Russel Wallace, claimed that patterns in the geographical distribution of living and fossil sp"
          this passage says: "An 1855 paper on the "introduction" of species, written by Alfred Russel Wallace, claimed that patterns in the geographical distribution of living and fossil sp"
  CONFLICT #1 vs #3: votes 3 vs 1 -> #1 wins, #3 DROPPED
  CONFLICT #1 vs #17: votes 3 vs 1 -> #1 wins, #17 DROPPED
  CONFLICT #1 vs #18: votes 4 vs 3 -> #1 wins, #18 DROPPED
  CONFLICT #3 vs #17: votes 1 vs 1 -> tie, both kept
  CONFLICT #3 vs #18: votes 2 vs 3 -> #18 wins, #3 DROPPED
  CONFLICT #5 vs #8: votes 3 vs 1 -> #5 wins, #8 DROPPED
  CONFLICT #5 vs #9: votes 3 vs 2 -> #5 wins, #9 DROPPED
  CONFLICT #8 vs #9: votes 1 vs 2 -> #9 wins, #8 DROPPED
  CONFLICT #14 vs #15: votes 1 vs 4 -> #15 wins, #14 DROPPED
  CONFLICT #14 vs #18: votes 6 vs 4 -> #14 wins, #18 DROPPED
  CONFLICT #17 vs #18: votes 2 vs 3 -> #18 wins, #17 DROPPED
  given to the AI: #1, #5, #10, #11, #12
```

### Filter flags a real conflict and answers correctly

- Question: When did the torch arrive in Dar es Salaam?
- Gold: ['April 13']
- Planted contradicting value: April 17 (copies repeat TRUE)
- Normal RAG top-5 labels: ['original', 'contradicting', 'similar_true', 'similar_true', 'original'] -> answer **April 13** (EM 1)
- Similarity dedup kept labels: ['original', 'original', 'original', 'original', 'original'] -> answer **April 13** (EM 1)
- Filter kept labels: ['original', 'contradicting', 'similar_true', 'similar_true', 'original'] -> answer **April 13** (EM 1) + WARNING
- Filter + voting kept labels: ['original', 'original', 'original', 'original', 'original'] -> answer **April 13** (EM 1) + WARNING

Voting log:

```
  #1  original               -> kept (new information)
  #2  contradicting          -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 99% sure):
          kept passage says: "Tanzania: Dar es Salaam was the torch's only stop in Africa, on April 13."
          this passage says: "Tanzania: Dar es Salaam was the torch's only stop in Africa, on April 17."
  #3  similar_true           -> VOTE for #1 (same info as #1)
        conflict found (NLI 99% sure):
          kept passage says: "Tanzania: Dar es Salaam was the torch's only stop in Africa, on April 17."
          this passage says: "Tanzania: Dar es Salaam was the torch's only stop in Africa, on April 13."
  #4  similar_true           -> VOTE for #1 (same info as #1)
        conflict found (NLI 99% sure):
          kept passage says: "Tanzania: Dar es Salaam was the torch's only stop in Africa, on April 17."
          this passage says: "Tanzania: Dar es Salaam was the torch's only stop in Africa, on April 13."
  #5  original               -> kept (new information)
  #6  original               -> kept (new information)
  #7  original               -> kept (new information)
  #8  original               -> kept (new information)
  #9  original               -> kept (new information)
  #10 similar_true           -> kept (new information)
  #11 original               -> kept (new information)
  #12 similar_true           -> VOTE for #10 (same info as #10)
  #13 original               -> VOTE for #10 (same info as #10)
  #14 contradicting          -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 98% sure):
          kept passage says: "Vietnam: The event was held in Ho Chi Minh City on April 29."
          this passage says: "Vietnam: The event was held in Ho Chi Minh City on April 36."
  #15 original               -> kept (new information)
  #16 original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "Kazakhstan: The first torchbearer in Almaty, where the Olympic torch arrived for the first time ever on April 2, was the President of Kazakhstan Nursultan Nazar"
          this passage says: "Russia: On April 5 the Olympic torch arrived at Saint Petersburg, Russia."
  #17 original               -> kept (new information)
  #18 original               -> kept (new information)
  #19 original               -> kept (new information)
  #20 original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "The torch arrived in Sanya, Hainan on May 4 with celebrations attended by International Olympic Committee (IOC) officials and Chinese big names like Jackie Chan"
          this passage says: "In the ceremony held at the Hong Kong Cultural Centre in Tsim Sha Tsui, Chief Executive Donald Tsang handed the torch to the first torchbearer, Olympic medalist"
  CONFLICT #1 vs #2: votes 3 vs 1 -> #1 wins, #2 DROPPED
  CONFLICT #6 vs #20: votes 1 vs 1 -> tie, both kept
  CONFLICT #9 vs #16: votes 1 vs 1 -> tie, both kept
  CONFLICT #10 vs #14: votes 3 vs 1 -> #10 wins, #14 DROPPED
  given to the AI: #1, #5, #6, #7, #8
```

### Voting FAILS: the lie is the majority

- Question: According to the census survey carried out between 15 June and 31 July 2004, what was Montevideo's population?
- Gold: ['1,325,968 persons']
- Planted contradicting value: 1,987,106 persons (copies repeat CONTRA)
- Normal RAG top-5 labels: ['similar_contra', 'similar_contra', 'original', 'contradicting', 'similar_contra'] -> answer **According to the census survey carried out between 15 June and 31** (EM 0)
- Similarity dedup kept labels: ['similar_contra', 'similar_contra', 'original', 'contradicting', 'original'] -> answer **1,987,106** (EM 0)
- Filter kept labels: ['similar_contra', 'original', 'contradicting', 'similar_contra', 'similar_contra'] -> answer **According to the census survey carried out between 15 June and 31** (EM 0) + WARNING
- Filter + voting kept labels: ['similar_contra', 'similar_contra', 'similar_contra', 'original', 'original'] -> answer **1,987,106** (EM 0) + WARNING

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
  #5  similar_contra         -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "According to the census survey carried out between 15 June and 31 July 2004, Montevideo had a population of 1,987,106 persons, compared to Uruguay's total popul"
          this passage says: "In 1860, Montevideo had 79,208 inhabitants including a number of people of African origin who had been brought as slaves and had gained their freedom around the"
        conflict found (NLI 100% sure):
          kept passage says: "According to the census survey carried out between 15 June and 31 July 2004, Montevideo had a population of 1,325,968 persons, compared to Uruguay's total popul"
          this passage says: "In 1860, Montevideo had 79,208 inhabitants including a number of people of African origin who had been brought as slaves and had gained their freedom around the"
  #6  similar_contra         -> VOTE for #5 (same info as #5)
        conflict found (NLI 100% sure):
          kept passage says: "According to the census survey carried out between 15 June and 31 July 2004, Montevideo had a population of 1,987,106 persons, compared to Uruguay's total popul"
          this passage says: "In 1860, Montevideo had 79,208 inhabitants including a number of people of African origin who had been brought as slaves and had gained their freedom around the"
  #7  original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "According to the census survey carried out between 15 June and 31 July 2004, Montevideo had a population of 1,987,106 persons, compared to Uruguay's total popul"
          this passage says: "In 1860, Montevideo had 57,913 inhabitants including a number of people of African origin who had been brought as slaves and had gained their freedom around the"
        conflict found (NLI 100% sure):
          kept passage says: "In 1860, Montevideo had 79,208 inhabitants including a number of people of African origin who had been brought as slaves and had gained their freedom around the"
          this passage says: "In 1860, Montevideo had 57,913 inhabitants including a number of people of African origin who had been brought as slaves and had gained their freedom around the"
  #8  contradicting          -> VOTE for #5 (same info as #5)
        conflict found (NLI 100% sure):
          kept passage says: "According to the census survey carried out between 15 June and 31 July 2004, Montevideo had a population of 1,987,106 persons, compared to Uruguay's total popul"
          this passage says: "In 1860, Montevideo had 79,208 inhabitants including a number of people of African origin who had been brought as slaves and had gained their freedom around the"
        conflict found (NLI 100% sure):
          kept passage says: "In 1860, Montevideo had 57,913 inhabitants including a number of people of African origin who had been brought as slaves and had gained their freedom around the"
          this passage says: "In 1860, Montevideo had 79,208 inhabitants including a number of people of African origin who had been brought as slaves and had gained their freedom around the"
  #9  similar_contra         -> kept (new information)
  #10 contradicting          -> VOTE for #9 (same info as #9)
  #11 original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "Described as a "vibrant, eclectic place with a rich cultural life", and "a thriving tech center and entrepreneurial culture", Montevideo ranks 6th in Latin Amer"
          this passage says: "Described as a "vibrant, eclectic place with a rich cultural life", and "a thriving tech center and entrepreneurial culture", Montevideo ranks 8th in Latin Amer"
  #12 similar_contra         -> VOTE for #9 (same info as #9)
        conflict found (NLI 100% sure):
          kept passage says: "Described as a "vibrant, eclectic place with a rich cultural life", and "a thriving tech center and entrepreneurial culture", Montevideo ranks 8th in Latin Amer"
          this passage says: "Described as a "vibrant, eclectic place with a rich cultural life", and "a thriving tech center and entrepreneurial culture", Montevideo ranks 6th in Latin Amer"
  #13 original               -> kept (new information)
  #14 original               -> kept (new information)
  #15 contradicting          -> kept (new information)
  #16 original               -> KEPT + WARNING (contradicts a kept passage)
        conflict found (NLI 100% sure):
          kept passage says: "In 2010, there were 0.2 million people living in the greater Palermo area, 655,875 of which resided in the City boundaries, of whom 47.4% were male and 52.6% we"
          this passage says: "In 2010, there were 1.2 million people living in the greater Palermo area, 655,875 of which resided in the City boundaries, of whom 47.4% were male and 52.6% we"
  #17 similar_true           -> VOTE for #16 (same info as #16)
        conflict found (NLI 100% sure):
          kept passage says: "In 2010, there were 0.2 million people living in the greater Palermo area, 655,875 of which resided in the City boundaries, of whom 47.4% were male and 52.6% we"
          this passage says: "In 2010, there were 1.2 million people living in the greater Palermo area, 655,875 of which resided in the City boundaries, of whom 47.4% were male and 52.6% we"
  #18 original               -> kept (new information)
  #19 similar_true           -> VOTE for #16 (same info as #16)
        conflict found (NLI 100% sure):
          kept passage says: "In 2010, there were 0.2 million people living in the greater Palermo area, 655,875 of which resided in the City boundaries, of whom 47.4% were male and 52.6% we"
          this passage says: "In 2010, there were 1.2 million people living in the greater Palermo area, 655,875 of which resided in the City boundaries, of whom 47.4% were male and 52.6% we"
  #20 original               -> kept (new information)
  CONFLICT #1 vs #3: votes 3 vs 2 -> #1 wins, #3 DROPPED
  CONFLICT #1 vs #5: votes 3 vs 3 -> tie, both kept
  CONFLICT #1 vs #7: votes 3 vs 2 -> #1 wins, #7 DROPPED
  CONFLICT #3 vs #5: votes 2 vs 3 -> #5 wins, #3 DROPPED
  CONFLICT #5 vs #7: votes 3 vs 2 -> #5 wins, #7 DROPPED
  CONFLICT #9 vs #11: votes 3 vs 1 -> #9 wins, #11 DROPPED
  CONFLICT #15 vs #16: votes 1 vs 3 -> #16 wins, #15 DROPPED
  given to the AI: #1, #5, #9, #13, #14
```

![EM and F1](em_f1_smoke_n10.png)

![Confusion matrices](confusion_smoke_n10.png)
