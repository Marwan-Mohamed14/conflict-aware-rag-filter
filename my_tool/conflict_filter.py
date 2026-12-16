"""My method: RAG + conflict-aware filter (MiniLM sentence matching + DeBERTa NLI).
Goes through the top 20 in rank order until 5 passages are kept:
  - paragraph similarity < 0.6 to every kept passage        -> keep
  - else match each new sentence to its closest kept sentence and run NLI on the pairs:
      any contradiction                                     -> keep both + warning
      >= 80% of sentences identical or entailed             -> remove (duplicate)
      otherwise                                             -> keep
filter_vote() adds VOTING on top: removed copies count as votes, and in a conflict the side
with more votes wins (the other side is dropped before the LLM sees it)."""
import os, json
from sentence_transformers import CrossEncoder
from normal_rag.rag import split_sents, embed, KEEP

PARA_SIM, COVER = 0.6, 0.8
# thresholds: the values main.py tuned last (data/tuned_params.json), else the smoke-run choice.
# main.py itself always passes its own freshly tuned P.
P = {"match": 0.7, "nli": 0.5}
_TUNED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "tuned_params.json")
if os.path.exists(_TUNED):
    with open(_TUNED, encoding="utf-8") as f: P = json.load(f)

nli = CrossEncoder("cross-encoder/nli-deberta-v3-base", device="cpu")
lab = {v.lower(): int(k) for k, v in nli.model.config.id2label.items()}   # label order from config
C_ID, E_ID = lab["contradiction"], lab["entailment"]
_sent_cache, _nli_cache = {}, {}


def sents(text):
    """Sentences of a passage and their MiniLM vectors (cached)."""
    if text not in _sent_cache:
        s = split_sents(text)
        _sent_cache[text] = (s, embed(s))
    return _sent_cache[text]


def nli_probs(pairs):
    """(premise, hypothesis) pairs -> (p_contradiction, p_entailment), cached."""
    todo = [p for p in dict.fromkeys(pairs) if p not in _nli_cache]
    if todo:
        pr = nli.predict(todo, apply_softmax=True, batch_size=32)
        for i in range(len(todo)):
            _nli_cache[todo[i]] = (float(pr[i][C_ID]), float(pr[i][E_ID]))
    return [_nli_cache[p] for p in pairs]


def judge(kept_text, new_text, sim, P=P, log=None):
    """Compare a new passage with one kept passage (sim = their paragraph cosine).
    Returns 'different' | 'similar' | 'contradicting'."""
    if sim < PARA_SIM:
        return "different"
    sa, ea = sents(kept_text)
    sb, eb = sents(new_text)
    S = eb @ ea.T
    covered, pairs = 0, []
    for i in range(len(sb)):
        j = int(S[i].argmax())                       # closest sentence in the kept passage
        if sb[i].lower() == sa[j].lower():
            covered += 1                             # identical sentence
        elif S[i, j] >= P["match"]:
            pairs.append((sa[j], sb[i]))             # close enough -> check with NLI
    probs = nli_probs(pairs)
    contra = False
    for i in range(len(pairs)):
        pc, pe = probs[i]
        if pc >= P["nli"]:
            contra = True
            if log is not None:
                log.append(f"        conflict found (NLI {pc:.0%} sure):\n"
                           f"          kept passage says: \"{pairs[i][0][:160]}\"\n"
                           f"          this passage says: \"{pairs[i][1][:160]}\"")
        elif pe >= P["nli"]:
            covered += 1
    if contra:
        return "contradicting"
    return "similar" if covered >= COVER * len(sb) else "different"


def filter_rag(cands, P=P):
    """cands: list of (pid, text, vector, tag) in rank order (tag is only for the log).
    Returns kept pids, warnings [(kept_pid, new_pid)], log lines."""
    kept, warns, log = [], [], []
    for r in range(len(cands)):
        if len(kept) == KEEP:
            break
        pid, text, vec, tag = cands[r]
        verdicts, why = [], []                       # why = conflict details, printed under the decision
        for k in kept:
            verdicts.append((judge(cands[k][1], text, float(cands[k][2] @ vec), P, why), k))
        if any(v == "contradicting" for v, _ in verdicts):
            for v, k in verdicts:
                if v == "contradicting":
                    warns.append((cands[k][0], pid))
            kept.append(r); dec = "KEPT + WARNING (contradicts a kept passage)"
        elif any(v == "similar" for v, _ in verdicts):
            dec = "REMOVED (says the same as a kept passage)"
        else:
            kept.append(r); dec = "kept (new information)"
        log.append(f"  #{r+1:<2d} {tag:22s} -> {dec}")
        log.extend(dict.fromkeys(why))               # same conflict listed once
    return [cands[k][0] for k in kept], warns, log


def filter_vote(cands, P=P, details=None, k=KEEP):
    """My method + VOTING. The passages vote, no person and no LLM:
      1. Go through ALL top-20 passages in rank order (no stop at 5).
         - says the same as a kept passage   -> not kept, but counts as 1 VOTE for that passage
         - contradicts a kept passage only   -> kept as a new side of the conflict
         - otherwise                         -> kept (new information)
         A copy that agrees with one passage and contradicts another votes for the one it agrees with.
      2. For every conflicting pair A vs B: A's side = A + every kept passage that also contradicts B
         (and the same for B). The side with MORE votes wins, the losing passage is dropped.
         Tie -> both kept (cannot decide). The warning is always reported.
      3. The first k kept passages (rank order, k = 5 by default) go to the LLM.
    Returns kept pids, warnings [(pid, pid)], log lines.
    details (optional dict) is filled with the same decisions in a structured form (used by the UI)."""
    steps, verdicts = [], []
    heads, votes, conflicts, log = [], {}, set(), []     # heads = indexes into cands
    for r in range(len(cands)):
        pid, text, vec, tag = cands[r]
        sim_to, con_to, why = [], [], []
        for h in heads:
            v = judge(cands[h][1], text, float(cands[h][2] @ vec), P, why)
            if v == "similar": sim_to.append(h)
            elif v == "contradicting": con_to.append(h)
        if sim_to:
            h = sim_to[0]                                # vote for the passage it repeats
            votes[h] += 1
            for c in con_to:
                if c != h: conflicts.add((min(h, c), max(h, c)))
            dec = f"VOTE for #{h+1} (same info as #{h+1})"
            steps.append({"rank": r + 1, "status": "vote", "vote_for": h + 1, "contradicts": [c + 1 for c in con_to], "why": list(dict.fromkeys(why))})
        else:
            heads.append(r); votes[r] = 1
            for c in con_to: conflicts.add((c, r))
            dec = "KEPT + WARNING (contradicts a kept passage)" if con_to else "kept (new information)"
            steps.append({"rank": r + 1, "status": "conflict" if con_to else "kept", "contradicts": [c + 1 for c in con_to], "why": list(dict.fromkeys(why))})
        log.append(f"  #{r+1:<2d} {tag:22s} -> {dec}")
        log.extend(dict.fromkeys(why))
    enemies = {h: set() for h in heads}
    for a, b in conflicts:
        enemies[a].add(b); enemies[b].add(a)

    def side_votes(x, y):
        """Votes for x's side against y: x plus every kept passage that also contradicts y (but not x)."""
        return sum(votes[h] for h in heads if h == x or (y in enemies[h] and x not in enemies[h]))

    dropped = set()
    for a, b in sorted(conflicts):
        va, vb = side_votes(a, b), side_votes(b, a)
        if va != vb:
            win, lose = (a, b) if va > vb else (b, a)
            dropped.add(lose)
            log.append(f"  CONFLICT #{a+1} vs #{b+1}: votes {va} vs {vb} -> #{win+1} wins, #{lose+1} DROPPED")
            verdicts.append({"a": a + 1, "b": b + 1, "va": va, "vb": vb, "winner": win + 1, "loser": lose + 1})
        else:
            log.append(f"  CONFLICT #{a+1} vs #{b+1}: votes {va} vs {vb} -> tie, both kept")
            verdicts.append({"a": a + 1, "b": b + 1, "va": va, "vb": vb, "winner": None, "loser": None})
    kept = [h for h in heads if h not in dropped][:k]
    log.append("  given to the AI: " + ", ".join(f"#{h+1}" for h in kept))
    warns = [(cands[a][0], cands[b][0]) for a, b in sorted(conflicts)]
    if details is not None:
        details.update(steps=steps, verdicts=verdicts, votes={h + 1: votes[h] for h in heads},
                       dropped=sorted(d + 1 for d in dropped), given=[h + 1 for h in kept])
    return [cands[h][0] for h in kept], warns, log
