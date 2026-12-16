"""Conflict-Aware Filtering for RAG: the experiment (data, noisy benchmark, evaluation).
The systems live in normal_rag/rag.py (baseline) and my_tool/conflict_filter.py (my MiniLM + NLI filter, and the filter + voting).
Run:  python main.py --smoke   (20 test questions)   then   python main.py   (300 test questions)
      --noise X  share of unique paragraphs that get a planted contradiction + 2 copies (default 0.4).
                 Other levels add a suffix to every output/cache file, e.g. results/results_smoke_n10.md."""
import sys, re, json, os, time, random, string
import numpy as np, torch
from datasets import load_dataset
from scipy.stats import binomtest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from normal_rag.rag import LLM_NAME, split_sents, embed, build_index, retrieve, normal_rag, sim_dedup, generate
from my_tool.conflict_filter import judge, filter_rag, filter_vote, PARA_SIM

SMOKE = "--smoke" in sys.argv
NOISE = float(sys.argv[sys.argv.index("--noise") + 1]) if "--noise" in sys.argv else 0.4
if not 0 < NOISE < 1: sys.exit("--noise must be between 0 and 1, e.g. 0.1")
NS = "" if NOISE == 0.4 else f"_n{round(NOISE * 100)}"   # 0.4 keeps the original file names
os.makedirs("data", exist_ok=True); os.makedirs("results", exist_ok=True)
OUT = ("_smoke" if SMOKE else "") + NS           # smoke run never overwrites the full results
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
T_START = time.time()
print("Device:", "GPU" if torch.cuda.is_available() else "CPU", "| smoke" if SMOKE else "| full run", f"| noise {NOISE:.0%}")

# ---------------------------------------------------------------- 1. DATA
def clean(t): return re.sub(r"\s+", " ", t).strip()

ds = load_dataset("rajpurkar/squad")
paras, para_id, questions, seen_q, n_rows = [], {}, [], set(), 0
for split in ["train", "validation"]:
    d = ds[split].to_dict()
    n_rows += len(d["id"])
    for i in range(len(d["id"])):
        c, q = clean(d["context"][i]), clean(d["question"][i])
        if c not in para_id:                       # duplicate paragraphs -> one id
            para_id[c] = len(paras)
            paras.append({"title": d["title"][i], "text": c})
        if q.lower() in seen_q:                    # duplicate questions -> dropped
            continue
        seen_q.add(q.lower())
        answers = list(dict.fromkeys(clean(a) for a in d["answers"][i]["text"]))
        questions.append({"q": q, "pid": para_id[c], "answers": answers})
n_sents = 0
for p in paras: n_sents += len(split_sents(p["text"]))
print(f"{n_rows} rows -> {len(paras)} unique paragraphs ({n_sents} sentences), {len(questions)} unique questions")

# ---------------------------------------------------------------- 2. NOISY BENCHMARK
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
def num_pat(t): return r"(?<!\d)(?<!\d[.,])" + re.escape(t) + r"(?![\d]|[.,]\d)"

def change_number(tok, rng):
    """Return a different value for a number/year token, same format."""
    dec = len(tok.split(".")[1]) if "." in tok else 0
    v = float(tok.replace(",", ""))
    if dec == 0 and len(tok) == 4 and 1000 <= v <= 2100:      # looks like a year
        new = v + rng.choice([-1, 1]) * rng.randint(1, 12)
    else:
        new = v + rng.choice([-1, 1]) * max(1, round(v * rng.uniform(0.2, 0.5), dec))
        if new <= 0: new = v + max(1, round(v * 0.3, dec))
    return f"{new:,.{dec}f}" if "," in tok else f"{new:.{dec}f}"

def make_contra(text, answer, rng):
    """Change every number of the answer everywhere in the paragraph; None if the old value survives."""
    toks = list(dict.fromkeys(m.rstrip(",") for m in NUM.findall(answer)))
    new_text, new_ans = text, answer
    for t in toks:
        n = change_number(t, rng)
        new_text = re.sub(num_pat(t), n, new_text)
        new_ans = re.sub(num_pat(t), n, new_ans)
    if answer in new_text or new_ans not in new_text: return None
    for t in toks:
        if re.search(num_pat(t), new_text): return None
    return new_text, new_ans

SYN = [(" also ", " additionally "), (" However, ", " Nevertheless, "), (" many ", " numerous "),
       (" began ", " started "), (" approximately ", " roughly "), (" used ", " utilized "),
       (" known as ", " called "), (" because ", " since "), (" although ", " though "),
       (" important ", " significant "), (" built ", " constructed "), (" often ", " frequently "),
       (" large ", " big "), (" several ", " a number of ")]
def reword(t):
    for a, b in SYN: t = t.replace(a, b)
    return t

def near_copy(text, ans, mode, rng):
    """Similar copy, no new facts: drop a non-answer sentence or reorder, then reword."""
    s = split_sents(text)
    other = [i for i in range(len(s)) if ans not in s[i]]
    if mode == "drop" and len(s) > 1 and other: s.pop(rng.choice(other))
    if mode == "reorder": s = s[::-1] if len(s) == 2 else s[:1] + s[1:][::-1]
    return reword(" ".join(s))

rng = random.Random(SEED)
qual = {}                                        # paragraph -> first question with a number/date answer
for i in range(len(questions)):
    if NUM.search(questions[i]["answers"][0]) and questions[i]["pid"] not in qual: qual[questions[i]["pid"]] = i
cands = sorted(qual); rng.shuffle(cands)
target = int(NOISE * len(paras))
selected = {}
for pid in cands:
    if len(selected) >= target: break
    qi = qual[pid]
    r = make_contra(paras[pid]["text"], questions[qi]["answers"][0], rng)
    if r is not None: selected[pid] = {"qi": qi, "contra": r[0], "new_ans": r[1]}
pct_sel = 100 * len(selected) / len(paras)
print(f"Qualifying paragraphs: {len(cands)} ({100*len(cands)/len(paras):.1f}%), selected {len(selected)} ({pct_sel:.1f}%)")
print(f"Noise level: target {NOISE:.0%} ({target} paragraphs), reached {pct_sel:.1f}%"
      + ("" if len(selected) >= target else " (fewer paragraphs succeeded than the target: all of them are used)"))

corpus = [{"id": i, "text": paras[i]["text"], "title": paras[i]["title"], "src": i, "label": "original"} for i in range(len(paras))]
def add(text, pid, label):
    corpus.append({"id": len(corpus), "text": text, "title": paras[pid]["title"], "src": pid, "label": label})
    return len(corpus) - 1
k = 0
for pid in selected:
    s = selected[pid]
    s["half"] = "true" if k % 2 == 0 else "contra"      # half copy the TRUE, half the CONTRADICTING paragraph
    s["c"] = add(s["contra"], pid, "contradicting")
    base, a = (paras[pid]["text"], questions[s["qi"]]["answers"][0]) if s["half"] == "true" else (s["contra"], s["new_ans"])
    s["copies"] = [add(near_copy(base, a, m, rng), pid, "similar_" + s["half"]) for m in ["drop", "reorder"]]
    k += 1
by_title = {}
for i in range(len(paras)): by_title.setdefault(paras[i]["title"], []).append(i)

with open(f"data/clean_corpus{NS}.jsonl", "w", encoding="utf-8") as f:
    for i in range(len(paras)): f.write(json.dumps(corpus[i]) + "\n")
with open(f"data/noisy_corpus{NS}.jsonl", "w", encoding="utf-8") as f:
    for c in corpus: f.write(json.dumps(c) + "\n")
print(f"Saved data/clean_corpus{NS}.jsonl ({len(paras)}) and data/noisy_corpus{NS}.jsonl ({len(corpus)})")

def ans_sent(text, a):                           # sentence containing the answer (short sample)
    for s in split_sents(text):
        if a in s: return s[:160]
    return text[:160]
print("\n=== 5 examples of each type ===")
ex = list(selected)[:5]
for pid in ex:
    s = selected[pid]; a = questions[s["qi"]]["answers"][0]
    print(f"\nQ: {questions[s['qi']]['q']}  | gold: {a} -> contra: {s['new_ans']}")
    print("  ORIGINAL     :", ans_sent(paras[pid]["text"], a))
    print("  CONTRADICTING:", ans_sent(s["contra"], s["new_ans"]))
for pid in ex:
    s = selected[pid]
    print(f"\nSIMILAR (copies {s['half'].upper()}), {len(split_sents(corpus[pid]['text']))} -> {len(split_sents(corpus[s['copies'][0]]['text']))} sentences")
    print("  base:", (paras[pid]["text"] if s["half"] == "true" else s["contra"])[:140])
    print("  copy:", corpus[s["copies"][1]]["text"][:140])
for pid in ex:
    sib = [p for p in by_title[paras[pid]["title"]] if p != pid]
    print(f"\nDIFFERENT ({paras[pid]['title']}):\n  A: {paras[pid]['text'][:110]}\n  B: {paras[sib[0]]['text'][:110]}")

# ---------------------------------------------------------------- 3. SYSTEMS
# ---- passage vectors (cached in emb_noisy{NS}.npy; the clean corpus is the first rows)
EMB = f"data/emb_noisy{NS}.npy"
if os.path.exists(EMB) and np.load(EMB).shape[0] == len(corpus):
    E = np.load(EMB)
else:
    t = time.time()
    E = embed([c["text"] for c in corpus], progress=True)
    np.save(EMB, E)
    print(f"Embedded corpus in {time.time()-t:.0f}s")
clean_ids, noisy_ids = np.arange(len(paras)), np.arange(len(corpus))
indexes = {"clean": (build_index(E[clean_ids]), clean_ids), "noisy": (build_index(E[noisy_ids]), noisy_ids)}

def J(a, b, P):
    """Filter verdict for kept passage a vs new passage b (corpus ids)."""
    return judge(corpus[a]["text"], corpus[b]["text"], float(E[a] @ E[b]), P)

# ---------------------------------------------------------------- 4a. QUESTION SPLITS + FILTER-ALONE EVAL
n_half = 10 if SMOKE else 150
noisy_q = [selected[pid]["qi"] for pid in selected]
other_q = [i for i in range(len(questions)) if questions[i]["pid"] not in selected]
rng.shuffle(other_q)
test = noisy_q[:n_half] + other_q[:n_half]
tune = noisy_q[n_half:n_half + 50]               # only used to tune thresholds

def make_pairs(qis):
    out = []
    for qi in qis:
        pid = questions[qi]["pid"]; s = selected[pid]
        base, other = (pid, s["c"]) if s["half"] == "true" else (s["c"], pid)
        out.append((pid, s["c"], "contradicting"))
        for c in s["copies"]: out.append((base, c, "similar"))
        out.append((other, s["copies"][0], "contradicting"))
        sib = [p for p in by_title[paras[pid]["title"]] if p != pid]
        if sib: out.append((pid, rng.choice(sib), "different"))
    return out

CLS = ["similar", "contradicting", "different"]
def metrics(gold, pred):
    cm = np.zeros((3, 3), int)
    for i in range(len(gold)): cm[CLS.index(gold[i]), CLS.index(pred[i])] += 1
    rows, f1s = [], []
    for k in range(3):
        p = cm[k, k] / max(1, cm[:, k].sum()); r = cm[k, k] / max(1, cm[k].sum())
        f = 2 * p * r / max(1e-9, p + r)
        rows.append((CLS[k], p, r, f)); f1s.append(f)
    return cm, rows, float(np.mean(f1s))

t = time.time()
tune_pairs = make_pairs(tune)
grid = []
for m in [0.5, 0.6, 0.7, 0.8]:
    for n in [0.5, 0.7, 0.9]:
        P = {"match": m, "nli": n}
        pred = [J(a, b, P) for a, b, _ in tune_pairs]
        grid.append((m, n, metrics([g for _, _, g in tune_pairs], pred)[2]))
best = max(grid, key=lambda x: x[2])
P = {"match": best[0], "nli": best[1]}
print(f"Tuned on {len(tune_pairs)} pairs ({time.time()-t:.0f}s): sentence match >= {P['match']}, NLI prob >= {P['nli']} (macro-F1 {best[2]:.3f})")
with open(f"data/tuned_params{NS}.json", "w", encoding="utf-8") as f: json.dump(P, f)   # loaded by my_tool/conflict_filter.py

test_pairs = make_pairs(test[:n_half])
gold = [g for _, _, g in test_pairs]
pred_f = [J(a, b, P) for a, b, _ in test_pairs]
pred_s = ["similar" if float(E[a] @ E[b]) >= PARA_SIM else "different" for a, b, _ in test_pairs]
cm_f, rows_f, mf_f = metrics(gold, pred_f)
cm_s, rows_s, mf_s = metrics(gold, pred_s)
print(f"Filter-alone macro-F1: filter {mf_f:.3f} | similarity-only {mf_s:.3f} ({len(test_pairs)} pairs)")

# ---------------------------------------------------------------- 4b. FULL SYSTEM
def side(p): return "T" if corpus[p]["label"] in ("original", "similar_true") else "F"
def real_conflict(a, b): return corpus[a]["src"] == corpus[b]["src"] and side(a) != side(b)

def run(qi, cname, system):
    """One question through one system on one corpus."""
    t0 = time.time()
    idx, ids = indexes[cname]
    top = retrieve(idx, ids, questions[qi]["q"])
    cands = [(p, corpus[p]["text"], E[p], corpus[p]["label"]) for p in top]
    if system == "normal":
        kept, warns, log = normal_rag(top), [], []
    elif system == "simdedup":
        kept, warns, log = sim_dedup(cands)
    elif system == "filter":
        kept, warns, log = filter_rag(cands, P)
    else:
        kept, warns, log = filter_vote(cands, P)
    t_ret = time.time() - t0
    ans, t_gen = generate(questions[qi]["q"], [corpus[p]["text"] for p in kept])
    has_conf = any(real_conflict(top[i], top[j]) for i in range(len(top)) for j in range(i + 1, len(top)))
    pid = questions[qi]["pid"]                       # which side of the question's own paragraph reached the LLM
    truth_in = any(corpus[p]["src"] == pid and side(p) == "T" for p in kept)
    lie_in = any(corpus[p]["src"] == pid and side(p) == "F" for p in kept)
    return {"qi": qi, "top": top, "kept": kept, "ans": ans, "warns": warns, "log": log, "sec": t_ret + t_gen,
            "flag": len(warns) > 0, "true_flag": any(real_conflict(a, b) for a, b in warns), "conf_top20": has_conf,
            "ctx": "both" if truth_in and lie_in else "truth only" if truth_in else "lie only" if lie_in else "neither"}

def norm(s):
    s = "".join(ch for ch in s.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())
def f1(pred, g):
    p, g = norm(pred).split(), norm(g).split()
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    if common == 0: return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)

SYSTEMS = ["normal", "simdedup", "filter", "vote"]
SYS_NAME = {"normal": "Normal RAG", "simdedup": "Similarity dedup", "filter": "My tool (filter)", "vote": "My tool + voting"}
res = {}
for cname in ["clean", "noisy"]:
    for system in SYSTEMS:
        rows = []
        for n in range(len(test)):
            r = run(test[n], cname, system)
            golds = questions[r["qi"]]["answers"]
            r["em"] = int(max(norm(r["ans"]) == norm(g) for g in golds))
            r["f1"] = max(f1(r["ans"], g) for g in golds)
            rows.append(r)
            if (n + 1) % 25 == 0 or n + 1 == len(test):
                print(f"  {cname}/{system}: {n+1}/{len(test)} EM={np.mean([x['em'] for x in rows]):.3f} ({time.time()-T_START:.0f}s elapsed)")
        res[(cname, system)] = rows
noisy_set = set(noisy_q[:n_half])
def group(qi):
    if qi not in noisy_set: return "other"
    return "noisy (copies TRUE)" if selected[questions[qi]["pid"]]["half"] == "true" else "noisy (copies CONTRA)"

with open(f"results/predictions{OUT}.jsonl", "w", encoding="utf-8") as f:
    for key in res:
        for r in res[key]:
            f.write(json.dumps({"corpus": key[0], "system": key[1], "q": questions[r["qi"]]["q"], "gold": questions[r["qi"]]["answers"],
                                "ans": r["ans"], "em": r["em"], "f1": r["f1"], "group": group(r["qi"]),
                                "kept_labels": [corpus[p]["label"] for p in r["kept"]], "flag": r["flag"], "context": r["ctx"]}) + "\n")

# ---------------------------------------------------------------- 5. OUTPUT
L = ["# Conflict-Aware Filtering for RAG: results", "",
     f"Run: `python main.py --smoke` (20 questions), then `python main.py` (300). This file is from the {'SMOKE' if SMOKE else 'FULL'} run.", "",
     f"**Noise level: {NOISE:.0%}** of unique paragraphs targeted ({target}); reached {len(selected)} = {pct_sel:.1f}%"
     + ("." if len(selected) >= target else " (fewer paragraphs succeeded than the target: all of them are used)."), "",
     f"Hardware: {'GPU' if torch.cuda.is_available() else 'CPU only'}. Generator: {LLM_NAME} (greedy). Total runtime: {(time.time()-T_START)/60:.1f} min.", "",
     "## Data and benchmark", "",
     f"- SQuAD train+validation: {n_rows} rows -> {len(paras)} unique paragraphs, {len(questions)} unique questions, {n_sents} sentences.",
     f"- Paragraphs with a number/date answer (contains a digit): {len(cands)} ({100*len(cands)/len(paras):.1f}%).",
     f"- Selected (contradiction created, old value verified gone): {len(selected)} = {pct_sel:.1f}% of unique paragraphs.",
     f"- Noisy corpus: {len(corpus)} passages (original / 1 contradicting / 2 similar per selected paragraph; half the copies repeat the TRUE paragraph).",
     f"- Test: {len(test)} questions ({n_half} with noisy paragraphs, {len(test)-n_half} without). Tuning: {len(tune)} other questions ({len(tune_pairs)} pairs).", "",
     "## Threshold tuning (tuning pairs only)", "", "| sentence match sim | NLI prob | macro-F1 |", "|---|---|---|"]
for m, n, s in grid: L.append(f"| {m} | {n} | {s:.3f} |")
L += ["", f"Chosen: sentence match >= {P['match']}, NLI prob >= {P['nli']}. Fixed: paragraph sim 0.6, coverage 80%.", "",
      f"## Filter alone ({len(test_pairs)} labelled test pairs)", "",
      "| class | filter P | filter R | filter F1 | sim-only P | sim-only R | sim-only F1 |", "|---|---|---|---|---|---|---|"]
for k in range(3):
    L.append(f"| {CLS[k]} | {rows_f[k][1]:.3f} | {rows_f[k][2]:.3f} | {rows_f[k][3]:.3f} | {rows_s[k][1]:.3f} | {rows_s[k][2]:.3f} | {rows_s[k][3]:.3f} |")
L += [f"| **macro** | | | **{mf_f:.3f}** | | | **{mf_s:.3f}** |", "",
      "Confusion matrices (rows = gold, columns = predicted: similar / contradicting / different):", "",
      "| gold | filter | sim-only |", "|---|---|---|"]
for k in range(3): L.append(f"| {CLS[k]} | {cm_f[k].tolist()} | {cm_s[k].tolist()} |")
L += ["", "Similarity-only rule: paragraph sim >= 0.6 -> similar (removed), else different. It cannot output 'contradicting'.", "",
      "## Full system", "",
      "| corpus | system | EM | F1 | flagged Qs | true flags | false alarms | Qs with real conflict in top-20 | s/question |", "|---|---|---|---|---|---|---|---|---|"]
summary = {}
for key in res:
    rows = res[key]
    s = {"em": 100 * np.mean([r["em"] for r in rows]), "f1": 100 * np.mean([r["f1"] for r in rows])}
    fl = sum(r["flag"] for r in rows); tf = sum(r["flag"] and r["true_flag"] for r in rows)
    summary[key] = s
    mine = key[1] in ("filter", "vote")          # only my tool raises warnings
    L.append(f"| {key[0]} | {SYS_NAME[key[1]]} | {s['em']:.1f} | {s['f1']:.1f} | {fl if mine else '-'} | {tf if mine else '-'} | "
             f"{fl-tf if mine else '-'} | {sum(r['conf_top20'] for r in rows)} | {np.mean([r['sec'] for r in rows]):.2f} |")
L += ["", "Seconds/question = retrieval + filter + generation (generation time reused when both systems send identical passages).", "",
      "### EM by question group", "", "| corpus | group | n | normal EM | sim-dedup EM | filter EM | vote EM |", "|---|---|---|---|---|---|---|"]
for cname in ["clean", "noisy"]:
    for g in ["noisy (copies TRUE)", "noisy (copies CONTRA)", "other"]:
        idx = [i for i in range(len(test)) if group(test[i]) == g]
        if idx:
            L.append(f"| {cname} | {g} | {len(idx)} | " + " | ".join(f"{100*np.mean([res[(cname,sy)][i]['em'] for i in idx]):.1f}" for sy in SYSTEMS) + " |")
L += ["", "### What reached the LLM (noisy questions, noisy corpus)", "",
      "For each noisy question: did the passages given to the LLM contain the TRUE version of its paragraph, the LIE, both, or neither?", "",
      "| group | system | truth only | both | lie only | neither |", "|---|---|---|---|---|---|"]
for g in ["noisy (copies TRUE)", "noisy (copies CONTRA)"]:
    idx = [i for i in range(len(test)) if group(test[i]) == g]
    for sy in SYSTEMS:
        cnt = [sum(res[("noisy", sy)][i]["ctx"] == c for i in idx) for c in ["truth only", "both", "lie only", "neither"]]
        L.append(f"| {g} | {SYS_NAME[sy]} | " + " | ".join(map(str, cnt)) + " |")
L += ["", "## McNemar's test on exact match (exact binomial)", "",
      "| corpus | A vs B | A right, B wrong | B right, A wrong | p-value |", "|---|---|---|---|---|"]
for cname in ["clean", "noisy"]:
    for sa, sb in [("normal", "simdedup"), ("normal", "filter"), ("normal", "vote"),
                   ("simdedup", "filter"), ("simdedup", "vote"), ("filter", "vote")]:
        a, b = res[(cname, sa)], res[(cname, sb)]
        n01 = sum(a[i]["em"] == 1 and b[i]["em"] == 0 for i in range(len(test)))
        n10 = sum(a[i]["em"] == 0 and b[i]["em"] == 1 for i in range(len(test)))
        p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
        L.append(f"| {cname} | {SYS_NAME[sa]} vs {SYS_NAME[sb]} | {n01} | {n10} | {p:.4f} |")

# 3 traced examples from the noisy corpus
A, D, B, V = res[("noisy", "normal")], res[("noisy", "simdedup")], res[("noisy", "filter")], res[("noisy", "vote")]
picks, used = [], set()
rules = [("Voting drops the lie and turns a wrong answer into a right one",
          lambda i: V[i]["em"] == 1 and A[i]["em"] == 0 and V[i]["ctx"] == "truth only"),
         ("Voting drops the lie (truth is the majority)", lambda i: V[i]["ctx"] == "truth only" and A[i]["ctx"] == "both"),
         ("Filter flags a real conflict and answers correctly", lambda i: B[i]["true_flag"] and B[i]["em"] == 1),
         ("Voting FAILS: the lie is the majority", lambda i: V[i]["ctx"] == "lie only" and group(test[i]) == "noisy (copies CONTRA)"),
         ("Voting FAILS (normal RAG right, voting wrong)", lambda i: V[i]["em"] == 0 and A[i]["em"] == 1)]
for title, rule in rules:
    if len(picks) == 4: break
    for i in range(len(test)):
        if i not in used and rule(i): picks.append((title, i)); used.add(i); break
L += ["", "## Traced examples (noisy corpus)"]
for title, i in picks:
    qi = test[i]
    L += ["", f"### {title}", "", f"- Question: {questions[qi]['q']}", f"- Gold: {questions[qi]['answers']}"]
    if qi in noisy_set: L.append(f"- Planted contradicting value: {selected[questions[qi]['pid']]['new_ans']} (copies repeat {selected[questions[qi]['pid']]['half'].upper()})")
    L += [f"- Normal RAG top-5 labels: {[corpus[p]['label'] for p in A[i]['kept']]} -> answer **{A[i]['ans']}** (EM {A[i]['em']})",
          f"- Similarity dedup kept labels: {[corpus[p]['label'] for p in D[i]['kept']]} -> answer **{D[i]['ans']}** (EM {D[i]['em']})",
          f"- Filter kept labels: {[corpus[p]['label'] for p in B[i]['kept']]} -> answer **{B[i]['ans']}** (EM {B[i]['em']})"
          + (" + WARNING" if B[i]["flag"] else ""),
          f"- Filter + voting kept labels: {[corpus[p]['label'] for p in V[i]['kept']]} -> answer **{V[i]['ans']}** (EM {V[i]['em']})"
          + (" + WARNING" if V[i]["flag"] else ""), "", "Voting log:", "", "```"] + V[i]["log"] + ["```"]
if not picks: L += ["", "No examples matched."]
L += ["", f"![EM and F1](em_f1{OUT}.png)", "", f"![Confusion matrices](confusion{OUT}.png)", ""]
with open(f"results/results{OUT}.md", "w", encoding="utf-8") as f: f.write("\n".join(L))

# every number above in one file, read by make_figures.py (paper figures and tables)
GROUPS = ["noisy (copies TRUE)", "noisy (copies CONTRA)", "other"]
summ = {"smoke": SMOKE, "noise_target": NOISE, "noise_reached": pct_sel / 100, "n_selected": len(selected),
        "n_paragraphs": len(paras), "n_test": len(test), "n_noisy_test": n_half, "tuned": P,
        "grid": [{"match": m, "nli": n, "macro_f1": sc} for m, n, sc in grid],
        "pairs": {"n": len(test_pairs), "classes": CLS,
                  "filter": {"per_class": [{"p": float(x[1]), "r": float(x[2]), "f1": float(x[3])} for x in rows_f], "macro_f1": mf_f, "cm": cm_f.tolist()},
                  "simonly": {"per_class": [{"p": float(x[1]), "r": float(x[2]), "f1": float(x[3])} for x in rows_s], "macro_f1": mf_s, "cm": cm_s.tolist()}},
        "systems": SYSTEMS, "names": SYS_NAME, "runs": {}, "mcnemar": []}
for key in res:
    rows = res[key]
    summ["runs"][f"{key[0]}/{key[1]}"] = {
        "em": [int(r["em"]) for r in rows], "f1": [float(r["f1"]) for r in rows], "group": [group(r["qi"]) for r in rows],
        "flagged": int(sum(r["flag"] for r in rows)), "true_flags": int(sum(r["flag"] and r["true_flag"] for r in rows)),
        "sec": float(np.mean([r["sec"] for r in rows])), "ctx": [r["ctx"] for r in rows]}
for cname in ["clean", "noisy"]:
    for sa, sb in [("normal", "simdedup"), ("normal", "filter"), ("normal", "vote"),
                   ("simdedup", "filter"), ("simdedup", "vote"), ("filter", "vote")]:
        a, b = res[(cname, sa)], res[(cname, sb)]
        n01 = sum(a[i]["em"] == 1 and b[i]["em"] == 0 for i in range(len(test)))
        n10 = sum(a[i]["em"] == 0 and b[i]["em"] == 1 for i in range(len(test)))
        p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
        summ["mcnemar"].append({"corpus": cname, "a": sa, "b": sb, "a_only": int(n01), "b_only": int(n10), "p": float(p)})
with open(f"results/summary{OUT}.json", "w", encoding="utf-8") as f: json.dump(summ, f)

# Graphs (blue = normal RAG, grey = similarity dedup, orange = filter, green = filter + voting)
BLUE, GREY, ORANGE, GREEN = "#257de0", "#8a94a8", "#f47230", "#2a9d5c"
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for m in range(2):
    met = ["em", "f1"][m]
    for s in range(len(SYSTEMS)):
        sysn = SYSTEMS[s]
        bars = ax[m].bar(np.arange(2) + (s - 1.5) * 0.21, [summary[(c, sysn)][met] for c in ["clean", "noisy"]], 0.2,
                         color=[BLUE, GREY, ORANGE, GREEN][s], label=SYS_NAME[sysn])
        ax[m].bar_label(bars, fmt="%.1f", fontsize=7, color="#333")
    ax[m].set_xticks(range(2), ["clean corpus", "noisy corpus"])
    ax[m].set_title(f"{met.upper()} (%), {len(test)} test questions", fontsize=10)
    ax[m].spines[["top", "right"]].set_visible(False); ax[m].set_ylim(0, 100)
ax[0].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(f"results/em_f1{OUT}.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
for m in range(2):
    cm = [cm_f, cm_s][m]
    ax[m].imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3): ax[m].text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "#333")
    ax[m].set_xticks(range(3), CLS, fontsize=8); ax[m].set_yticks(range(3), CLS, fontsize=8)
    ax[m].set_xlabel("predicted"); ax[m].set_ylabel("gold")
    ax[m].set_title(["MiniLM + NLI filter", "Similarity only"][m] + f" (macro-F1 {[mf_f, mf_s][m]:.2f})", fontsize=10)
plt.tight_layout(); plt.savefig(f"results/confusion{OUT}.png", dpi=150); plt.close()
print(f"Saved results/results{OUT}.md, summary{OUT}.json, em_f1{OUT}.png, confusion{OUT}.png, predictions{OUT}.jsonl. Total {(time.time()-T_START)/60:.1f} min")
