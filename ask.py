"""Ask one question to normal RAG, my tool, and my tool + voting, side by side.
  python ask.py "your question"            -> noisy library (with planted fake passages)
  python ask.py "your question" --clean    -> clean library (real SQuAD paragraphs only)
Needs data/ from one run of main.py."""
import sys, json
print("Loading models and library (about 30 seconds)...")
import numpy as np
from normal_rag.rag import build_index, retrieve, normal_rag, generate
from my_tool.conflict_filter import filter_rag, filter_vote

NAMES = {"original": "REAL", "contradicting": "FAKE (number changed)",
         "similar_true": "COPY of a real one", "similar_contra": "COPY of a fake one"}
LINE, THIN = "=" * 78, "-" * 78

q = sys.argv[1]
clean = "--clean" in sys.argv
corpus = [json.loads(l) for l in open("data/noisy_corpus.jsonl", encoding="utf-8")]
E = np.load("data/emb_noisy.npy")
ids = np.array([i for i in range(len(corpus)) if not clean or corpus[i]["label"] == "original"])
top = retrieve(build_index(E[ids]), ids, q)


def show_passages(kept):
    n_fake = 0
    for i in range(len(kept)):
        p = kept[i]
        name = NAMES[corpus[p]["label"]]
        n_fake += corpus[p]["label"] in ("contradicting", "similar_contra")
        print(f"   {i+1}. {name:22s} | {corpus[p]['title'].replace('_', ' ')}: {corpus[p]['text'][:60]}...")
    print(f"   -> {len(kept)} passages, of which {n_fake} contain the fake number")


print(f"\n{LINE}\n QUESTION : {q}")
print(f" LIBRARY  : {'clean (real Wikipedia paragraphs only)' if clean else 'noisy (real paragraphs + planted fakes and copies)'}")
print(LINE)
print(f"\nSTEP 1 - SEARCH: found the {len(top)} closest passages. Both systems start from these.")

print(f"\n{THIN}\n SYSTEM A - NORMAL RAG  (gives the AI the top 5 passages, no checking)\n{THIN}")
kept_a = normal_rag(top)
print(" Passages given to the AI:")
show_passages(kept_a)
ans_a = generate(q, [corpus[p]["text"] for p in kept_a])[0]
print(f"\n ANSWER: {ans_a}")

print(f"\n{THIN}\n SYSTEM B - MY TOOL  (removes repeats, warns about contradictions)\n{THIN}")
kept_b, warns, log = filter_rag([(p, corpus[p]["text"], E[p], NAMES[corpus[p]["label"]]) for p in top])
print(" What the filter did, passage by passage (in search order):")
print("\n".join(log))
print("\n Passages given to the AI:")
show_passages(kept_b)
ans_b = generate(q, [corpus[p]["text"] for p in kept_b])[0]
print(f"\n ANSWER: {ans_b}")
if warns:
    print(f" !! WARNING: the passages disagree with each other ({len(warns)} conflicting pair(s)).")
    print(" !! The answer may be based on wrong information - check the conflicts above.")

print(f"\n{THIN}\n SYSTEM C - MY TOOL + VOTING  (copies vote; in a conflict the side with more votes wins)\n{THIN}")
kept_c, warns_c, log_c = filter_vote([(p, corpus[p]["text"], E[p], NAMES[corpus[p]["label"]]) for p in top])
print(" What the filter did with all 20 passages (in search order), then the vote:")
print("\n".join(log_c))
print("\n Passages given to the AI:")
show_passages(kept_c)
ans_c = generate(q, [corpus[p]["text"] for p in kept_c])[0]
print(f"\n ANSWER: {ans_c}")

print(f"\n{LINE}\n SUMMARY\n{LINE}")
print(f"  Normal RAG answer       : {ans_a}")
print(f"  My tool answer          : {ans_b}")
print(f"  My tool + voting answer : {ans_c}")
print(f"  Conflict warning  : {'YES - the library contains contradicting passages' if warns else 'no'}")
print(f"  Repeats removed   : {sum('REMOVED' in l for l in log)}")
print(f"  Lies dropped by vote : {sum('DROPPED' in l for l in log_c)}")
print(LINE)
