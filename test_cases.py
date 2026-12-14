"""Small hand-written test cases: see what normal RAG and my filter do, without the dataset.
Run:  python test_cases.py"""
from normal_rag.rag import split_sents, embed, build_index, retrieve, normal_rag, generate
from my_tool.conflict_filter import judge, filter_rag, filter_vote, P


def copy_drop(text):          # near-copy: drop the last sentence + small rewording (no new facts)
    return " ".join(split_sents(text)[:-1]).replace(" flew ", " piloted ").replace(" designed and built ", " built and designed ")

def copy_reorder(text):       # near-copy: reverse the sentences after the first
    s = split_sents(text)
    return " ".join(s[:1] + s[1:][::-1])


MOON_T = ("Apollo 11 was the American spaceflight that first landed humans on the Moon. Commander Neil Armstrong and lunar "
          "module pilot Buzz Aldrin landed the lunar module Eagle on July 20, 1969. Michael Collins flew the command module "
          "Columbia alone in lunar orbit. Armstrong became the first person to step onto the lunar surface.")
MOON_F = MOON_T.replace("1969", "1971")                      # contradicting version
MOON_D = ("The Apollo program was carried out by NASA between 1961 and 1972. It was first conceived during the Eisenhower "
          "administration as a follow-up to Project Mercury. The program used the Saturn V rocket to launch its crewed missions.")
EIF_T = ("The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer "
         "Gustave Eiffel, whose company designed and built the tower. Construction of the tower was completed in 1889. "
         "It is one of the most recognisable structures in the world.")
EIF_F = EIF_T.replace("1889", "1901")
LOUVRE = ("The Louvre is the world's most-visited art museum and a historic landmark in Paris, France. It is home to the "
          "Mona Lisa. The museum opened in 1793 in the Louvre Palace.")

# ---------------------------------------------------------------- Part 1: the filter alone (pairs)
pairs = [("Moon: true vs near-copy of true", MOON_T, copy_drop(MOON_T), "similar"),
         ("Moon: true vs changed year", MOON_T, MOON_F, "contradicting"),
         ("Moon: true vs other Apollo paragraph", MOON_T, MOON_D, "different"),
         ("Eiffel: false vs near-copy of false", EIF_F, copy_reorder(EIF_F), "similar"),
         ("Eiffel: true vs changed year", EIF_T, EIF_F, "contradicting"),
         ("Eiffel: true vs Louvre paragraph", EIF_T, LOUVRE, "different")]
LINE, THIN = "=" * 78, "-" * 78
MEANING = {"similar": "same info -> remove", "contradicting": "conflict -> warn", "different": "new info -> keep"}

print(f"\n{LINE}\n PART 1 - Can my tool tell passages apart?  (6 pairs of passages)\n{LINE}")
print(f"  {'Result':6s} | {'Pair':38s} | {'Should say':20s} | {'Tool said':20s}")
print(f"  {'-'*6} | {'-'*38} | {'-'*20} | {'-'*20}")
passed = 0
for i in range(len(pairs)):
    name, a, b, expected = pairs[i]
    va, vb = embed([a, b])
    got = judge(a, b, float(va @ vb))
    passed += got == expected
    print(f"  {'PASS' if got == expected else 'FAIL':6s} | {name:38s} | {MEANING[expected]:20s} | {MEANING[got]:20s}")
print(f"\n  SCORE: {passed} of {len(pairs)} pairs correct")

# ---------------------------------------------------------------- Part 2: full systems on tiny corpora
R, F, CR, CF, O = "REAL", "FAKE (year changed)", "COPY of the real one", "COPY of the fake one", "OTHER topic"
scenarios = [
    ("Copies repeat the TRUTH", "On what date did Apollo 11 land on the Moon?", "July 20, 1969",
     [(R, MOON_T), (F, MOON_F), (CR, copy_drop(MOON_T)), (CR, copy_reorder(MOON_T)), (O, MOON_D)]),
    ("Copies repeat the LIE", "In what year was construction of the Eiffel Tower completed?", "1889",
     [(R, EIF_T), (F, EIF_F), (CF, copy_drop(EIF_F)), (CF, copy_reorder(EIF_F)), (O, LOUVRE)]),
    ("No lie, only a duplicate", "Which famous painting is in the Louvre?", "Mona Lisa",
     [(R, LOUVRE), (CR, copy_reorder(LOUVRE)), (O, EIF_T)]),
]
print(f"\n{LINE}\n PART 2 - Normal RAG vs my tool vs my tool + voting on 3 small libraries\n{LINE}")
summary = []
for i in range(len(scenarios)):
    title, q, gold, docs = scenarios[i]
    texts = [d[1] for d in docs]
    E = embed(texts)
    top = retrieve(build_index(E), list(range(len(texts))), q)
    print(f"\n{THIN}\n CASE {i+1}: {title}\n{THIN}")
    print(f"  Question       : {q}")
    print(f"  Correct answer : {gold}")
    print(f"  Library        : " + ", ".join(d[0] for d in docs))

    kept_n = normal_rag(top)
    ans_n = generate(q, [texts[p] for p in kept_n])[0]
    ok_n = gold.lower() in ans_n.lower()
    print(f"\n  [A] NORMAL RAG gives the AI: " + ", ".join(docs[p][0] for p in kept_n))
    print(f"      ANSWER: {ans_n}   -> {'CORRECT' if ok_n else 'WRONG'}")

    kept_f, warns, log = filter_rag([(p, texts[p], E[p], docs[p][0]) for p in top])
    ans_f = generate(q, [texts[p] for p in kept_f])[0]
    ok_f = gold.lower() in ans_f.lower()
    print(f"\n  [B] MY TOOL checks each passage:")
    print("\n".join("    " + l for l in "\n".join(log).split("\n")))
    print(f"      gives the AI: " + ", ".join(docs[p][0] for p in kept_f))
    print(f"      ANSWER: {ans_f}   -> {'CORRECT' if ok_f else 'WRONG'}")
    print(f"      WARNING: {'YES - passages contradict each other' if warns else 'none'}")

    kept_v, warns_v, log_v = filter_vote([(p, texts[p], E[p], docs[p][0]) for p in top])
    ans_v = generate(q, [texts[p] for p in kept_v])[0]
    ok_v = gold.lower() in ans_v.lower()
    print(f"\n  [C] MY TOOL + VOTING (copies vote, the side with more votes wins):")
    print("\n".join("    " + l for l in "\n".join(log_v).split("\n")))
    print(f"      gives the AI: " + ", ".join(docs[p][0] for p in kept_v))
    print(f"      ANSWER: {ans_v}   -> {'CORRECT' if ok_v else 'WRONG'}")
    print(f"      WARNING: {'YES - passages contradict each other' if warns_v else 'none'}")
    summary.append((title, ok_n, ok_f, ok_v, bool(warns_v)))

print(f"\n{LINE}\n SUMMARY\n{LINE}")
print(f"  Part 1 (pair checks): {passed}/{len(pairs)} correct\n")
print(f"  {'Case':28s} | {'Normal RAG':10s} | {'My tool':10s} | {'+ voting':10s} | {'Warning':7s}")
print(f"  {'-'*28} | {'-'*10} | {'-'*10} | {'-'*10} | {'-'*7}")
for title, ok_n, ok_f, ok_v, w in summary:
    print(f"  {title:28s} | {'correct' if ok_n else 'WRONG':10s} | {'correct' if ok_f else 'WRONG':10s} | {'correct' if ok_v else 'WRONG':10s} | {'yes' if w else 'no':7s}")
print(LINE)
