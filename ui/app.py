"""One-page demo: how my tool fixes a RAG failure, in 4 steps.
  1. Why normal RAG failed   2. What my tool removed (and why)
  3. What my tool added from further down the list (and why)   4. The result
Run from the project folder:   python ui/app.py      then open  http://localhost:8000
HTML + CSS page served by Python (one line of JavaScript only shows "working..." while waiting).
Needs data/ from one run of main.py."""
import os, sys, re, json, html, difflib, string
from urllib.parse import urlparse, parse_qs, quote
from http.server import HTTPServer, BaseHTTPRequestHandler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
print("Loading models and library (about 30-60 seconds)...")
import numpy as np
from normal_rag.rag import build_index, retrieve, normal_rag, generate, TOPK
from my_tool.conflict_filter import filter_vote, judge, P

corpus = [json.loads(l) for l in open("data/noisy_corpus.jsonl", encoding="utf-8")]
E = np.load("data/emb_noisy.npy")
all_ids = np.arange(len(corpus))
clean_ids = np.array([i for i in range(len(corpus)) if corpus[i]["label"] == "original"])
INDEX = {"noisy": (build_index(E[all_ids]), all_ids), "clean": (build_index(E[clean_ids]), clean_ids)}

TAG = {"original": ("Real", "real"), "contradicting": ("Fake", "fake"),
       "similar_true": ("Copy of real", "copy"), "similar_contra": ("Copy of fake", "fake")}
# (short label, question, correct answer, clean library?)  - found in the smoke run
EXAMPLES = [
    ("Fixed", "Which street is a pedestrian plaza between Third Avenue and Lexington Avenue?", "25th Street", False),
    ("Fixed", "Which two dialects were banned from public life?", "Alsatian and Standard German", False),
    ("Fixed", "What is also a major note in Ciudad Vieja?", "Plaza de la Constitución", False),
    ("Same answer", "When did the torch arrive in Dar es Salaam?", "April 13", False),
    ("Both fooled", "According to the census survey carried out between 15 June and 31 July 2004, what was Montevideo's population?", "1,325,968", False),
    ("No noise", "Who did Tesla work for in the 1880s?", "Thomas Edison", True),
]
GOLD = {q: g for _, q, g, _ in EXAMPLES}
esc = html.escape


# ---------------------------------------------------------------- analysis
def norm(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def correct(ans, gold):
    a, g = norm(ans), norm(gold)
    return bool(a) and (g in a or a in g)


def found_in(answer, pids):
    """Chunks whose text contains the answer."""
    a = norm(answer)
    if not a or len(a) > 60: return []
    return [p for p in pids if a in norm(corpus[p]["text"])]


def analyse(q, clean, k):
    idx, ids = INDEX["clean" if clean else "noisy"]
    top = retrieve(idx, ids, q)
    rag = normal_rag(top, k)
    ans_rag = generate(q, [corpus[p]["text"] for p in rag])[0]
    d = {}
    tool, warns, _ = filter_vote([(p, corpus[p]["text"], E[p], corpus[p]["label"]) for p in top], details=d, k=k)
    ans_tool = generate(q, [corpus[p]["text"] for p in tool])[0]
    return dict(q=q, clean=clean, k=k, top=top, rag=rag, ans_rag=ans_rag, tool=tool, ans_tool=ans_tool, warns=warns, d=d,
                gold=GOLD.get(q))


# ---------------------------------------------------------------- wording helpers
def n_(n, word): return f"{n} {word}{'' if n == 1 else 's'}"
def rank(r, p): return r["top"].index(p) + 1
def title(p): return esc(corpus[p]["title"].replace("_", " "))


def tag(p):
    name, cls = TAG[corpus[p]["label"]]
    return f'<span class="tag {cls}" title="Benchmark label, not seen by my tool">{name}</span>'


def snippet(p):
    """The full chunk text, exactly as the AI reads it."""
    return esc(corpus[p]["text"])


def differing_words(a, b):
    """The words that differ between two sentences: (words only in a, words only in b)."""
    wa, wb = a.split(), b.split()
    xa, xb = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=wa, b=wb, autojunk=False).get_opcodes():
        if op != "equal":
            xa += wa[i1:i2]; xb += wb[j1:j2]
    def tidy(ws): return " / ".join(dict.fromkeys(w.strip(".,;:()\"'") for w in ws if w.strip(".,;:()\"'")))
    return tidy(xa), tidy(xb)


def clash(winner, loser):
    """What the two chunks disagree on, e.g. ('25th', '37th')."""
    log = []
    judge(corpus[winner]["text"], corpus[loser]["text"], float(E[winner] @ E[loser]), P, log)
    found = []
    for w in log:
        m = re.search(r"kept passage says: \"(.*)\"\s*this passage says: \"(.*)\"", w, re.S)
        if m:
            a, b = differing_words(m.group(1), m.group(2))
            if a and b: found.append((a, b))
    for a, b in found:                                   # prefer the pair where a number changed
        if re.search(r"\d", a + b): return a, b
    for a, b in found:                                   # else only short differences
        if len((a + " " + b).split()) <= 4: return a, b
    return None


def removal_reason(r, p):
    """(short label, plain explanation) for a chunk of the top k that my tool removed."""
    d, top = r["d"], r["top"]
    s = next(s for s in d["steps"] if s["rank"] == rank(r, p))
    if s["status"] == "vote":
        why = f"Says the same thing as chunk #{s['vote_for']}. It takes a slot but adds nothing new."
        twin = top[s["vote_for"] - 1]
        if (corpus[p]["label"] in ("original", "similar_true")) != (corpus[twin]["label"] in ("original", "similar_true")):
            a, b = differing_words(corpus[twin]["text"], corpus[p]["text"])
            why += (f' <span class="miss">Benchmark check: this is actually a different version'
                    f'{f" (<mark>{esc(b)}</mark> vs <mark>{esc(a)}</mark>)" if a and b and len(a) < 40 else ""}. '
                    "My tool missed this small change.</span>")
        return "Duplicate", why
    v = next((v for v in d["verdicts"] if v["loser"] == rank(r, p)), None)
    if v:
        w = top[v["winner"] - 1]
        c = clash(w, p)
        what = f' It says <mark>{esc(c[1])}</mark> where chunk #{v["winner"]} says <mark>{esc(c[0])}</mark>.' if c else ""
        sup = max(v["va"], v["vb"]), min(v["va"], v["vb"])
        why = (f"Contradicts chunk #{v['winner']}.{what} More chunks back #{v['winner']} "
               f"({sup[0]} vs {sup[1]}), so this one is treated as wrong.")
        if corpus[p]["label"] == "original" and corpus[w]["label"] in ("contradicting", "similar_contra"):
            why += (' <span class="miss">Benchmark check: this is the real version. The fake had more copies, '
                    "so my tool backed the wrong side.</span>")
        return "Conflicting", why
    return "Removed", "Not kept by my tool."


def addition_reason(r, p):
    s = next(s for s in r["d"]["steps"] if s["rank"] == rank(r, p))
    if s["status"] == "conflict":
        return ("New information. It disagrees with another chunk, but has at least as much support, "
                "so it is kept and flagged.")
    return "New information: it does not repeat or contradict any chunk already chosen."


# ---------------------------------------------------------------- page sections
def chunk_row(r, p, badge="", why="", extra=""):
    return (f'<li><div class="ch"><span class="rk">#{rank(r, p)}</span><b>{title(p)}</b> {tag(p)} {badge}</div>'
            f'<p class="tx">{snippet(p)}</p>{f"<p class=why>{why}</p>" if why else ""}{extra}</li>')


def answer_line(name, ans, gold):
    ok = "" if not gold else ('<em class="ok">✓ correct</em>' if correct(ans, gold) else '<em class="no">✗ wrong</em>')
    return f'<div class="ans"><span>{name}</span><strong>{esc(ans) or "(no answer)"}</strong> {ok}</div>'


def headline(r):
    g = r["gold"]
    if g:
        cr, ct = correct(r["ans_rag"], g), correct(r["ans_tool"], g)
        return {(False, True): ("good", "Normal RAG failed. My tool fixed it."),
                (True, True): ("same", "Both got it right."),
                (False, False): ("bad", "Both got it wrong."),
                (True, False): ("bad", "Normal RAG was right. My tool got it wrong.")}[(cr, ct)]
    if norm(r["ans_rag"]) == norm(r["ans_tool"]): return ("same", "Both gave the same answer.")
    return ("diff", "My tool changed the answer.")


def story(r):
    rag, tool, k, gold = r["rag"], r["tool"], r["k"], r["gold"]
    removed = [p for p in rag if p not in tool]
    added = [p for p in tool if p not in rag]
    reasons = {p: removal_reason(r, p) for p in removed}
    cls, head = headline(r)
    gold_in = set(found_in(gold, tool)) if gold else set()

    # 1. failure
    n_dup = sum(v[0] == "Duplicate" for v in reasons.values())
    n_con = sum(v[0] == "Conflicting" for v in reasons.values())
    rows1 = "".join(chunk_row(r, p, f'<span class="flag {reasons[p][0].lower()}">Noisy: {reasons[p][0].lower()}</span>' if p in reasons else "")
                    for p in rag)
    if removed:
        parts = [x for x in [n_(n_dup, "duplicate") if n_dup else "", n_(n_con, "conflicting chunk") if n_con else ""] if x]
        s1 = (f"Normal RAG takes the top {k} chunks as they are. <b>{len(removed)} of {k} are noisy</b> "
              f"({' and '.join(parts)}). They fill the context with repeated or contradicting text.")
    else:
        s1 = f"Normal RAG takes the top {k} chunks as they are. My tool found <b>no noisy chunks</b> here, so there is nothing to fix."
    step1 = f"""<section class="step"><div class="num">1</div><div class="body">
  <h3>Why normal RAG failed</h3><p class="lead">{s1}</p><ul class="chunks">{rows1}</ul>
  {answer_line("Normal RAG answer", r["ans_rag"], gold)}</div></section>"""
    if not removed:
        return cls, head, step1 + result_step(r, 2, gold_in, added)

    # 2. removal
    rows2 = "".join(chunk_row(r, p, f'<span class="flag {reasons[p][0].lower()}">{reasons[p][0]}</span>', reasons[p][1]) for p in removed)
    step2 = f"""<section class="step"><div class="num">2</div><div class="body">
  <h3>What my tool removed, and why</h3>
  <p class="lead">My tool compares the chunks with each other and removes {n_(len(removed), "noisy chunk")}.</p>
  <ul class="chunks out">{rows2}</ul></div></section>"""

    # 3. replacement
    rows3 = "".join(chunk_row(r, p, '<span class="flag new">Added</span>' + (' <span class="flag key">Has the correct answer</span>' if p in gold_in else ""),
                              f"Ranked #{rank(r, p)}, so normal RAG never showed it to the AI. " + addition_reason(r, p)) for p in added)
    if added:
        s3 = (f"The freed slots are filled with the next chunks in the search results (ranks {k + 1} to {TOPK}). "
              "They were ranked lower, but now the AI gets to read them.")
    else:
        s3 = "No lower-ranked chunk qualified, so the AI simply gets fewer, cleaner chunks."
    step3 = f"""<section class="step"><div class="num">3</div><div class="body">
  <h3>What my tool added, and why</h3><p class="lead">{s3}</p><ul class="chunks in">{rows3}</ul></div></section>"""
    return cls, head, step1 + step2 + step3 + result_step(r, 4, gold_in, added)


def result_step(r, num, gold_in, added):
    gold = r["gold"]
    NEW, KEY = ' <span class="flag new">Added</span>', ' <span class="flag key">Has the correct answer</span>'
    rows = "".join(f'<li class="mini"><span class="rk">#{rank(r, p)}</span>{title(p)} {tag(p)}'
                   + (NEW if p in added else "") + (KEY if p in gold_in else "") + "</li>" for p in r["tool"])
    fake_before = sum(corpus[p]["label"] in ("contradicting", "similar_contra") for p in r["rag"])
    fake_after = sum(corpus[p]["label"] in ("contradicting", "similar_contra") for p in r["tool"])
    brought = [rank(r, p) for p in r["tool"] if p in gold_in and p in added]
    fewer = f" The AI read fewer fake chunks ({fake_before} → {fake_after})." if fake_after < fake_before else ""
    if not added and set(r["tool"]) == set(r["rag"]):
        s = "Nothing needed fixing, so both systems give the AI the same chunks."
    elif gold and not correct(r["ans_rag"], gold) and correct(r["ans_tool"], gold):
        s = "The AI now finds the correct answer."
        if brought:
            s += f" It comes from chunk #{brought[0]}, which normal RAG never showed the AI: my tool made room for it."
        s += fewer
    elif gold and correct(r["ans_rag"], gold) and correct(r["ans_tool"], gold):
        s = "The AI was already right, and it stays right." + fewer
    elif gold and not correct(r["ans_tool"], gold):
        s = ("The context changed, but the AI is still wrong. This happens when the fake version has more copies "
             "than the real one: my tool then backs the fake.")
    else:
        s = "This is the context the AI reads with my tool."
    return f"""<section class="step"><div class="num">{num}</div><div class="body">
  <h3>Result</h3><p class="lead">{s}</p>
  <ul class="chunks minis">{rows}</ul>
  <div class="pair">{answer_line("Normal RAG", r["ans_rag"], gold)}{answer_line("My tool", r["ans_tool"], gold)}</div>
  {f'<p class="gold">Correct answer: <b>{esc(gold)}</b></p>' if gold else ''}</div></section>"""


CSS = """
*{box-sizing:border-box}body{margin:0;font:15px/1.5 "Segoe UI",system-ui,Arial,sans-serif;background:#f3f4f7;color:#1c2230}
.wrap{max-width:900px;margin:0 auto;padding:0 20px}
header{background:#1c2230;color:#fff;padding:26px 0 22px}h1{margin:0;font-size:22px}header p{margin:4px 0 16px;color:#b8c0d0}
form{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
input[type=text]{flex:1;min-width:260px;padding:11px 14px;border:0;border-radius:8px;font-size:15px}
select{padding:10px;border:0;border-radius:8px;font-size:14px}
button{padding:11px 20px;border:0;border-radius:8px;background:#2f9e63;color:#fff;font-size:15px;font-weight:600;cursor:pointer}
button:hover{background:#278a55}.opt{display:flex;align-items:center;gap:6px;color:#b8c0d0;font-size:13.5px}
.opts{display:flex;gap:18px;width:100%;flex-wrap:wrap}
.chips{margin-top:14px;display:flex;flex-wrap:wrap;gap:8px}
.chips a{background:#2b3346;color:#e6eaf2;text-decoration:none;border-radius:16px;padding:5px 12px;font-size:13px}
.chips a:hover{background:#3a4560}.chips small{color:#8fd3a9;margin-right:6px;font-weight:600}
#wait{display:none;margin-top:14px;color:#ffd77a}
main{padding:22px 0 40px}.q{color:#556;margin:0 0 6px}
.head{font-size:24px;margin:0 0 18px;padding-left:12px;border-left:6px solid #8a94a8}
.head.good{border-color:#2f9e63}.head.bad{border-color:#d0453a}.head.diff{border-color:#e0a100}
.step{display:flex;gap:14px;margin-bottom:14px}
.num{flex:0 0 34px;height:34px;border-radius:50%;background:#1c2230;color:#fff;font-weight:700;display:flex;align-items:center;justify-content:center}
.body{flex:1;background:#fff;border-radius:14px;padding:16px 20px;box-shadow:0 1px 4px #0001;min-width:0}
.body h3{margin:0;font-size:17px}.lead{margin:4px 0 12px;color:#3a4252}
.chunks{list-style:none;margin:0;padding:0}
.chunks li{border:1px solid #eceef3;border-radius:9px;padding:9px 12px;margin-bottom:8px}
.chunks.out li{border-color:#f0c2bd;background:#fff8f7}.chunks.in li{border-color:#bfe3cc;background:#f5fbf7}
.chunks li.mini{padding:6px 12px;margin-bottom:5px;font-size:14px}
.ch{font-size:14px}.rk{color:#8a94a8;font-weight:700;margin-right:6px}
.tx{margin:3px 0 0;font-size:13.5px;color:#4a5262}
.why{margin:6px 0 0;font-size:14px;color:#1c2230}
.tag{font-size:11px;font-weight:600;padding:1px 7px;border-radius:9px;margin-left:4px;white-space:nowrap;cursor:help}
.tag.real{background:#dff3e6;color:#17633a}.tag.copy{background:#e3edfb;color:#1f4f99}.tag.fake{background:#fde3e1;color:#a3261b}
.flag{font-size:11.5px;font-weight:700;padding:2px 8px;border-radius:5px;margin-left:4px;white-space:nowrap}
.flag.duplicate{background:#eef0f4;color:#4a5262}.flag.conflicting{background:#d0453a;color:#fff}
.flag.new{background:#2f9e63;color:#fff}.flag.key{background:#ffe08a;color:#5a4300}.flag.removed{background:#eef0f4;color:#4a5262}
mark{background:#ffe08a;padding:0 3px;border-radius:3px;font-weight:600}
.ans{background:#f3f4f7;border-radius:10px;padding:10px 14px;margin-top:10px}
.ans span{display:block;font-size:11.5px;text-transform:uppercase;letter-spacing:.06em;color:#6b7385}
.ans strong{font-size:18px}.ans em{font-style:normal;font-weight:600;font-size:13.5px;margin-left:6px}
.ans .src{display:inline;font-size:12.5px;color:#6b7385;text-transform:none;letter-spacing:0;margin-left:6px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:10px}.pair .ans:last-child{background:#eaf6ef}
.miss{display:block;margin-top:4px;color:#8a5a00;font-size:13px}
.ok{color:#22804d}.no{color:#c0392b}.gold{margin:10px 0 0;color:#3a4252}
.foot{color:#8a94a8;font-size:12.5px;margin-top:6px;padding-left:48px}
.intro{background:#fff;border-radius:14px;padding:22px 24px;box-shadow:0 1px 4px #0001}
.intro h2{margin:0 0 8px;font-size:18px}.intro ol{margin:0;padding-left:20px;color:#3a4252}.intro li{margin:5px 0}
@media(max-width:700px){.pair{grid-template-columns:1fr}.step{gap:8px}.num{flex-basis:28px;height:28px}.foot{padding-left:0}}
"""

INTRO = """<section class="intro"><h2>What this page shows</h2><ol>
<li><b>The failure.</b> RAG answers by searching a library and giving the AI the top <i>k</i> chunks. Some chunks are
noise: repeats, or fakes with a changed number. They crowd the context and can mislead the AI.</li>
<li><b>Removal.</b> My tool compares the chunks with each other and removes the noisy ones, with the reason for each.</li>
<li><b>Replacement.</b> The freed slots go to the next chunks in the search results, which normal RAG never shows the AI.</li>
<li><b>Result.</b> A cleaner context, so the AI has a better chance at the correct answer.</li></ol>
<p class="lead" style="margin-top:12px">Click an example above, or ask your own question.</p></section>"""


def page(q="", clean=False, k=5, body=""):
    chips = "".join(f'<a href="/?q={quote(t)}{"&clean=1" if c else ""}&k={k}"><small>{esc(lab)}</small>{esc(t if len(t) < 55 else t[:52] + "…")}</a>'
                    for lab, t, _, c in EXAMPLES)
    ks = "".join(f'<option value="{x}" {"selected" if x == k else ""}>{x}</option>' for x in (3, 5, 7))
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>How my tool fixes a RAG failure</title><style>{CSS}</style></head><body>
<header><div class="wrap"><h1>How my tool fixes a RAG failure</h1>
<p>Ask a question, then see what normal RAG got wrong and how my tool cleans the context.</p>
<form method="get" action="/" onsubmit="document.getElementById('wait').style.display='block'">
<input type="text" name="q" value="{esc(q)}" placeholder="Type a question, e.g. When did the torch arrive in Dar es Salaam?" required>
<button type="submit">Compare</button>
<div class="opts"><label class="opt">Chunks given to the AI (k): <select name="k">{ks}</select></label>
<label class="opt"><input type="checkbox" name="clean" value="1" {"checked" if clean else ""}> Use the library without noise</label></div></form>
<div class="chips">{chips}</div>
<p id="wait">Working on it… this takes about 30 seconds.</p></div></header>
<main><div class="wrap">{body or INTRO}</div></main></body></html>"""


def result_page(r):
    cls, head, steps = story(r)
    lib = "library without noise" if r["clean"] else "library with planted noise"
    return (f'<p class="q">Question: <b>{esc(r["q"])}</b> · {lib} · k = {r["k"]}</p><h2 class="head {cls}">{head}</h2>' + steps
            + '<p class="foot">The Real / Fake / Copy labels come from the benchmark so you can check the result. '
              'My tool never sees them: it only reads the text.</p>')


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path)
        if u.path != "/":
            self.send_response(404); self.end_headers(); return
        qs = parse_qs(u.query)
        q, clean = qs.get("q", [""])[0].strip(), qs.get("clean", [""])[0] == "1"
        try: k = min(max(int(qs.get("k", ["5"])[0]), 1), 10)
        except ValueError: k = 5
        body = ""
        if q:
            print("Question:", q, f"k={k}", "(no noise)" if clean else "")
            body = result_page(analyse(q, clean, k))
        out = page(q, clean, k, body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers(); self.wfile.write(out)

    def log_message(self, *a): pass


if __name__ == "__main__":
    print("Ready: open http://localhost:8000 in your browser (Ctrl+C to stop)")
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
