"""Paper figures and tables from the results/summary*.json files written by main.py.
Run:  python make_figures.py            (full runs: results/summary.json, summary_n10.json, ...)
      python make_figures.py --smoke    (smoke runs: results/summary_smoke*.json)
Writes results/figures/ (or results/figures_smoke/): fig1..fig11 as PNG (300 dpi) + PDF, tables.md, tables.tex."""
import sys, os, re, glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SMOKE = "--smoke" in sys.argv
FIG = "results/figures_smoke" if SMOKE else "results/figures"
os.makedirs(FIG, exist_ok=True)

# one fixed color per system (validated categorical order: blue, orange, aqua, yellow), never by rank
COLOR = {"normal": "#257de0", "simdedup": "#f47230", "filter": "#00b894", "vote": "#f2a600"}
MARK = {"normal": "o", "simdedup": "s", "filter": "^", "vote": "D"}   # second encoding for print / colorblind readers
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "axes.edgecolor": "#999999", "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


# ---------------------------------------------------------------- load
def load():
    pat = "results/summary_smoke*.json" if SMOKE else "results/summary*.json"
    runs = {}
    for path in sorted(glob.glob(pat)):
        if not SMOKE and "_smoke" in path: continue
        s = json.load(open(path, encoding="utf-8"))
        runs[round(s["noise_target"], 2)] = s
    if not runs: sys.exit(f"No {pat} found: run main.py first.")
    return runs


RUNS = load()
LEVELS = sorted(RUNS)
MAIN = RUNS[0.4] if 0.4 in RUNS else RUNS[LEVELS[-1]]          # the headline run
SYS, NAME = MAIN["systems"], MAIN["names"]
GROUPS = ["noisy (copies TRUE)", "noisy (copies CONTRA)", "other"]
GROUP_NAME = {"noisy (copies TRUE)": "Truth is majority", "noisy (copies CONTRA)": "Lie is majority", "other": "No planted lie"}


def ci(values, n_boot=2000):
    """Mean (in %) and percentile-bootstrap 95% confidence interval."""
    v = np.asarray(values, float)
    if len(v) == 0: return 0.0, 0.0, 0.0
    boots = np.random.default_rng(0).choice(v, (n_boot, len(v)), replace=True).mean(axis=1)   # same data -> same CI
    return 100 * v.mean(), 100 * np.percentile(boots, 2.5), 100 * np.percentile(boots, 97.5)


def run(s, corpus, system): return s["runs"][f"{corpus}/{system}"]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{FIG}/{name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"  {FIG}/{name}.png / .pdf")


def note(s): return f"n = {s['n_test']} test questions, noise {s['noise_target']:.0%}" + (" (smoke run)" if s["smoke"] else "")


# ---------------------------------------------------------------- fig 1: method overview
def fig_method():
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    ax.set_xlim(-2, 104); ax.set_ylim(1, 42); ax.axis("off")

    def box(x, y, w, h, title, sub, fill="#f4f5f7", edge="#c9ced6"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fill, ec=edge, lw=1))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=8.5, weight="bold", color=TEXT)
        ax.text(x + w / 2, y + h - 6.4, sub, ha="center", va="top", fontsize=7, color=MUTED, linespacing=1.3)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#8a94a8", lw=1.1, shrinkA=0, shrinkB=0))

    box(0, 15, 12, 12, "Question", "user query")
    box(16, 15, 16, 12, "Retriever", "MiniLM + FAISS\ntop 20 chunks")
    arrow(12.8, 21, 15.6, 21)
    # baseline path (top)
    box(37, 31, 22, 10, "Normal RAG", "top k = 5, unchecked", fill="#eaf2fc", edge="#257de0")
    # my tool path (bottom)
    box(37, 3, 22, 24, "My tool", "1. pairwise judge:\n   MiniLM sentence match\n   + DeBERTa NLI\n2. duplicate -> vote\n"
        "3. contradiction -> side\n   with more votes wins\n4. refill from ranks 6-20", fill="#e9f8f4", edge="#00b894")
    arrow(32.8, 23, 36.6, 35); arrow(32.8, 19, 36.6, 14)
    box(64, 15, 15, 12, "LLM", "Qwen2.5-0.5B\ngreedy")
    arrow(59.6, 35, 63.6, 24); arrow(59.6, 14, 63.6, 18)
    box(84, 15, 19, 12, "Answer", "+ conflict warning\n(my tool only)")
    arrow(79.8, 21, 83.6, 21)
    save(fig, "fig1_method")


# ---------------------------------------------------------------- fig 2: main result with 95% CI
def fig_main():
    s = MAIN
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    w = 0.19
    for m in range(2):
        met, ax = ["em", "f1"][m], axes[m]
        for j in range(len(SYS)):
            for c in range(2):
                mean, lo, hi = ci(run(s, ["clean", "noisy"][c], SYS[j])[met])
                x = c + (j - 1.5) * (w + 0.02)
                ax.bar(x, mean, w, color=COLOR[SYS[j]], label=NAME[SYS[j]] if c == 0 else None, zorder=2)
                ax.errorbar(x, mean, [[mean - lo], [hi - mean]], color="#444444", lw=0.8, capsize=2, zorder=3)
                ax.text(x, hi + 1.2, f"{mean:.1f}", ha="center", va="bottom", fontsize=6.5, color=TEXT)
        ax.set_xticks([0, 1], ["Clean corpus", "Noisy corpus"])
        ax.set_title(["Exact match (%)", "Token F1 (%)"][m])
        ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
        ax.set_ylim(0, 100)
    axes[0].legend(frameon=False, ncol=2, loc="upper right")
    fig.text(0.5, -0.02, note(s) + "; error bars = 95% bootstrap CI", ha="center", fontsize=7.5, color=MUTED)
    save(fig, "fig2_main_em_f1")


# ---------------------------------------------------------------- fig 3: EM vs noise level
def fig_noise():
    if len(LEVELS) < 2:
        print("  (fig3 skipped: needs results for at least 2 noise levels)"); return
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    xs = [100 * l for l in LEVELS]
    ends = []
    for sy in SYS:
        stats = [ci(run(RUNS[l], "noisy", sy)["em"]) for l in LEVELS]
        y = [x[0] for x in stats]
        ax.plot(xs, y, color=COLOR[sy], lw=2, marker=MARK[sy], ms=6, mec="white", mew=1.2, label=NAME[sy], zorder=3)
        ends.append([y[-1], sy])
    ends.sort()
    for i in range(1, len(ends)):                       # keep end labels apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 3.2)
    for y, sy in ends:
        ax.plot(xs[-1] + 2.2, y, marker=MARK[sy], color=COLOR[sy], ms=5, clip_on=False)
        ax.text(xs[-1] + 3.6, y, NAME[sy], va="center", fontsize=7.5, color=TEXT)
    ax.set_xticks(xs, [f"{x:.0f}%" for x in xs])
    ax.set_xlabel("Share of paragraphs with a planted contradiction (noise level)")
    ax.set_ylabel("Exact match on noisy corpus (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlim(xs[0] - 3, xs[-1] + 3)
    ax.set_ylim(bottom=0)
    fig.text(0.5, -0.06, f"n = {MAIN['n_test']} test questions per level; 95% CIs in Table 3", ha="center", fontsize=7.5, color=MUTED)
    save(fig, "fig3_em_vs_noise")


# ---------------------------------------------------------------- fig 4: what reached the LLM
CTX = ["truth only", "both", "lie only", "neither"]
CTX_COLOR = {"truth only": "#008a17", "both": "#f2a600", "lie only": "#ec4647", "neither": "#c4c9d2"}
CTX_NAME = {"truth only": "True version only", "both": "Both versions", "lie only": "Fake version only", "neither": "Neither"}


def fig_context():
    s = MAIN
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for g in range(2):
        ax, grp = axes[g], GROUPS[g]
        for j in range(len(SYS)):
            r = run(s, "noisy", SYS[j])
            idx = [i for i in range(len(r["group"])) if r["group"][i] == grp]
            left = 0
            for c in CTX:
                share = 100 * sum(r["ctx"][i] == c for i in idx) / max(1, len(idx))
                if share:
                    ax.barh(j, share, left=left, color=CTX_COLOR[c], height=0.62, edgecolor="white", lw=2,
                            label=CTX_NAME[c] if g == 0 and j == 0 else None)
                    if share >= 9:
                        ax.text(left + share / 2, j, f"{share:.0f}%", ha="center", va="center", fontsize=7,
                                color="white" if c in ("truth only", "lie only") else TEXT)
                left += share
        ax.set_yticks(range(len(SYS)), [NAME[x] for x in SYS]); ax.invert_yaxis()
        ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
        n = sum(1 for x in run(s, "noisy", SYS[0])["group"] if x == grp)
        ax.set_title(f"{GROUP_NAME[grp]} (n = {n})")
    handles = [plt.Rectangle((0, 0), 1, 1, color=CTX_COLOR[c]) for c in CTX]
    fig.legend(handles, [CTX_NAME[c] for c in CTX], frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.55, -0.1))
    fig.text(0.5, 1.0, "Which version of the question's paragraph the LLM received (noisy corpus)", ha="center", fontsize=9, color=TEXT)
    save(fig, "fig4_context_reaching_llm")


# ---------------------------------------------------------------- fig 5: EM by question group
def fig_groups():
    s = MAIN
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    w = 0.19
    for j in range(len(SYS)):
        r = run(s, "noisy", SYS[j])
        for g in range(3):
            em = [r["em"][i] for i in range(len(r["em"])) if r["group"][i] == GROUPS[g]]
            mean = 100 * np.mean(em) if em else 0
            x = g + (j - 1.5) * (w + 0.02)
            ax.bar(x, mean, w, color=COLOR[SYS[j]], label=NAME[SYS[j]] if g == 0 else None, zorder=2)
            ax.text(x, mean + 1, f"{mean:.0f}", ha="center", va="bottom", fontsize=6.5, color=TEXT)
    ns = [sum(1 for x in run(s, "noisy", SYS[0])["group"] if x == g) for g in GROUPS]
    ax.set_xticks(range(3), [f"{GROUP_NAME[GROUPS[g]]}\n(n = {ns[g]})" for g in range(3)])
    ax.set_ylabel("Exact match (%)"); ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.text(0.5, -0.09, "Noisy corpus, " + note(s), ha="center", fontsize=7.5, color=MUTED)
    save(fig, "fig5_em_by_group")


# ---------------------------------------------------------------- fig 6: pairwise detection
def fig_detection():
    pr = MAIN["pairs"]
    cls = pr["classes"]
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.8), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax, w = axes[0], 0.36
    for k, (key, name, col) in enumerate([("simonly", "Similarity only", COLOR["simdedup"]), ("filter", "MiniLM + NLI judge", COLOR["filter"])]):
        f1s = [pr[key]["per_class"][c]["f1"] for c in range(3)] + [pr[key]["macro_f1"]]
        for c in range(4):
            x = c + (k - 0.5) * (w + 0.03)
            ax.bar(x, f1s[c], w, color=col, label=name if c == 0 else None, zorder=2)
            ax.text(x, f1s[c] + 0.02, f"{f1s[c]:.2f}", ha="center", va="bottom", fontsize=6, color=TEXT)
    ax.set_xticks(range(4), ["dup.", "contra.", "diff.", "macro"])
    ax.set_ylim(0, 1.15); ax.set_ylabel("F1"); ax.set_title("Per-class F1")
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    for m, (key, name) in enumerate([("filter", "MiniLM + NLI judge"), ("simonly", "Similarity only")]):
        cm = np.array(pr[key]["cm"]); ax = axes[m + 1]
        ax.imshow(cm, cmap="Blues", vmin=0)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else TEXT)
        short = ["dup.", "contra.", "diff."]
        ax.set_xticks(range(3), short); ax.set_yticks(range(3), short)
        ax.set_xlabel("predicted"); ax.set_ylabel("true" if m == 0 else "")
        ax.set_title(name)
        for sp in ax.spines.values(): sp.set_visible(False)
    fig.text(0.5, -0.1, f"{pr['n']} labelled passage pairs (test split), noise {MAIN['noise_target']:.0%}", ha="center", fontsize=7.5, color=MUTED)
    plt.tight_layout()
    save(fig, "fig6_detection")


# ---------------------------------------------------------------- fig 7: LLM accuracy given what it received
def fig_acc_given_context():
    s = MAIN
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    vals = []
    for c in range(len(CTX)):
        em = []
        for sy in SYS:                                  # pooled over the 4 systems: it measures the LLM, not the filter
            r = run(s, "noisy", sy)
            em += [r["em"][i] for i in range(len(r["em"])) if r["group"][i] != "other" and r["ctx"][i] == CTX[c]]
        mean, lo, hi = ci(em)
        vals.append(mean)
        ax.bar(c, mean, 0.6, color=CTX_COLOR[CTX[c]], zorder=2)
        if em: ax.errorbar(c, mean, [[mean - lo], [hi - mean]], color="#444444", lw=0.8, capsize=2, zorder=3)
        ax.text(c, (hi if em else 0) + 1.5, f"{mean:.0f}%", ha="center", va="bottom", fontsize=7.5, color=TEXT)
        vals.append(len(em))
    ax.set_xticks(range(len(CTX)), [f"{CTX_NAME[CTX[c]]}\n(n = {vals[2 * c + 1]})" for c in range(len(CTX))])
    ax.set_ylabel("Exact match (%)"); ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.set_title("How often the LLM answers correctly, by which version it received")
    fig.text(0.5, -0.1, "Questions whose paragraph has a planted lie, noisy corpus, pooled over the 4 systems; "
             f"noise {s['noise_target']:.0%}; error bars = 95% bootstrap CI", ha="center", fontsize=7, color=MUTED)
    save(fig, "fig7_accuracy_given_context")


# ---------------------------------------------------------------- fig 8: threshold tuning grid
def fig_tuning():
    g = MAIN["grid"]
    ms, ns = sorted({x["match"] for x in g}), sorted({x["nli"] for x in g})
    m = np.zeros((len(ms), len(ns)))
    for x in g: m[ms.index(x["match"]), ns.index(x["nli"])] = x["macro_f1"]
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    ax.imshow(m, cmap="Blues", vmin=m.min() - 0.02, vmax=m.max(), origin="lower")
    t = MAIN["tuned"]
    for i in range(len(ms)):
        for j in range(len(ns)):
            best = ms[i] == t["match"] and ns[j] == t["nli"]
            ax.text(j, i, f"{m[i, j]:.3f}", ha="center", va="center", fontsize=8, weight="bold" if best else "normal",
                    color="white" if m[i, j] > (m.min() + m.max()) / 2 else TEXT)
            if best: ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=TEXT, lw=1.5))
    ax.set_xticks(range(len(ns)), [f"{x}" for x in ns]); ax.set_yticks(range(len(ms)), [f"{x}" for x in ms])
    ax.set_xlabel("NLI contradiction probability threshold"); ax.set_ylabel("Sentence match similarity threshold")
    ax.set_title("Macro-F1 on tuning pairs")
    for sp in ax.spines.values(): sp.set_visible(False)
    fig.text(0.5, -0.06, f"Boxed = chosen (match {t['match']}, NLI {t['nli']}); tuning questions are separate from test",
             ha="center", fontsize=7, color=MUTED)
    save(fig, "fig8_threshold_tuning")


# ---------------------------------------------------------------- fig 9: conflict warnings
def fig_warnings():
    s = MAIN
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    cats = ["Noisy corpus:\ncorrect warnings", "Noisy corpus:\nfalse alarms", "Clean corpus:\nfalse alarms"]
    w = 0.34
    for k, sy in enumerate(("filter", "vote")):
        n, c = run(s, "noisy", sy), run(s, "clean", sy)
        vals = [n["true_flags"], n["flagged"] - n["true_flags"], c["flagged"]]
        for i in range(3):
            x = i + (k - 0.5) * (w + 0.03)
            ax.bar(x, vals[i], w, color=COLOR[sy], label=NAME[sy] if i == 0 else None, zorder=2)
            ax.text(x, vals[i] + 4, str(vals[i]), ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.set_xticks(range(3), cats); ax.set_ylabel(f"Questions (of {s['n_test']})"); ax.set_ylim(0, s["n_test"] * 1.1)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Conflict warnings shown to the user")
    fig.text(0.5, -0.1, f"{note(s)}. Clean corpus has no planted lies, so every warning there is a false alarm.",
             ha="center", fontsize=7, color=MUTED)
    save(fig, "fig9_warnings")


# ---------------------------------------------------------------- fig 10: answers fixed vs broken vs Normal RAG
def fig_fixed_broken():
    s = MAIN
    rows = [m for m in s["mcnemar"] if m["corpus"] == "noisy" and m["a"] == "normal"]
    fig, ax = plt.subplots(figsize=(5.6, 2.2))
    for i in range(len(rows)):
        m = rows[i]
        ax.barh(i, -m["a_only"], 0.55, color="#ec4647", zorder=2, label="Broken (Normal RAG right, system wrong)" if i == 0 else None)
        ax.barh(i, m["b_only"], 0.55, color="#008a17", zorder=2, label="Fixed (Normal RAG wrong, system right)" if i == 0 else None)
        ax.text(-m["a_only"] - 0.6, i, str(m["a_only"]), ha="right", va="center", fontsize=7.5, color=TEXT)
        ax.text(m["b_only"] + 0.6, i, f"{m['b_only']}   (p = {m['p']:.2f})", ha="left", va="center", fontsize=7.5, color=TEXT)
    ax.set_yticks(range(len(rows)), [NAME[m["b"]] for m in rows]); ax.invert_yaxis()
    top = max(max(m["a_only"], m["b_only"]) for m in rows)
    ax.set_xlim(-top - 4, top + 12); ax.axvline(0, color="#999999", lw=0.8)
    ticks = list(range(-10 * (top // 10), 10 * (top // 10) + 1, 10))
    ax.set_xticks(ticks, [str(abs(t)) for t in ticks]); ax.set_xlabel("Questions")
    ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.4, 1.22), fontsize=7)
    fig.text(0.5, -0.12, f"Noisy corpus, {note(s)}; p = McNemar exact test", ha="center", fontsize=7, color=MUTED)
    save(fig, "fig10_fixed_vs_broken")


# ---------------------------------------------------------------- fig 11: time per question
def fig_runtime():
    s = MAIN
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    w = 0.19
    for j in range(len(SYS)):
        for c in range(2):
            v = run(s, ["clean", "noisy"][c], SYS[j])["sec"]
            x = c + (j - 1.5) * (w + 0.02)
            ax.bar(x, v, w, color=COLOR[SYS[j]], label=NAME[SYS[j]] if c == 0 else None, zorder=2)
            ax.text(x, v + 0.12, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, color=TEXT)
    ax.set_xticks([0, 1], ["Clean corpus", "Noisy corpus"]); ax.set_ylabel("Seconds per question")
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.set_ylim(0, max(run(s, c, sy)["sec"] for c in ("clean", "noisy") for sy in SYS) * 1.35)
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=7)
    fig.text(0.5, -0.07, "Retrieval + filter + generation, CPU only; " + note(s), ha="center", fontsize=7, color=MUTED)
    save(fig, "fig11_runtime")


# ---------------------------------------------------------------- tables (markdown + LaTeX)
def tables():
    md, tex = [], []

    def add(title, head, rows, cap):
        md.extend([f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                  + ["| " + " | ".join(r) + " |" for r in rows] + ["", cap, ""])
        esc = lambda t: re.sub(r"([%&_#])", r"\\\1", t).replace("±", r"$\pm$").replace("–", "--")
        tex.extend([r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{" + "l" * 1 + "r" * (len(head) - 1) + "}", r"\toprule",
                    " & ".join(esc(h) for h in head) + r" \\", r"\midrule"]
                   + [" & ".join(esc(c) for c in r) + r" \\" for r in rows]
                   + [r"\bottomrule", r"\end{tabular}", r"\caption{" + esc(title + ". " + cap) + "}", r"\end{table}", ""])

    s = MAIN
    rows = []
    for c in ["clean", "noisy"]:
        for sy in SYS:
            r = run(s, c, sy)
            em, elo, ehi = ci(r["em"]); f, flo, fhi = ci(r["f1"])
            mine = sy in ("filter", "vote")
            rows.append([c, NAME[sy], f"{em:.1f} [{elo:.1f}, {ehi:.1f}]", f"{f:.1f} [{flo:.1f}, {fhi:.1f}]",
                         str(r["flagged"]) if mine else "–", str(r["true_flags"]) if mine else "–",
                         str(r["flagged"] - r["true_flags"]) if mine else "–"])
    add(f"Table 1: End-to-end results (noise {s['noise_target']:.0%})",
        ["Corpus", "System", "EM [95% CI]", "F1 [95% CI]", "Flagged", "True flags", "False alarms"], rows,
        f"{note(s)}. CI = percentile bootstrap, 2000 resamples.")

    rows = [[f"{r['a_only']} / {r['b_only']}", f"{r['p']:.3f}"] for r in s["mcnemar"]]
    rows = [[m["corpus"], f"{NAME[m['a']]} vs {NAME[m['b']]}"] + rows[i] for i, m in enumerate(s["mcnemar"])]
    add("Table 2: McNemar exact test on exact match", ["Corpus", "A vs B", "A only / B only correct", "p"], rows, note(s) + ".")

    if len(LEVELS) > 1:
        rows = []
        for sy in SYS:
            cells = []
            for l in LEVELS:
                em, lo, hi = ci(run(RUNS[l], "noisy", sy)["em"])
                cells.append(f"{em:.1f} [{lo:.1f}, {hi:.1f}]")
            rows.append([NAME[sy]] + cells)
        add("Table 3: Exact match on the noisy corpus by noise level", ["System"] + [f"{l:.0%} noise" for l in LEVELS], rows,
            f"{MAIN['n_test']} test questions per level; noise reached: "
            + ", ".join(f"{RUNS[l]['noise_reached']:.1%}" for l in LEVELS) + ".")
        rows = []
        for sy in ("filter", "vote"):
            for l in LEVELS:
                n, c = run(RUNS[l], "noisy", sy), run(RUNS[l], "clean", sy)
                prec = n["true_flags"] / n["flagged"] if n["flagged"] else 0
                rows.append([NAME[sy], f"{l:.0%}", str(n["flagged"]), str(n["true_flags"]), f"{prec:.2f}", str(c["flagged"])])
        add("Table 4: Conflict warnings", ["System", "Noise", "Flagged (noisy)", "True flags", "Precision", "Flagged (clean, all false)"], rows,
            "A true flag names a pair of passages from the same paragraph on opposite sides of a planted contradiction.")

    pr = s["pairs"]
    rows = []
    for c in range(3):
        a, b = pr["filter"]["per_class"][c], pr["simonly"]["per_class"][c]
        rows.append([pr["classes"][c], f"{a['p']:.3f}", f"{a['r']:.3f}", f"{a['f1']:.3f}", f"{b['p']:.3f}", f"{b['r']:.3f}", f"{b['f1']:.3f}"])
    rows.append(["macro", "", "", f"{pr['filter']['macro_f1']:.3f}", "", "", f"{pr['simonly']['macro_f1']:.3f}"])
    add("Table 5: Pairwise detection", ["Class", "Judge P", "Judge R", "Judge F1", "Sim-only P", "Sim-only R", "Sim-only F1"], rows,
        f"{pr['n']} labelled pairs; thresholds tuned on separate questions: sentence match >= {s['tuned']['match']}, NLI >= {s['tuned']['nli']}.")

    open(f"{FIG}/tables.md", "w", encoding="utf-8").write("\n".join(md))
    open(f"{FIG}/tables.tex", "w", encoding="utf-8").write("% needs \\usepackage{booktabs}\n" + "\n".join(tex))
    print(f"  {FIG}/tables.md / tables.tex")


print(f"Noise levels found: {', '.join(f'{l:.0%}' for l in LEVELS)} (headline: {MAIN['noise_target']:.0%})")
fig_method(); fig_main(); fig_noise(); fig_context(); fig_groups(); fig_detection()
fig_acc_given_context(); fig_tuning(); fig_warnings(); fig_fixed_broken(); fig_runtime(); tables()
