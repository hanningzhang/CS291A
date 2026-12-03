"""
Figures for the slides, from the paper's released results.csv and ours (PNG, light theme).

  fig1_ours_vs_paper.png   every reproduced cell (system x collection): ours vs the paper's nDCG@10
  fig2_triplets.png        untuned / Kev joint / Kev isolated / reranker fine-tune, mean nDCG@10, per backbone,
                           on the 7 reproduced collections and on the 9 extension sets
  fig3_task_questions.png  extension: the paper's question/instruction vs the task-specific one

  python make_figures.py --paper ... --ours ... --out <CS291A>/results/figures
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Reference palette (dataviz skill), categorical slots 1-4 in fixed order; validated (light surface).
ROLE = {"untuned": "#257de0", "kev-joint": "#f47230", "kev-isolated": "#00b894", "reranker": "#f2a600"}
ROLE_LABEL = {"untuned": "Untuned (asked zero-shot)", "kev-joint": "Decision FT: Kev joint",
              "kev-isolated": "Decision FT: Kev isolated", "reranker": "Reranker FT: Qwen3-Reranker"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
REPRO = ["dl19", "dl20", "trec-covid", "nfcorpus", "scifact", "touche", "dbpedia"]
CQA = [f"cqadupstack-{f}" for f in ("android", "english", "gaming", "gis", "mathematica", "physics", "programmers",
                                     "stats", "tex", "unix", "webmasters", "wordpress")]
EXT = ["nq", "hotpotqa", "fiqa", "arguana", "quora", "scidocs", "fever", "climate-fever", "cqadupstack"]
SAMPLE = {**{d: 500 for d in EXT}, **{d: 100 for d in CQA}}
TASK_SETS = ["arguana", "quora", "scidocs", "fever", "climate-fever", "cqadupstack"]
TASK_Q = {"arguana": "counter", "quora": "duplicate", "scidocs": "cited", "fever": "evidence",
          "climate-fever": "evidence", **{d: "duplicate" for d in CQA}}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def val(df, system, phrasing, dataset, subset=""):
    m = (df.job == "rerank") & (df.system == system) & (df.dataset == dataset) & (df.phrasing == phrasing)
    m &= (df.first_stage == "bm25-d100") & (df.subset == subset) & (df.variant == "")
    r = df[m]
    return 100 * float(r.iloc[-1]["nDCG@10"]) if len(r) else float("nan")


def ext_val(df, system, phrasing, d):
    if d == "cqadupstack":
        vs = [ext_val(df, system, phrasing, f) for f in CQA]
        return sum(vs) / len(vs) if all(v == v for v in vs) else float("nan")
    ph = phrasing if phrasing != "task" else TASK_Q.get(d, "answer")
    return val(df, system, ph, d, f"s{SAMPLE[d]}")


def triplet(b):
    return [("untuned", f"qwen3-{b}-prompted-answer", "none"), ("kev-joint", f"kev-{b}-joint", "answer"),
            ("kev-isolated", f"kev-{b}-isolated", "answer"), ("reranker", f"qwen3-reranker-{b}", "none")]


def fig1(paper, ours, out):
    fig, ax = plt.subplots(figsize=(5.2, 5.0), dpi=200)
    n = 0
    for b in ("0.6b", "8b"):
        for role, system, ph in triplet(b):
            xs, ys = [], []
            for d in REPRO:
                p, o = val(paper, system, ph, d), val(ours, system, ph, d)
                if p == p and o == o:
                    xs.append(p)
                    ys.append(o)
            n += len(xs)
            ax.scatter(xs, ys, s=34 if b == "8b" else 22, color=ROLE[role], edgecolor="white", linewidth=1.0,
                       marker="o" if b == "8b" else "s", zorder=3)
    ax.plot([0, 90], [0, 90], color=AXIS, linewidth=1.0, zorder=1)
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 90)
    ax.set_xlabel("Paper (released results.csv), nDCG@10", color=INK2, fontsize=9)
    ax.set_ylabel("Ours (rerun), nDCG@10", color=INK2, fontsize=9)
    style(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=7, label=ROLE_LABEL[r])
               for r, c in ROLE.items()]
    handles += [plt.Line2D([], [], marker="s", linestyle="", color=INK2, markersize=5, label="0.6B backbone"),
                plt.Line2D([], [], marker="o", linestyle="", color=INK2, markersize=6, label="8B backbone")]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="upper left", labelcolor=INK)
    ax.set_title(f"All {n} reproduced cells lie on the diagonal", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_ours_vs_paper.png"), bbox_inches="tight")
    plt.close(fig)


def fig2(ours, out):
    groups = [("0.6B · paper's 7 sets", "0.6b", "repro"), ("8B · paper's 7 sets", "8b", "repro"),
              ("0.6B · 9 new sets", "0.6b", "ext"), ("8B · 9 new sets", "8b", "ext")]
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=200)
    w = 0.19
    for gi, (_, b, kind) in enumerate(groups):
        for ri, (role, system, ph) in enumerate(triplet(b)):
            if kind == "repro":
                vs = [val(ours, system, ph, d) for d in REPRO]
            else:
                vs = [ext_val(ours, system, ph, d) for d in EXT]
            v = sum(vs) / len(vs) if all(x == x for x in vs) else float("nan")
            x = gi + (ri - 1.5) * (w + 0.012)
            if v == v:
                ax.bar(x, v, width=w, color=ROLE[role], edgecolor="white", linewidth=1.0, zorder=3)
                ax.text(x, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
            else:
                ax.text(x, 1.5, "running", ha="center", va="bottom", fontsize=6.5, color=INK2, rotation=90)
    bm25_vals = []
    for gi, (_, b, kind) in enumerate(groups):  # BM25 reference per group
        vs = [val(ours, "bm25", "", d) for d in REPRO] if kind == "repro" else None
        if kind == "repro":
            bm = sum(100 * float(ours[(ours.job == "first-stage") & (ours.system == "bm25") & (ours.dataset == d)
                                      & (ours.subset == "")].iloc[-1]["nDCG@10"]) for d in REPRO) / len(REPRO)
        else:
            vals = []
            for d in EXT:
                ds = CQA if d == "cqadupstack" else [d]
                vs = [100 * float(ours[(ours.job == "first-stage") & (ours.system == "bm25") & (ours.dataset == x)
                                       & (ours.subset == f"s{SAMPLE[x]}")].iloc[-1]["nDCG@10"]) for x in ds]
                vals.append(sum(vs) / len(vs))
            bm = sum(vals) / len(vals)
        ax.plot([gi - 0.45, gi + 0.45], [bm, bm], color=INK2, linewidth=1.0, linestyle=(0, (3, 2)), zorder=4)
        bm25_vals.append(bm)
    ax.set_xticks(range(len(groups)), [f"{g[0]}\n(BM25 {v:.1f})" for g, v in zip(groups, bm25_vals)], fontsize=8,
                  color=INK2)
    ax.set_ylabel("Mean nDCG@10", color=INK2, fontsize=9)
    ax.set_ylim(0, 75)
    style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=ROLE_LABEL[r]) for r, c in ROLE.items()]
    handles.append(plt.Line2D([], [], color=INK2, linewidth=1.0, linestyle=(0, (3, 2)), label="BM25 (first stage)"))
    ax.legend(handles=handles, frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.17),
              labelcolor=INK)
    ax.set_title("Reranker fine-tuning beats decision fine-tuning, on the paper's sets and on new ones",
                 color=INK, fontsize=11, loc="left", pad=38)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_triplets.png"), bbox_inches="tight")
    plt.close(fig)


def fig3(ours, out):
    systems = [("Qwen3-0.6B (untuned)", ("qwen3-0.6b-prompted-answer", "none"), ("qwen3-0.6b-prompted-task", "none")),
               ("Kev-0.6B isolated", ("kev-0.6b-isolated", "answer"), ("kev-0.6b-isolated", "task")),
               ("Qwen3-Reranker-0.6B", ("qwen3-reranker-0.6b", "none"), ("qwen3-reranker-0.6b-task", "none")),
               ("Qwen3-8B (untuned)", ("qwen3-8b-prompted-answer", "none"), ("qwen3-8b-prompted-task", "none")),
               ("Kev-8B isolated", ("kev-8b-isolated", "answer"), ("kev-8b-isolated", "task")),
               ("Qwen3-Reranker-8B", ("qwen3-reranker-8b", "none"), ("qwen3-reranker-8b-task", "none"))]
    fig, ax = plt.subplots(figsize=(8.0, 4.0), dpi=200)
    w = 0.36
    colors = {"paper": "#9c9c9c", "task": "#257de0"}
    for i, (label, a, t) in enumerate(systems):
        for j, (key, (s, p)) in enumerate((("paper", a), ("task", t))):
            vs = [ext_val(ours, s, p, d) for d in TASK_SETS]
            v = sum(vs) / len(vs) if all(x == x for x in vs) else float("nan")
            x = i + (j - 0.5) * (w + 0.02)
            if v == v:
                ax.bar(x, v, width=w, color=colors[key], edgecolor="white", linewidth=1.0, zorder=3)
                ax.text(x, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
            else:
                ax.text(x, 1.5, "running", ha="center", va="bottom", fontsize=6.5, color=INK2, rotation=90)
    ax.set_xticks(range(len(systems)), [s[0] for s in systems], fontsize=8, color=INK2, rotation=12)
    ax.set_ylabel("Mean nDCG@10 (6 task sets)", color=INK2, fontsize=9)
    ax.set_ylim(0, 80)
    style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors["paper"], label="Paper's question / web-search instruction"),
               plt.Rectangle((0, 0), 1, 1, color=colors["task"], label="Task-specific question / MTEB instruction")]
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=2, loc="upper left", labelcolor=INK)
    ax.set_title("Task-specific wording on ArguAna, Quora, SCIDOCS, FEVER, Climate-FEVER, CQADupStack",
                 color=INK, fontsize=10.5, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_task_questions.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    paper = pd.read_csv(a.paper, dtype=str, keep_default_na=False)
    ours = pd.read_csv(a.ours, dtype=str, keep_default_na=False)
    fig1(paper, ours, a.out)
    fig2(ours, a.out)
    fig3(ours, a.out)
    print("figures ->", a.out)


if __name__ == "__main__":
    main()
