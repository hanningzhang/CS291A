"""
Statistics on our per-query results (outputs/.../perquery.csv), written to results/analysis.md:

1. Reproduction: per collection, a query-bootstrap 95% CI of our nDCG@10 and whether the paper's value lies inside;
   the paper's three paired t-tests per backbone (Holm over our 7 collections, alpha 0.05):
     * reranker fine-tune vs the decision fine-tune (Kev mode) with the better 7-collection mean,
     † that decision fine-tune vs the untuned model,
     ‡ Kev joint vs isolated.
2. Extension: per system and dataset, task-specific question/instruction minus the paper's one (paired t-test).

  python analysis.py --outputs <cdm outputs dir> --paper <paper results.csv> --out <CS291A>/results/analysis.md
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

REPRO = ["dl19", "dl20", "dl21", "dl22", "dl23", "trec-covid", "nfcorpus", "scifact", "touche", "dbpedia"]
LABEL = {"dl19": "DL19", "dl20": "DL20", "dl21": "DL21", "dl22": "DL22", "dl23": "DL23", "trec-covid": "COVID",
         "nfcorpus": "NFC", "scifact": "SciF", "touche": "Touché", "dbpedia": "DBP"}
SYSTEM_ONE = ("kev-", "clef", "jev-", "laya")
EXT = ["nq", "hotpotqa", "fiqa", "arguana", "quora", "scidocs", "fever", "climate-fever"] + [
    f"cqadupstack-{f}" for f in ("android", "english", "gaming", "gis", "mathematica", "physics", "programmers",
                                 "stats", "tex", "unix", "webmasters", "wordpress")]
TASK_Q = {"arguana": "counter", "quora": "duplicate", "fever": "evidence", "climate-fever": "evidence",
          "scidocs": "cited", **{d: "duplicate" for d in EXT if d.startswith("cqadupstack")}}
SAMPLE = {d: (100 if d.startswith("cqadupstack") else 500) for d in EXT}


def perquery(outputs, dataset, system, phrasing, subset=""):
    fs = "official-d100" if dataset in ("dl21", "dl22", "dl23") else "bm25-d100"
    p = os.path.join(outputs, dataset, fs, system, phrasing, *([subset] if subset else []), "perquery.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p, dtype={"qid": str}).set_index("qid")
    return df["nDCG@10"]


def holm(pvals):
    """Holm step-down: dict key -> rejected?"""
    items = sorted((p, k) for k, p in pvals.items() if p == p)
    out, m = {}, len(items)
    for i, (p, k) in enumerate(items):
        if p <= 0.05 / (m - i):
            out[k] = True
        else:
            for _, k2 in items[i:]:
                out[k2] = False
            break
    return out


def paired(a, b):
    j = a.index.intersection(b.index)
    if len(j) < 2:
        return float("nan"), float("nan")
    d = (a[j] - b[j]).to_numpy()
    if np.allclose(d, 0):
        return 0.0, 1.0
    return float(d.mean() * 100), float(stats.ttest_rel(a[j], b[j]).pvalue)


def boot_ci(x, n=10000, seed=42):
    rng = np.random.default_rng(seed)
    v = x.to_numpy()
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return 100 * np.percentile(means, 2.5), 100 * np.percentile(means, 97.5)


def _paper_row(paper, system, phrasing, d):
    r = paper[(paper.job == "rerank") & (paper.system == system) & (paper.dataset == d) & (paper.phrasing == phrasing)
              & (paper.first_stage.isin(["bm25-d100", "official-d100"])) & (paper.variant == "") & (paper.subset == "")]
    return 100 * float(r.iloc[0]["nDCG@10"]) if len(r) else float("nan")


ROWS = [("qwen3-0.6b-prompted-answer", "none", "Qwen3-0.6B"), ("kev-0.6b-joint", "answer", "Kev-0.6B joint"),
        ("kev-0.6b-isolated", "answer", "Kev-0.6B isolated"), ("qwen3-reranker-0.6b", "none", "Qwen3-Reranker-0.6B"),
        ("qwen3-8b-prompted-answer", "none", "Qwen3-8B"), ("kev-8b-joint", "answer", "Kev-8B joint"),
        ("kev-8b-isolated", "answer", "Kev-8B isolated"), ("qwen3-reranker-8b", "none", "Qwen3-Reranker-8B"),
        ("qwen3.5-0.8b-prompted-answer", "none", "Qwen3.5-0.8B"), ("kev-0.8b-joint", "answer", "Kev-0.8B joint"),
        ("kev-0.8b-isolated", "answer", "Kev-0.8B isolated"), ("prism-0.8b", "none", "Prism-0.8B"),
        ("qwen3.5-4b-prompted-answer", "none", "Qwen3.5-4B"), ("kev-4b-joint", "answer", "Kev-4B joint"),
        ("kev-4b-isolated", "answer", "Kev-4B isolated"), ("prism-4b", "none", "Prism-4B"),
        ("qwen3.5-9b-prompted-answer", "none", "Qwen3.5-9B"), ("kev-9b-joint", "answer", "Kev-9B joint"),
        ("kev-9b-isolated", "answer", "Kev-9B isolated"), ("clef-flash-joint", "answer", "Clef-Flash joint"),
        ("clef-flash-isolated", "answer", "Clef-Flash isolated"), ("prism-9b", "none", "Prism-9B"),
        ("qwen3.8-27b-prompted-answer", "none", "Qwen3.8-27B"), ("kev-27b-joint", "answer", "Kev-27B joint"),
        ("kev-27b-isolated", "answer", "Kev-27B isolated"),
        ("clef-joint", "answer", "Clef (27B) joint"), ("clef-isolated", "answer", "Clef (27B) isolated"),
        ("qwen3-0.6b-prompted", "none", "Qwen3-0.6B, S1Rank q."), ("kev-0.6b-joint", "s1rank", "Kev-0.6B joint, S1Rank q."),
        ("kev-0.6b-isolated", "s1rank", "Kev-0.6B isolated, S1Rank q."), ("qwen3-8b-prompted", "none", "Qwen3-8B, S1Rank q."),
        ("kev-8b-joint", "s1rank", "Kev-8B joint, S1Rank q."), ("kev-8b-isolated", "s1rank", "Kev-8B isolated, S1Rank q."),
        ("qwen3.5-0.8b-prompted", "none", "Qwen3.5-0.8B, S1Rank q."),
        ("kev-0.8b-joint", "s1rank", "Kev-0.8B joint, S1Rank q."),
        ("kev-0.8b-isolated", "s1rank", "Kev-0.8B isolated, S1Rank q."),
        ("qwen3.5-4b-prompted", "none", "Qwen3.5-4B, S1Rank q."),
        ("kev-4b-joint", "s1rank", "Kev-4B joint, S1Rank q."),
        ("kev-4b-isolated", "s1rank", "Kev-4B isolated, S1Rank q."),
        ("qwen3.5-9b-prompted", "none", "Qwen3.5-9B, S1Rank q."),
        ("kev-9b-joint", "s1rank", "Kev-9B joint, S1Rank q."),
        ("kev-9b-isolated", "s1rank", "Kev-9B isolated, S1Rank q."),
        ("clef-flash-joint", "s1rank", "Clef-Flash joint, S1Rank q."),
        ("clef-flash-isolated", "s1rank", "Clef-Flash isolated, S1Rank q."),
        ("qwen3.8-27b-prompted", "none", "Qwen3.8-27B, S1Rank q."),
        ("kev-27b-joint", "s1rank", "Kev-27B joint, S1Rank q."),
        ("kev-27b-isolated", "s1rank", "Kev-27B isolated, S1Rank q."),
        ("clef-joint", "s1rank", "Clef (27B) joint, S1Rank q."),
        ("clef-isolated", "s1rank", "Clef (27B) isolated, S1Rank q.")]


def reproduction(outputs, paper):
    lines = ["## Reproduction: bootstrap 95% CI of our nDCG@10 (×100); ✓ = paper value inside the CI", ""]
    lines += ["| System | " + " | ".join(LABEL[d] for d in REPRO) + " |", "|---" * (len(REPRO) + 1) + "|"]
    inside = total = 0
    for system, phrasing, label in ROWS:
        paper_phr = phrasing if system.startswith(SYSTEM_ONE) else ("s1rank" if system.endswith("-prompted") else "none")
        cells = []
        for d in REPRO:
            x = perquery(outputs, d, system, phrasing)
            if x is None:
                cells.append("–")
                continue
            lo, hi = boot_ci(x)
            pv = _paper_row(paper, system, phrasing, d)
            if pv != pv:
                pv = _paper_row(paper, system, paper_phr, d)
            ok = lo <= pv <= hi if pv == pv else None
            total += ok is not None
            inside += bool(ok)
            cells.append(f"{100 * x.mean():.1f} [{lo:.1f}, {hi:.1f}]" + (" ✓" if ok else (" ✗" if ok is False else "")))
        if any(c != "–" for c in cells):
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", f"Paper value inside our 95% CI: {inside} of {total} cells.", ""]
    return lines + significance_check(outputs, paper)


def significance_check(outputs, paper):
    """Recompute every paired t-test the paper released (paper's question, Holm over 10 collections) on our runs."""
    sig = paper[paper.job == "significance"]
    groups = {}
    for _, r in sig.iterrows():
        other = r["sig_other"]
        # variant "vs-<other>@<its question>" or "vs-<other>" (S1Rank's question for a System One model)
        o_q = r["variant"].split("@", 1)[1] if "@" in r["variant"] else "s1rank"
        key = (r["system"], r["phrasing"], other, o_q, r["sig_comparison"])
        groups.setdefault(key, []).append(r)
    rows, agree, n, max_dt, disagree = [], 0, 0, 0.0, []
    by_q = {}
    for (system, phr, other, o_q, comp), rs in sorted(groups.items()):
        a_phr = phr if system.startswith(SYSTEM_ONE) else "none"
        o_phr = o_q if other.startswith(SYSTEM_ONE) else "none"
        question = "S1Rank's" if (phr == "s1rank" or o_q == "s1rank") else "paper's"
        res, paper_rej, paper_t = {}, {}, {}
        for r in rs:
            d = r["dataset"]
            a, b = perquery(outputs, d, system, a_phr), perquery(outputs, d, other, o_phr)
            if a is None or b is None:
                continue
            j = a.index.intersection(b.index)
            t, p = stats.ttest_rel(a[j], b[j]) if len(j) > 1 and not np.allclose(a[j], b[j]) else (0.0, 1.0)
            res[d] = (float(t), float(p))
            paper_rej[d] = r["sig_holm"] in ("1", "True", "true")
            paper_t[d] = float(r["sig_t"])
        if len(res) < len(rs):  # only complete groups (Holm needs all 10 collections)
            continue
        rej = holm({d: p for d, (_, p) in res.items()})
        for d in res:
            n += 1
            same = bool(rej.get(d)) == paper_rej[d]
            agree += same
            by_q.setdefault(question, [0, 0])
            by_q[question][0] += same
            by_q[question][1] += 1
            dt = abs(res[d][0] - paper_t[d])
            max_dt = max(max_dt, dt)
            if not same:
                disagree.append(f"{system} vs {other} ({comp}) on {LABEL.get(d, d)}: ours t = {res[d][0]:.2f}, "
                                f"paper t = {paper_t[d]:.2f}")
        rows.append(f"| {system} vs {other} ({question} q.) | {comp} | {sum(rej.values())} | {sum(paper_rej.values())} | "
                    f"{max(abs(res[d][0] - paper_t[d]) for d in res):.2f} |")
    total_released = len(sig)
    lines = ["## Reproduction: the paper's paired t-tests (Holm over 10 collections)", "",
             "Every test the paper released (results.csv, job = significance) whose two systems we reran, "
             "recomputed on our per-query nDCG@10 (the paper released 430 decisions in total, incl. S1Rank-question and Jev "
             "tests).", "",
             f"**{agree} of {n} test decisions agree with the paper; largest |t(ours) − t(paper)| = {max_dt:.2f}.** "
             + "; ".join(f"{q} question: {a} of {m}" for q, (a, m) in sorted(by_q.items()))
             + f". The paper released {total_released} decisions; the rest involve systems we could not run "
               "(Jev, the authors' own fine-tunes).", "",
             "| Pair | Comparison | significant (ours, of 10) | significant (paper, of 10) | max abs Δt |",
             "|---|---|---|---|---|", *rows, ""]
    if disagree:
        lines += ["Disagreements:", "", *[f"- {x}" for x in disagree], ""]
    return lines


def extension(outputs):
    lines = ["## Extension: task-specific minus the paper's question/instruction (nDCG@10 ×100, paired t-test)", "",
             "Datasets where the task question equals the paper's one (NQ, HotpotQA, FiQA for the question-based "
             "systems) are omitted. * = p < 0.05 (uncorrected).", ""]
    pairs = [("Qwen3-0.6B", ("qwen3-0.6b-prompted-answer", "none"), ("qwen3-0.6b-prompted-task", "none"), True),
             ("Qwen3-8B", ("qwen3-8b-prompted-answer", "none"), ("qwen3-8b-prompted-task", "none"), True),
             ("Kev-0.6B isolated", ("kev-0.6b-isolated", "answer"), ("kev-0.6b-isolated", None), True),
             ("Kev-8B isolated", ("kev-8b-isolated", "answer"), ("kev-8b-isolated", None), True),
             ("Qwen3-Reranker-0.6B", ("qwen3-reranker-0.6b", "none"), ("qwen3-reranker-0.6b-task", "none"), False),
             ("Qwen3-Reranker-8B", ("qwen3-reranker-8b", "none"), ("qwen3-reranker-8b-task", "none"), False)]
    cols = ["nq", "hotpotqa", "fiqa", "arguana", "quora", "scidocs", "fever", "climate-fever", "cqadupstack"]
    lines += ["| System | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for label, (s0, p0), (s1, p1), question_based in pairs:
        cells = []
        for c in cols:
            ds = [d for d in EXT if d == c or (c == "cqadupstack" and d.startswith("cqadupstack"))]
            if question_based and c in ("nq", "hotpotqa", "fiqa"):
                cells.append("=")
                continue
            a_all, b_all = [], []
            for d in ds:
                a = perquery(outputs, d, s0, p0, f"s{SAMPLE[d]}")
                b = perquery(outputs, d, s1, p1 or TASK_Q.get(d, "answer"), f"s{SAMPLE[d]}")
                if a is None or b is None:
                    a_all = None
                    break
                j = a.index.intersection(b.index)
                a_all.append(a[j])
                b_all.append(b[j])
            if a_all is None:
                cells.append("–")
                continue
            a, b = pd.concat(a_all), pd.concat(b_all)
            dm, p = 100 * float((b - a).mean()), float(stats.ttest_rel(b, a).pvalue) if len(a) > 1 else float("nan")
            cells.append(f"{dm:+.1f}" + ("*" if p == p and p < 0.05 else ""))
        if any(c not in ("–", "=") for c in cells):
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def extension_claims(outputs):
    """The paper's comparisons on the extension sets (paper's question / web-search instruction, sampled queries)."""
    cols = ["nq", "hotpotqa", "fiqa", "arguana", "quora", "scidocs", "fever", "climate-fever", "cqadupstack"]
    lines = ["## Extension: the paper's comparisons on the new sets (paper's question; Δ ×100, Holm over 9 sets)", ""]

    def get(system, phrasing, c):
        ds = [d for d in EXT if d == c or (c == "cqadupstack" and d.startswith("cqadupstack"))]
        parts = [perquery(outputs, d, system, phrasing, f"s{SAMPLE[d]}") for d in ds]
        if any(p is None for p in parts):
            return None
        return pd.concat([p.rename(lambda q, d=d: f"{d}:{q}") for p, d in zip(parts, ds)])

    backbones = [("0.6b", "Qwen3-0.6B", "qwen3-reranker-0.6b", "qwen3-0.6b-prompted-answer"),
                 ("8b", "Qwen3-8B", "qwen3-reranker-8b", "qwen3-8b-prompted-answer"),
                 ("0.8b", "Qwen3.5-0.8B", "prism-0.8b", "qwen3.5-0.8b-prompted-answer"),
                 ("4b", "Qwen3.5-4B", "prism-4b", "qwen3.5-4b-prompted-answer"),
                 ("9b", "Qwen3.5-9B", "prism-9b", "qwen3.5-9b-prompted-answer")]
    for b, bname, rr, un in backbones:
        tests = {
            "∗ reranker − Kev isolated": ((rr, "none"), (f"kev-{b}-isolated", "answer")),
            "† Kev isolated − untuned": ((f"kev-{b}-isolated", "answer"), (un, "none")),
            "‡ Kev joint − isolated": ((f"kev-{b}-joint", "answer"), (f"kev-{b}-isolated", "answer")),
        }
        rows = []
        for name, (x, y) in tests.items():
            res = {}
            for c in cols:
                a, bb = get(*x, c), get(*y, c)
                res[c] = paired(a, bb) if a is not None and bb is not None else (float("nan"), float("nan"))
            if all(dm != dm for dm, _ in res.values()):
                continue
            rej = holm({c: p for c, (_, p) in res.items()})
            cells = [(f"**{dm:+.1f}**" if rej.get(c) else f"{dm:+.1f}") if dm == dm else "–" for c, (dm, _) in res.items()]
            rows.append(f"| {name} | " + " | ".join(cells) + f" | {sum(rej.values())}/{sum(1 for v in res.values() if v[0] == v[0])} |")
        if rows:
            lines += [f"**{bname}**", "", "| Test | " + " | ".join(cols) + " | significant |",
                      "|---" * (len(cols) + 2) + "|", *rows, ""]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--paper", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    paper = pd.read_csv(a.paper, dtype=str, keep_default_na=False)
    lines = reproduction(a.outputs, paper) + [""] + extension_claims(a.outputs) + [""] + extension(a.outputs)
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
