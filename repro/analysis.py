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

REPRO = ["dl19", "dl20", "trec-covid", "nfcorpus", "scifact", "touche", "dbpedia"]
LABEL = {"dl19": "DL19", "dl20": "DL20", "trec-covid": "COVID", "nfcorpus": "NFC", "scifact": "SciF",
         "touche": "Touché", "dbpedia": "DBP"}
EXT = ["nq", "hotpotqa", "fiqa", "arguana", "quora", "scidocs", "fever", "climate-fever"] + [
    f"cqadupstack-{f}" for f in ("android", "english", "gaming", "gis", "mathematica", "physics", "programmers",
                                 "stats", "tex", "unix", "webmasters", "wordpress")]
TASK_Q = {"arguana": "counter", "quora": "duplicate", "fever": "evidence", "climate-fever": "evidence",
          "scidocs": "cited", **{d: "duplicate" for d in EXT if d.startswith("cqadupstack")}}
SAMPLE = {d: (100 if d.startswith("cqadupstack") else 500) for d in EXT}


def perquery(outputs, dataset, system, phrasing, subset=""):
    p = os.path.join(outputs, dataset, "bm25-d100", system, phrasing, *([subset] if subset else []), "perquery.csv")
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


def reproduction(outputs, paper):
    lines = ["## Reproduction: bootstrap 95% CI of our nDCG@10 (×100); ✓ = paper value inside the CI", ""]
    systems = [("qwen3-0.6b-prompted-answer", "none", "Qwen3-0.6B"), ("kev-0.6b-joint", "answer", "Kev-0.6B joint"),
               ("kev-0.6b-isolated", "answer", "Kev-0.6B isolated"), ("qwen3-reranker-0.6b", "none", "Qwen3-Reranker-0.6B"),
               ("qwen3-8b-prompted-answer", "none", "Qwen3-8B"), ("kev-8b-joint", "answer", "Kev-8B joint"),
               ("kev-8b-isolated", "answer", "Kev-8B isolated"), ("qwen3-reranker-8b", "none", "Qwen3-Reranker-8B"),
               ("qwen3-0.6b-prompted", "none", "Qwen3-0.6B, S1Rank q."), ("qwen3-8b-prompted", "none", "Qwen3-8B, S1Rank q."),
               ("kev-0.6b-isolated", "s1rank", "Kev-0.6B isolated, S1Rank q."),
               ("kev-8b-isolated", "s1rank", "Kev-8B isolated, S1Rank q.")]
    lines += ["| System | " + " | ".join(LABEL[d] for d in REPRO) + " |", "|---" * (len(REPRO) + 1) + "|"]
    inside = total = 0
    for system, phrasing, label in systems:
        cells = []
        for d in REPRO:
            x = perquery(outputs, d, system, phrasing)
            row = paper[(paper.job == "rerank") & (paper.system == system) & (paper.dataset == d)
                        & (paper.phrasing == phrasing) & (paper.first_stage == "bm25-d100") & (paper.variant == "")
                        & (paper.subset == "")]
            if x is None:
                cells.append("–")
                continue
            lo, hi = boot_ci(x)
            pv = 100 * float(row.iloc[0]["nDCG@10"]) if len(row) else float("nan")
            ok = lo <= pv <= hi if pv == pv else None
            total += ok is not None
            inside += bool(ok)
            cells.append(f"{100 * x.mean():.1f} [{lo:.1f}, {hi:.1f}]" + (" ✓" if ok else (" ✗" if ok is False else "")))
        if any(c != "–" for c in cells):
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", f"Paper value inside our 95% CI: {inside} of {total} cells.", ""]

    lines += ["## Reproduction: paired t-tests per backbone (Holm over 7 collections, α = 0.05)", "",
              "Δ = mean per-query nDCG@10 difference ×100; **bold** = significant after Holm.", ""]
    for b in ("0.6b", "8b"):
        un = {d: perquery(outputs, d, f"qwen3-{b}-prompted-answer", "none") for d in REPRO}
        rr = {d: perquery(outputs, d, f"qwen3-reranker-{b}", "none") for d in REPRO}
        kj = {d: perquery(outputs, d, f"kev-{b}-joint", "answer") for d in REPRO}
        ki = {d: perquery(outputs, d, f"kev-{b}-isolated", "answer") for d in REPRO}
        have = lambda s: all(v is not None for v in s.values())  # noqa: E731
        if not (have(kj) or have(ki)):
            lines.append(f"Qwen3-{b.upper()}: Kev runs incomplete, tests pending.\n")
            continue
        best_name, best = ("joint", kj) if have(kj) and (not have(ki) or np.mean([kj[d].mean() for d in REPRO])
                                                         > np.mean([ki[d].mean() for d in REPRO])) else ("isolated", ki)
        tests = {}
        if have(rr):
            tests["∗ reranker − Kev " + best_name] = {d: paired(rr[d], best[d]) for d in REPRO}
        if have(un):
            tests[f"† Kev {best_name} − untuned"] = {d: paired(best[d], un[d]) for d in REPRO}
        if have(kj) and have(ki):
            tests["‡ Kev joint − isolated"] = {d: paired(kj[d], ki[d]) for d in REPRO}
        lines += [f"**Qwen3-{b.upper()}** (best decision mode: {best_name})", "",
                  "| Test | " + " | ".join(LABEL[d] for d in REPRO) + " | significant |", "|---" * (len(REPRO) + 2) + "|"]
        for name, res in tests.items():
            rej = holm({d: p for d, (_, p) in res.items()})
            cells = [(f"**{dm:+.1f}**" if rej.get(d) else f"{dm:+.1f}") if dm == dm else "–" for d, (dm, _) in res.items()]
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {sum(rej.values())}/7 |")
        lines.append("")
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

    for b in ("0.6b", "8b"):
        tests = {
            "∗ reranker − Kev isolated": (("qwen3-reranker-" + b, "none"), (f"kev-{b}-isolated", "answer")),
            "† Kev isolated − untuned": ((f"kev-{b}-isolated", "answer"), (f"qwen3-{b}-prompted-answer", "none")),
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
            lines += [f"**Qwen3-{b.upper()}**", "", "| Test | " + " | ".join(cols) + " | significant |",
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
