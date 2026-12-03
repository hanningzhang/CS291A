"""
Paper RQ2 cross-check on TREC DL 2019/2020 (results/rq2.md). Zero GPU: reads only stored outputs.

1. Fixed-cutoff statistics with the authors' own code (cdm.cutoff.cutoff_analysis on cdm.cutoff.read_scores, relevant =
   grade >= 2, unjudged = non-relevant): F1@0.3/0.5/0.7, oracle F1, Regret (oracle F1 - F1@0.5), |S| at 0.5, Count MAE
   (|sum of P over judged passages - #relevant|), top-k F1, against the paper's job=cutoff rows (same system, phrasing,
   dataset, first stage bm25-d100, no variant).
2. Calibration by relevance grade (cdm.evaluation.calibration, 15 bins, judged pairs): ECE/Brier with relevant = grade
   >= 1 and >= 2 for each question, plus a query-bootstrap CI for "S1Rank question scored at >= 1 minus answer
   question scored at >= 2" (does calibration follow the grade the question names?).
3. RQ1 significance cross-check: cdm.significance.paired_t on our perquery.csv for the paper's job=significance rows
   (answer question, 7 collections), t statistic ours vs paper.

Missing configurations (no merged perquery.csv) are printed as "pending".

  PYTHONPATH=<decision-rerank>/src python rq2_check.py [--work <cs291a_work>] [--out <CS291A>/results/rq2.md]
"""

import argparse
import os

import numpy as np
import pandas as pd

from cdm.cutoff import cutoff_analysis, read_scores
from cdm.evaluation import calibration, judged_pairs
from cdm.runs import read_qrels
from cdm.significance import paired_t, read_perquery

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = "/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work"
DL = ["dl19", "dl20"]
REPRO = ["dl19", "dl20", "trec-covid", "nfcorpus", "scifact", "touche", "dbpedia"]
LABEL = {"dl19": "DL19", "dl20": "DL20", "trec-covid": "COVID", "nfcorpus": "NFC", "scifact": "SciF",
         "touche": "Touché", "dbpedia": "DBP"}
# (system dir, phrasing dir, label, question): untuned with both questions, Kev both modes x both questions, rerankers.
SYSTEMS = []
for b, B in (("0.6b", "0.6B"), ("8b", "8B")):
    SYSTEMS += [
        (f"qwen3-{b}-prompted-answer", "none", f"Qwen3-{B} (untuned)", "answer"),
        (f"qwen3-{b}-prompted", "none", f"Qwen3-{B} (untuned)", "S1Rank"),
        (f"kev-{b}-joint", "answer", f"Kev-{B} joint", "answer"),
        (f"kev-{b}-joint", "s1rank", f"Kev-{B} joint", "S1Rank"),
        (f"kev-{b}-isolated", "answer", f"Kev-{B} isolated", "answer"),
        (f"kev-{b}-isolated", "s1rank", f"Kev-{B} isolated", "S1Rank"),
        (f"qwen3-reranker-{b}", "none", f"Qwen3-Reranker-{B}", "instr."),
    ]
F1_KEYS = ["cut_F1@0.3", "cut_F1@0.5", "cut_F1@0.7", "cut_F1@oracle", "cut_regret", "topk_F1@5", "topk_F1@10",
           "topk_F1@20", "cut_P@0.5", "cut_R@0.5"]
PASSAGE_KEYS = ["cut_size@0.5", "count_MAE", "count_MAE_full"]
N_BOOT = 1000


def out_dir(work, ds, system, phrasing):
    return os.path.join(work, "outputs", ds, "bm25-d100", system, phrasing)


def ready(work, ds, system, phrasing):
    d = out_dir(work, ds, system, phrasing)
    return os.path.exists(os.path.join(d, "perquery.csv")) and os.path.exists(os.path.join(d, "scores.jsonl.gz"))


def paper_row(paper, job, system, phrasing, ds):
    r = paper[(paper.job == job) & (paper.system == system) & (paper.phrasing == phrasing) & (paper.dataset == ds)
              & (paper.first_stage == "bm25-d100") & (paper.variant.isna())]
    return r.iloc[0] if len(r) else None


def f(x, d=1, scale=100.0):
    return "–" if x is None or x != x else f"{x * scale:.{d}f}"


# ---------------------------------------------------------------- 1. fixed cutoff
T3 = [("cut_F1@0.5", 100, "F1@.5"), ("cut_regret", 100, "Regret"), ("cut_size@0.5", 1, "|S|"), ("count_MAE", 1, "Count")]


def cutoff_section(work, paper, qrels):
    lines = ["## 1. Fixed cutoff p ≥ 0.5 (paper Table 3 statistics), per collection, ours vs paper", "",
             "Computed with the authors' `cdm.cutoff.cutoff_analysis` (relevant = grade ≥ 2, unjudged = non-relevant, "
             "macro over judged queries). F1@.5 and Regret ×100; |S| = passages kept at p ≥ 0.5 (of 100); Count = MAE "
             "of the summed probabilities over judged passages vs the number of relevant ones. Cells: ours (paper). "
             "*largest |Δ|*: the largest difference over all 13 stored statistics (F1@0.3/0.5/0.7, oracle F1, regret, "
             "P/R@0.5, top-5/10/20 F1 in ×100 points; |S|@0.5, count MAE, count MAE incl. unjudged in passages).", ""]
    hdr = "| System | Question | F1@.5 | Regret | \\|S\\| | Count | oracle τ | largest \\|Δ\\| (statistic) |"
    t3max = {k: 0.0 for k, _, _ in T3}
    worst = (0.0, "", "")
    n_cells = 0
    results = {}
    for ds in DL:
        lines += [f"**{LABEL[ds]}**", "", hdr, "|---" * 8 + "|"]
        for system, ph, label, q in SYSTEMS:
            if not ready(work, ds, system, ph):
                lines.append(f"| {label} | {q} | pending | pending | pending | pending | | |")
                continue
            r = cutoff_analysis(read_scores(os.path.join(out_dir(work, ds, system, ph), "scores.jsonl.gz"), qrels[ds], 2))
            results[(ds, system, ph)] = r
            p = paper_row(paper, "cutoff", system, ph, ds)
            pf = {} if p is None else {k: float(p[k]) for k in F1_KEYS + PASSAGE_KEYS + ["cut_oracle_tau"]
                                       if k in p and p[k] == p[k]}
            diffs = {k: abs(r[k] - pf[k]) * (100 if k in F1_KEYS else 1) for k in F1_KEYS + PASSAGE_KEYS if k in pf}
            if pf:
                n_cells += 1
                for k, scale, _ in T3:
                    t3max[k] = max(t3max[k], diffs[k])
                kmax = max(diffs, key=diffs.get)
                if diffs[kmax] > worst[0]:
                    nq = r["cut_n_queries"]
                    one = kmax in F1_KEYS and abs(diffs[kmax] * nq / 100 - 1) < 1e-3
                    worst = (diffs[kmax], kmax, f"{label} {q} {LABEL[ds]}"
                             + (f"; = 1/{nq}, one query changes its set at that cutoff" if one else ""))
                wcell = f"{diffs[kmax]:.3f} {'pts' if kmax in F1_KEYS else 'psg'} ({kmax})"
            else:
                wcell = "no paper row"

            def cell(k, scale, d):
                return f"{f(r[k], d, scale)} ({f(pf.get(k), d, scale)})"

            lines.append(f"| {label} | {q} | {cell('cut_F1@0.5', 100, 1)} | {cell('cut_regret', 100, 1)} | "
                         f"{cell('cut_size@0.5', 1, 1)} | {cell('count_MAE', 1, 1)} | "
                         f"{r['cut_oracle_tau']:.3f} ({pf.get('cut_oracle_tau', float('nan')):.3f}) | {wcell} |")
        lines.append("")
    lines += [f"Over the {n_cells} matched (system, question, collection) cells, the largest differences of the Table 3 "
              "statistics are: " + ", ".join(f"{name} {t3max[k]:.3f}{' pts' if scale == 100 else ' passages'}"
                                             for k, scale, name in T3)
              + f". The largest difference of any statistic is {worst[0]:.3f} ({worst[1]}, {worst[2]}).", ""]
    return lines, results, t3max, worst, n_cells


# ---------------------------------------------------------------- 2. calibration by grade
def ece_vec(p, y, n_bins=15):
    """Same definition as cdm.evaluation.calibration (equal-width bins, weighted by bin size), vectorised."""
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    cnt = np.bincount(b, minlength=n_bins)
    sp = np.bincount(b, weights=p, minlength=n_bins)
    sy = np.bincount(b, weights=y, minlength=n_bins)
    nz = cnt > 0
    return float(np.sum(np.abs(sp[nz] - sy[nz])) / len(p))


def load_pairs(work, ds, system, ph, qrels):
    """Judged pairs as (qid array, prob array, grade array) via cdm.evaluation.judged_pairs' population."""
    s = pd.read_json(os.path.join(out_dir(work, ds, system, ph), "scores.jsonl.gz"), lines=True,
                     dtype={"qid": str, "docid": str})
    s = s[s.prob.notna()]
    g = [qrels[ds].get(q, {}).get(d) for q, d in zip(s.qid, s.docid)]
    keep = np.array([x is not None for x in g])
    return (s.qid.to_numpy()[keep], s.prob.to_numpy(float)[keep], np.array([x for x in g if x is not None]),
            list(zip(s.qid, s.docid, s.prob)))


def calib_section(work, paper, qrels):
    lines = ["## 2. Calibration by relevance grade: does it follow the grade the question names?", "",
             "Judged pairs only (cdm.evaluation.calibration, 15 bins). The paper scores every question at grade ≥ 2 "
             "(\"answers the query\"). The S1Rank question asks a looser one (\"relevant ... or contains information "
             "that directly addresses it\"), closer to TREC DL grade ≥ 1 (\"related\"). *base* = share of judged pairs "
             "at the grade; ECE ≥ 2 paper = the paper's rerank row.", ""]
    rows = {}
    for ds in DL:
        lines += [f"**{LABEL[ds]}**", "",
                  "| System | Question | mean P | base ≥1 | base ≥2 | ECE ≥1 | ECE ≥2 | ECE ≥2 paper | Brier ≥1 | Brier ≥2 | "
                  "F1@.5 ≥1 | F1@.5 ≥2 | Count ≥1 | Count ≥2 | lower ECE at |",
                  "|---" * 15 + "|"]
        for system, ph, label, q in SYSTEMS:
            if not ready(work, ds, system, ph):
                lines.append(f"| {label} | {q} | pending |" + " |" * 12)
                continue
            qid, p, g, scored = load_pairs(work, ds, system, ph, qrels)
            c = {}
            for t in (1, 2):
                pr, lab = judged_pairs(scored, qrels[ds], t)
                c[t] = calibration(pr, lab)
                assert abs(c[t]["ECE"] - ece_vec(p, (g >= t).astype(float))) < 1e-9
                c[t].update(cutoff_analysis(read_scores(os.path.join(out_dir(work, ds, system, ph), "scores.jsonl.gz"),
                                                        qrels[ds], t)))
            pp = paper_row(paper, "rerank", system, ph, ds)
            pe = float(pp["ECE"]) if pp is not None else float("nan")
            rows[(ds, system, ph)] = (qid, p, g, c)
            better = "≥1" if c[1]["ECE"] < c[2]["ECE"] else "≥2"
            lines.append(
                f"| {label} | {q} | {p.mean():.3f} | {(g >= 1).mean():.3f} | {(g >= 2).mean():.3f} | "
                f"{c[1]['ECE']:.3f} | {c[2]['ECE']:.3f} | {pe:.3f} | {c[1]['Brier']:.3f} | {c[2]['Brier']:.3f} | "
                f"{100 * c[1]['cut_F1@0.5']:.1f} | {100 * c[2]['cut_F1@0.5']:.1f} | {c[1]['count_MAE']:.1f} | "
                f"{c[2]['count_MAE']:.1f} | {better} |")
        lines.append("")

    # Matched-grade comparison: S1Rank@>=1 vs answer@>=2, mean of DL19 and DL20, query bootstrap within collection.
    lines += ["**Matched grade (mean of DL19 and DL20).** ECE of the answer question at ≥ 2 (paper setting), of the "
              "S1Rank question at ≥ 2 (paper Table 4) and at ≥ 1 (its own grade). Δ = S1Rank@≥1 − answer@≥2 with a "
              f"95% query-bootstrap CI ({N_BOOT} resamples, queries resampled within each collection).", "",
              "| Model | ECE answer@≥2 | ECE S1Rank@≥2 | ECE S1Rank@≥1 | Δ (S1R@≥1 − ans@≥2) [95% CI] | "
              "Count answer@≥2 | Count S1Rank@≥2 | Count S1Rank@≥1 |", "|---" * 8 + "|"]
    summary = {}
    models = []
    for system, ph, label, q in SYSTEMS:
        if q == "answer":
            s1 = [(s, p2) for s, p2, l2, q2 in SYSTEMS if l2 == label and q2 == "S1Rank"][0]
            models.append((label, (system, ph), s1))
    for label, ans, s1r in models:
        rng = np.random.default_rng(42)  # per model, so a model's CI does not depend on which others are finished
        if not all((ds, *k) in rows for ds in DL for k in (ans, s1r)):
            lines.append(f"| {label} | pending | pending | pending | pending | | | |")
            continue
        point = {}
        boots = []
        for ds in DL:
            qa, pa, ga, ca = rows[(ds, *ans)]
            qs, ps, gs, cs = rows[(ds, *s1r)]
            point[ds] = (ca[2]["ECE"], cs[2]["ECE"], cs[1]["ECE"], ca[2]["count_MAE"], cs[2]["count_MAE"],
                         cs[1]["count_MAE"])
            uq = np.unique(qa)
            ia = {u: np.flatnonzero(qa == u) for u in uq}
            is_ = {u: np.flatnonzero(qs == u) for u in uq}
            bd = np.empty(N_BOOT)
            for b in range(N_BOOT):
                pick = rng.choice(uq, size=len(uq), replace=True)
                xa = np.concatenate([ia[u] for u in pick])
                xs = np.concatenate([is_[u] for u in pick])
                bd[b] = ece_vec(ps[xs], (gs[xs] >= 1).astype(float)) - ece_vec(pa[xa], (ga[xa] >= 2).astype(float))
            boots.append(bd)
        m = np.mean([point[ds] for ds in DL], axis=0)
        bd = np.mean(boots, axis=0)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        summary[label] = (m, lo, hi)
        lines.append(f"| {label} | {m[0]:.3f} | {m[1]:.3f} | {m[2]:.3f} | {m[2] - m[0]:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                     f"{m[3]:.1f} | {m[4]:.1f} | {m[5]:.1f} |")
    lines.append("")
    return lines, rows, summary


# ---------------------------------------------------------------- 3. significance
def sig_section(work, paper):
    lines = ["## 3. RQ1 significance tests: our paired t vs the paper's (answer question, 7 collections)", "",
             "`cdm.significance.paired_t` on our perquery.csv; paper = its job=significance rows (Holm over 10 "
             "collections there, so only t and the uncorrected p are comparable). Cells: t ours (paper).", ""]
    tests = []
    for b, B in (("0.6b", "0.6B"), ("8b", "8B")):
        tests += [(f"∗ Qwen3-Reranker-{B} − Kev-{B} isolated", "reranker-vs-decision", (f"qwen3-reranker-{b}", "none"),
                   (f"kev-{b}-isolated", "answer")),
                  (f"† Kev-{B} isolated − Qwen3-{B}", "decision-vs-base", (f"kev-{b}-isolated", "answer"),
                   (f"qwen3-{b}-prompted-answer", "none")),
                  (f"‡ Kev-{B} joint − isolated", "joint-vs-isolated", (f"kev-{b}-joint", "answer"),
                   (f"kev-{b}-isolated", "answer"))]
    sig = paper[paper.job == "significance"]
    lines += ["| Test | " + " | ".join(LABEL[d] for d in REPRO) + " | max\\|Δt\\| |", "|---" * (len(REPRO) + 2) + "|"]
    worst, n = 0.0, 0
    flips = 0
    for name, comp, a, bb in tests:
        cells, dm = [], 0.0
        for ds in REPRO:
            if not (ready(work, ds, *a) and ready(work, ds, *bb)):
                cells.append("pending")
                continue
            r = paired_t(read_perquery(out_dir(work, ds, *a)), read_perquery(out_dir(work, ds, *bb)))
            # The paper's row for the answer question is the one whose variant names the other system "@answer"
            # (the reranker rows carry phrasing 'none' for both Kev questions, so the variant is what tells them apart).
            cand = sig[(sig.system == a[0]) & (sig.sig_other == bb[0]) & (sig.dataset == ds)
                       & (sig.sig_comparison == comp) & (sig.variant == f"vs-{bb[0]}@answer")]
            if len(cand) != 1:
                cells.append(f"{r['t']:.2f} (–)")
                continue
            pr = cand.iloc[0]
            d = abs(r["t"] - float(pr.sig_t))
            dm, worst, n = max(dm, d), max(worst, d), n + 1
            flips += (r["p"] < 0.05) != (float(pr.sig_p) < 0.05)
            cells.append(f"{r['t']:.2f} ({float(pr.sig_t):.2f})")
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {dm:.2f} |")
    lines += ["", f"{n} tests matched; max |Δt| = {worst:.3f}; uncorrected p < 0.05 decision differs in {flips} of {n}.",
              ""]
    return lines, worst, n, flips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "rq2.md"))
    a = ap.parse_args()
    paper = pd.read_csv(os.path.join(a.work, "decision-rerank", "results", "results.csv"), low_memory=False)
    qrels = {ds: read_qrels(os.path.join(a.work, "runs", ds, "bm25-d100", "qrels.tsv")) for ds in DL}

    l1, cut, t3max, worst, n_cells = cutoff_section(a.work, paper, qrels)
    l2, rows, summary = calib_section(a.work, paper, qrels)
    l3, worst_t, n_t, flips = sig_section(a.work, paper)

    # Findings with the computed numbers.
    fb = ["## Findings", ""]
    fb.append(f"- The fixed-cutoff statistics reproduce: over {n_cells} (system, question, collection) cells on DL19/DL20 "
              f"the Table 3 statistics differ from the paper's job=cutoff rows by at most F1@.5 "
              f"{t3max['cut_F1@0.5']:.3f} pts, Regret {t3max['cut_regret']:.3f} pts, |S| {t3max['cut_size@0.5']:.3f} "
              f"and Count {t3max['count_MAE']:.3f} passages; the largest difference of any stored statistic is "
              f"{worst[0]:.3f} ({worst[1]}, {worst[2]}).")
    def mean_dl(sysph, k):
        v = [cut[(ds, *sysph)][k] for ds in DL if (ds, *sysph) in cut]
        return float(np.mean(v)) if len(v) == len(DL) else float("nan")
    k8, q8, u8 = ("kev-8b-isolated", "answer"), ("qwen3-reranker-8b", "none"), ("qwen3-8b-prompted-answer", "none")
    kj8 = ("kev-8b-joint", "answer")
    fb.append(f"- 8B, DL19/20 mean: F1@.5 Qwen3-Reranker-8B {100 * mean_dl(q8, 'cut_F1@0.5'):.1f} vs Kev-8B isolated "
              f"{100 * mean_dl(k8, 'cut_F1@0.5'):.1f} / joint {100 * mean_dl(kj8, 'cut_F1@0.5'):.1f} vs untuned "
              f"{100 * mean_dl(u8, 'cut_F1@0.5'):.1f}; Regret {100 * mean_dl(q8, 'cut_regret'):.1f} vs "
              f"{100 * mean_dl(k8, 'cut_regret'):.1f} / {100 * mean_dl(kj8, 'cut_regret'):.1f}; Count MAE "
              f"{mean_dl(q8, 'count_MAE'):.1f} vs {mean_dl(k8, 'count_MAE'):.1f} / {mean_dl(kj8, 'count_MAE'):.1f}. "
              "The reranker keeps the better set at 0.5; the Kevs are closer to their best cutoff and count better.")
    # Does ECE follow the grade the question names (answer -> >= 2, S1Rank -> >= 1)?
    follow = {}
    for (ds, system, ph), (_, p, g, c) in rows.items():
        q = [q2 for s2, p2, _, q2 in SYSTEMS if (s2, p2) == (system, ph)][0]
        if q in ("answer", "S1Rank"):
            size = "8B" if "-8b" in system else "0.6B"
            named = 2 if q == "answer" else 1
            follow.setdefault(size, []).append(c[named]["ECE"] < c[3 - named]["ECE"])
    if "Kev-8B isolated" in summary:
        m, lo, hi = summary["Kev-8B isolated"]
        mp = {qq: np.mean([rows[(ds, "kev-8b-isolated", ph)][1].mean() for ds in DL]) for qq, ph in
              (("answer", "answer"), ("S1Rank", "s1rank"))}
        br = {t: np.mean([(rows[(ds, "kev-8b-isolated", "answer")][2] >= t).mean() for ds in DL]) for t in (1, 2)}
        mq = summary.get("Qwen3-8B (untuned)")
        fb.append(f"- Calibration follows the grade the question names for the 8B models: in "
                  f"{sum(follow.get('8B', []))} of {len(follow.get('8B', []))} 8B (model, question, collection) cells "
                  f"the answer question has its lower ECE at ≥ 2 and the S1Rank question at ≥ 1. Kev-8B isolated "
                  f"(DL19/20 mean): ECE answer@≥2 {m[0]:.3f}, S1Rank@≥2 {m[1]:.3f} (the paper's Table 4 comparison, "
                  f"about 2x worse), S1Rank@≥1 {m[2]:.3f}; Δ(S1Rank@≥1 − answer@≥2) = {m[2] - m[0]:+.3f} "
                  f"[{lo:+.3f}, {hi:+.3f}]. Its mean P is {mp['answer']:.3f} with the answer question and "
                  f"{mp['S1Rank']:.3f} with S1Rank's, against base rates of {br[2]:.3f} (≥ 2) and {br[1]:.3f} (≥ 1)."
                  + (f" Untuned Qwen3-8B: {mq[0][0]:.3f} / {mq[0][1]:.3f} / {mq[0][2]:.3f}, "
                     f"Δ = {mq[0][2] - mq[0][0]:+.3f} [{mq[1]:+.3f}, {mq[2]:+.3f}]." if mq else ""))
    if "Kev-0.6B isolated" in summary:
        m, lo, hi = summary["Kev-0.6B isolated"]
        mps = [v[1].mean() for (ds, system, ph), v in rows.items() if "-0.6b" in system and "reranker" not in system]
        ge1 = [c[1]["ECE"] < c[2]["ECE"] for (ds, system, ph), (_, _, _, c) in rows.items()
               if "-0.6b" in system and "reranker" not in system]
        fb.append(f"- The 0.6B models say yes to most pairs (mean P {min(mps):.2f}-{max(mps):.2f}); {sum(ge1)} of "
                  f"{len(ge1)} of their (model, question, collection) cells have the lower ECE at ≥ 1 whatever the "
                  f"question, so {sum(follow.get('0.6B', []))} of {len(follow.get('0.6B', []))} follow the named "
                  f"grade only because the higher base rate absorbs over-confidence. Kev-0.6B isolated: answer@≥2 "
                  f"{m[0]:.3f}, S1Rank@≥2 {m[1]:.3f}, S1Rank@≥1 {m[2]:.3f}.")
    fb.append(f"- Significance: {n_t} paired t-tests (∗/†/‡, answer question, 7 collections) match the paper's t within "
              f"{worst_t:.3f}; the p < 0.05 call differs in {flips}.")
    pend = [f"{lab} {q} ({','.join(LABEL[d] for d in DL if not ready(a.work, d, s, p))})" for s, p, lab, q in SYSTEMS
            if not all(ready(a.work, d, s, p) for d in DL)]
    if pend:
        fb.append("- Pending (no merged perquery.csv yet): " + "; ".join(pend) + ".")
    fb.append("")

    md = ["# RQ2 cross-check on TREC DL 2019/2020 (fixed cutoff, count, calibration by grade)", "",
          "Generated by `repro/rq2_check.py` from our stored per-pair outputs and the paper's released results.csv. "
          "The paper's Table 3 reports DL19-23 means; here every number is per collection (DL19, DL20).", ""]
    md += l1 + l2 + l3 + fb
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(fb))
    print("wrote", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
