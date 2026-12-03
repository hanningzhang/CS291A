"""
Extra analyses from our stored per-pair outputs (no model is run) -> results/extra_analyses.md and
results/figures/fig4_cost_frontier.png.

(a) Rerank depth: rerank only the BM25 top-k (k = 10, 20, 30, 50, 100) by the stored score; the other candidates keep
    their BM25 order below them. Exact for pointwise and isolated systems; approximate for Kev joint, whose
    probabilities were produced with all 100 passages in one state.
(b) Fusion with BM25 (plan item 9): alpha * minmax(z) + (1 - alpha) * minmax(BM25 score), both min-max normalised per
    query, z = the stored logit score for Qwen3-Reranker and the untuned models and logit(P) for Kev (whose stored score
    is P); alpha on a 0.05 grid tuned on mean(DL19, DL20) nDCG@10 and applied unchanged to the BEIR and extension sets
    (task-specific rows reuse the alpha of their paper-question row); and reciprocal rank fusion (k = 60) of the BM25
    and model rankings. For comparison, the same interpolation on the raw probability (alpha * P + (1 - alpha) *
    minmax(BM25), alpha tuned the same way) on the reproduction sets: it degenerates where P saturates near 1.
(c) Agreement: per-query Kendall tau, extrapolated RBO (p = 0.9) and top-10 overlap between the rankings of the
    untuned model, Kev isolated and Qwen3-Reranker of each backbone (and BM25).
(d) Cost: GPU-seconds and GPU-board joules per query, summed over the H100 shard manifests (config.metrics
    rerank_wall_s, energy_j, n_queries), vs the 7-set mean nDCG@10.
(e) Stratified query-bootstrap 95% CIs of the 9-set extension averages and of the triplet gaps.

nDCG@10 always comes from the authors' cdm.evaluation.evaluate (ir_measures). Every model ranking breaks score ties by
BM25 rank (as cdm.cutoff.read_scores does); depth reranking keeps the stored scores, so k = 100 reproduces the stored
perquery.csv exactly. Configurations without a merged perquery.csv are reported as pending.

  PYTHONPATH=<cs291a_work>/decision-rerank/src <cs291a_work>/venv/bin/python extra_analyses.py [--boot 10000]
"""

import argparse
import glob
import gzip
import json
import os
import sys
import time
from collections import defaultdict, namedtuple

import numpy as np
import pandas as pd
from scipy import stats

W = "/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work"
C = "/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/CS291A"
sys.path.insert(0, os.path.join(W, "decision-rerank", "src"))
from cdm.evaluation import evaluate, holm  # noqa: E402
from cdm.runs import read_qrels  # noqa: E402

OUT, RUNS = os.path.join(W, "outputs"), os.path.join(W, "runs")
REPRO = ["dl19", "dl20", "trec-covid", "nfcorpus", "scifact", "touche", "dbpedia"]
DL, BEIR5 = REPRO[:2], REPRO[2:]
LABEL = {"dl19": "DL19", "dl20": "DL20", "trec-covid": "COVID", "nfcorpus": "NFC", "scifact": "SciF",
         "touche": "Touché", "dbpedia": "DBP", "nq": "NQ", "hotpotqa": "HotpotQA", "fiqa": "FiQA",
         "arguana": "ArguAna", "quora": "Quora", "scidocs": "SCIDOCS", "fever": "FEVER", "climate-fever": "C-FEVER",
         "cqadupstack": "CQADup"}
CQA = [f"cqadupstack-{f}" for f in ("android", "english", "gaming", "gis", "mathematica", "physics", "programmers",
                                     "stats", "tex", "unix", "webmasters", "wordpress")]
EXT8 = ["nq", "hotpotqa", "fiqa", "arguana", "quora", "scidocs", "fever", "climate-fever"]
EXT9 = EXT8 + ["cqadupstack"]
SAMPLE = {**{d: 500 for d in EXT8}, **{d: 100 for d in CQA}}
TASK_Q = {"arguana": "counter", "quora": "duplicate", "scidocs": "cited", "fever": "evidence",
          "climate-fever": "evidence", **{d: "duplicate" for d in CQA}}
KS = (10, 20, 30, 50, 100)
ALPHAS = np.round(np.arange(0.0, 1.0001, 0.05), 2)
RRF_K, RBO_P = 60, 0.9

# (label, system, phrasing); phrasing "task" = the dataset's task question for Kev (the paper's one where none exists).
REPRO_ROWS = [
    ("Qwen3-0.6B (untuned)", "qwen3-0.6b-prompted-answer", "none"),
    ("Kev-0.6B joint ≈", "kev-0.6b-joint", "answer"),
    ("Kev-0.6B isolated", "kev-0.6b-isolated", "answer"),
    ("Qwen3-Reranker-0.6B", "qwen3-reranker-0.6b", "none"),
    ("Qwen3-8B (untuned)", "qwen3-8b-prompted-answer", "none"),
    ("Kev-8B joint ≈", "kev-8b-joint", "answer"),
    ("Kev-8B isolated", "kev-8b-isolated", "answer"),
    ("Qwen3-Reranker-8B", "qwen3-reranker-8b", "none"),
    ("Qwen3-0.6B, S1Rank q.", "qwen3-0.6b-prompted", "none"),
    ("Kev-0.6B isolated, S1Rank q.", "kev-0.6b-isolated", "s1rank"),
    ("Qwen3-8B, S1Rank q.", "qwen3-8b-prompted", "none"),
    ("Kev-8B isolated, S1Rank q.", "kev-8b-isolated", "s1rank"),
]
EXT_ROWS = []
for _b in ("0.6b", "8b"):
    EXT_ROWS += [
        (f"Qwen3-{_b.upper()}, answer q.", f"qwen3-{_b}-prompted-answer", "none"),
        (f"Qwen3-{_b.upper()}, task q.", f"qwen3-{_b}-prompted-task", "none"),
        (f"Kev-{_b.upper()} isolated, answer q.", f"kev-{_b}-isolated", "answer"),
        (f"Kev-{_b.upper()} isolated, task q.", f"kev-{_b}-isolated", "task"),
        (f"Kev-{_b.upper()} joint ≈, answer q.", f"kev-{_b}-joint", "answer"),
        (f"Kev-{_b.upper()} joint ≈, task q.", f"kev-{_b}-joint", "task"),
        (f"Qwen3-Reranker-{_b.upper()}, web instr.", f"qwen3-reranker-{_b}", "none"),
        (f"Qwen3-Reranker-{_b.upper()}, task instr.", f"qwen3-reranker-{_b}-task", "none"),
    ]
# Fusion: the paper's triplets (+ joint); the extension task rows reuse the alpha of the row named last.
FUSION_ROWS = [(lab.replace(" ≈", ""), s, p, lab.replace(" ≈", "")) for lab, s, p in REPRO_ROWS[:8]]
FUSION_EXT_TASK = []
for _b in ("0.6b", "8b"):
    B = _b.upper()
    FUSION_EXT_TASK += [(f"Qwen3-{B} (untuned), task q.", f"qwen3-{_b}-prompted-task", "none", f"Qwen3-{B} (untuned)"),
                        (f"Kev-{B} isolated, task q.", f"kev-{_b}-isolated", "task", f"Kev-{B} isolated"),
                        (f"Qwen3-Reranker-{B}, task instr.", f"qwen3-reranker-{_b}-task", "none",
                         f"Qwen3-Reranker-{B}")]
# Agreement: per backbone, (name, system, phrasing); BM25 is the first-stage order.
TRIPLET = {b: [("untuned", f"qwen3-{b}-prompted-answer", "none"), ("Kev iso", f"kev-{b}-isolated", "answer"),
               ("reranker", f"qwen3-reranker-{b}", "none")] for b in ("0.6b", "8b")}

Entry = namedtuple("Entry", "docids ranks score prob bm25")


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def key(system, phrasing, ds):
    return (system, TASK_Q.get(ds, "answer") if phrasing == "task" else phrasing)


def cfg_dir(ds, system, phdir):
    return os.path.join(OUT, ds, "bm25-d100", system, phdir, *([f"s{SAMPLE[ds]}"] if ds in SAMPLE else []))


def discover(ds):
    """Every merged configuration of a dataset: (system, phrasing dir) -> its directory."""
    sub = [f"s{SAMPLE[ds]}"] if ds in SAMPLE else []
    found = {}
    for p in glob.glob(os.path.join(OUT, ds, "bm25-d100", "*", "*", *sub, "perquery.csv")):
        d = os.path.dirname(p)
        parts = os.path.relpath(d, os.path.join(OUT, ds, "bm25-d100")).split(os.sep)
        found[(parts[0], parts[1])] = d
    return found


def thr(ds):
    return 2 if ds in DL else 1


def ndcg(ds, run, qrels):
    return evaluate(run, qrels, thr(ds))[1]["nDCG@10"]


def read_bm25(ds):
    """qid -> (docids, ranks, scores) in BM25 rank order, from the cached first-stage run."""
    by = defaultdict(list)
    with gzip.open(os.path.join(RUNS, ds, "bm25-d100", "run.trec.gz"), "rt") as f:
        for line in f:
            qid, _, docid, rank, score, _ = line.split()
            by[qid].append((int(rank), docid, float(score)))
    out = {}
    for qid, rows in by.items():
        rows.sort()
        out[qid] = (np.array([r[1] for r in rows], dtype=object), np.array([r[0] for r in rows], dtype=float),
                    np.array([r[2] for r in rows], dtype=float))
    return out


def load_cfg(d, bm25):
    """A merged configuration: (per-query nDCG@10 Series of perquery.csv, qid -> Entry). None if unreadable/partial."""
    try:
        pq = pd.read_csv(os.path.join(d, "perquery.csv"), dtype={"qid": str}).set_index("qid")["nDCG@10"]
        man = json.load(open(os.path.join(d, "manifest.json")))
        nq = (man.get("metrics") or man.get("config", {}).get("metrics", {})).get("n_queries")
        if nq is not None and int(nq) != len(pq):
            return None
        by = defaultdict(list)
        with gzip.open(os.path.join(d, "scores.jsonl.gz"), "rt") as f:
            for line in f:
                r = json.loads(line)
                by[r["qid"]].append((r["first_stage_rank"], r["docid"], r["score"],
                                     np.nan if r.get("prob") is None else r["prob"]))
    except (OSError, EOFError, ValueError, KeyError, json.JSONDecodeError):
        return None
    data = {}
    for qid, rows in by.items():
        rows.sort()
        docids = np.array([r[1] for r in rows], dtype=object)
        # BM25 score by docid: run.trec.gz re-ranks BM25 score ties by docid, the candidates keep Pyserini's order
        # (first_stage_rank), which is the BM25 order used here.
        b_doc, _, b_score = bm25[qid]
        b_map = dict(zip(b_doc, b_score))
        if len(b_map) != len(docids) or any(x not in b_map for x in docids):
            log(f"  candidate mismatch {d} {qid}")
            return None
        data[qid] = Entry(docids, np.array([r[0] for r in rows], dtype=float), np.array([r[2] for r in rows]),
                          np.array([r[3] for r in rows], dtype=float), np.array([b_map[x] for x in docids]))
    return pq, data


# ----------------------------------------------------------------------------------------------- run builders
def depth_run(qids, data, k):
    """Top-k reranked by the stored score (unchanged, so ties resolve as in the stored run), rest in BM25 order."""
    run = {}
    for q in qids:
        e = data.get(q)
        if e is None:
            run[q] = {}
            continue
        top = e.ranks <= k
        m = float(e.score[top].min())
        run[q] = {d: float(s) for d, s in zip(e.docids[top], e.score[top])}
        run[q].update({d: m - (r - k) for d, r in zip(e.docids[~top], e.ranks[~top])})
    return run


def ranked_run(qids, data, scorer):
    """qid -> {docid: rank-based score} ordering candidates by scorer(entry), ties broken by BM25 rank."""
    run = {}
    for q in qids:
        e = data.get(q)
        if e is None:
            run[q] = {}
            continue
        order = np.lexsort((e.ranks, -scorer(e)))
        n = len(order)
        run[q] = {e.docids[i]: float(n - j) for j, i in enumerate(order)}
    return run


def minmax(x):
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else np.zeros_like(x)


def model_z(e, system):
    """The model's log-odds: the stored score is the logit for Qwen3-Reranker and the untuned models; Kev stores P
    (minus a 1e-6 BM25-rank tie-break), so its log-odds is logit(P)."""
    if system.startswith("kev"):
        p = np.clip(e.prob, 1e-7, 1 - 1e-7)
        return np.log(p) - np.log1p(-p)
    return e.score


def interp(alpha, system, kind="z"):
    """kind 'z' (plan item 9): alpha * minmax(z) + (1 - alpha) * minmax(BM25), per query. kind 'P': the raw
    probability instead of minmax(z), which carries almost no signal where P saturates near 1."""
    def f(e):
        m = minmax(model_z(e, system)) if kind == "z" else e.prob
        return alpha * m + (1 - alpha) * minmax(e.bm25)
    return f


def model_rank(e):
    r = np.empty(len(e.ranks))
    r[np.lexsort((e.ranks, -e.score))] = np.arange(1, len(r) + 1)
    return r


def rrf(e):
    return 1.0 / (RRF_K + e.ranks) + 1.0 / (RRF_K + model_rank(e))


def model_order(e):
    return e.docids[np.lexsort((e.ranks, -e.score))]


def rbo_ext(la, lb, p=RBO_P):
    """Extrapolated rank-biased overlap (Webber et al. 2010, eq. 32) of two equally long rankings."""
    k = min(len(la), len(lb))
    sa, sb, x, s = set(), set(), 0, 0.0
    for d in range(1, k + 1):
        a, b = la[d - 1], lb[d - 1]
        if a == b:
            x += 1
        else:
            x += (a in sb) + (b in sa)
        sa.add(a)
        sb.add(b)
        s += x / d * p ** d
    return x / k * p ** k + (1 - p) / p * s


def agreement(la, lb):
    pos = {d: i for i, d in enumerate(lb)}
    pb = np.array([pos[d] for d in la])
    tau = stats.kendalltau(np.arange(len(la)), pb).statistic
    n10 = min(10, len(la))
    return tau, rbo_ext(list(la), list(lb)), len(set(la[:10]) & set(lb[:10])) / n10


# ----------------------------------------------------------------------------------------------- aggregation
def fmt(v, nd=1, scale=100):
    return "–" if v is None or v != v else f"{scale * v:.{nd}f}"


def ext_mean(vals):
    """vals: dataset -> value (extension sets incl. the 12 forums). (9-set mean with CQADupStack averaged over forums
    first, number of the 9 available)."""
    have = [d for d in EXT8 if vals.get(d) is not None]
    cqa = [vals[f] for f in CQA if vals.get(f) is not None]
    n = len(have) + (len(cqa) == len(CQA))
    if n < 9:
        return float("nan"), n
    return (sum(vals[d] for d in EXT8) + float(np.mean(cqa))) / 9, 9


def set_mean(vals, sets):
    have = [vals[d] for d in sets if vals.get(d) is not None]
    return (float(np.mean(have)) if len(have) == len(sets) else float("nan")), len(have)


def cell(v, n, total, nd=1, scale=100):
    return fmt(v, nd, scale) if n == total else f"pending ({n}/{total})"


def pooled(series_by_ds, group):
    """Concatenate per-query Series over a group of datasets; 'cqadupstack' pools its 12 forums."""
    parts = []
    for d in group:
        for dd in (CQA if d == "cqadupstack" else [d]):
            s = series_by_ds.get(dd)
            if s is None:
                return None
            parts.append(s.rename(lambda q, dd=dd: f"{dd}:{q}"))
    return pd.concat(parts)


def sig_count(a_by_ds, b_by_ds, group):
    """Paired t-test of a vs b per set of the group (CQADupStack forums pooled), Holm over the group: (#a sig. better,
    #a sig. worse, #sets)."""
    pv, sign = {}, {}
    for d in group:
        a, b = pooled(a_by_ds, [d]), pooled(b_by_ds, [d])
        if a is None or b is None:
            continue
        j = a.index.intersection(b.index)
        diff = (a[j] - b[j]).to_numpy()
        if np.allclose(diff, 0):
            pv[d], sign[d] = 1.0, 0
            continue
        pv[d], sign[d] = float(stats.ttest_rel(a[j], b[j]).pvalue), np.sign(diff.mean())
    rej = holm(pv) if pv else {}
    return (sum(1 for d, r in rej.items() if r and sign[d] > 0), sum(1 for d, r in rej.items() if r and sign[d] < 0),
            len(pv))


# ----------------------------------------------------------------------------------------------- main pass
def collect():
    """One pass over the datasets (DL first, so the fusion alpha is fixed before it is applied)."""
    R = {
        "depth": defaultdict(dict),      # (ds, key) -> {k: mean}
        "depth_parity": [],              # max |Δ| of k=100 vs perquery.csv per configuration
        "alone": {},                     # (ds, key) -> per-query Series (stored perquery.csv)
        "bm25": {},                      # ds -> per-query Series on the configuration's query set
        "alpha_means": defaultdict(dict),  # fusion label -> {ds: {alpha: mean}} (min-max z, the plan's fusion)
        "alpha_means_p": defaultdict(dict),  # the same on the raw probability (comparison, DL only)
        "fused": {},                     # (ds, fusion label) -> Series at alpha*
        "fused_p": {},                   # (ds, fusion label) -> Series at alpha*_P (BEIR-5 only)
        "rrf": {},                       # (ds, fusion label) -> Series
        "alpha_star": {},
        "alpha_star_p": {},
        "agree": defaultdict(dict),      # (b, pair) -> {ds: (tau, rbo, top10)}
        "pending": defaultdict(list),
        "n_cfg": 0,
    }
    datasets = REPRO + EXT8 + CQA
    for ds in datasets:
        t0 = time.time()
        qrels = read_qrels(os.path.join(RUNS, ds, "bm25-d100", "qrels.tsv"))
        bm25 = read_bm25(ds)
        found = discover(ds)
        cfgs = {}
        for k, d in sorted(found.items()):
            c = load_cfg(d, bm25)
            if c is None:
                R["pending"][ds].append(f"{k[0]}/{k[1]} (unreadable or partial)")
                continue
            cfgs[k] = c
        if not cfgs:
            log(f"{ds}: no merged configuration")
            continue
        qids = next(iter(cfgs.values()))[0].index.tolist()
        for k, (pq, _) in cfgs.items():
            if set(pq.index) != set(qids):
                log(f"  {ds} {k}: query set differs from the first configuration")
        bm_run = {q: ({d: s for d, s in zip(bm25[q][0], bm25[q][2])} if q in bm25 else {}) for q in qids}
        R["bm25"][ds] = ndcg(ds, bm_run, qrels).reindex(qids)

        # (a) depth for every configuration
        for k, (pq, data) in cfgs.items():
            R["n_cfg"] += 1
            R["alone"][(ds, k)] = pq
            for kk in KS:
                s = ndcg(ds, depth_run(pq.index, data, kk), qrels)
                R["depth"][(ds, k)][kk] = float(s.mean())
                if kk == 100:
                    R["depth_parity"].append(float((s.reindex(pq.index) - pq).abs().max()))

        # (b) fusion: alpha* is fixed on DL19+20 before any other set is fused (DL comes first in `datasets`)
        if ds not in DL and "_done" not in R["alpha_star"]:
            tune_alpha(R)
        for lab, system, phrasing, alpha_of in FUSION_ROWS + (FUSION_EXT_TASK if ds not in REPRO else []):
            k = key(system, phrasing, ds)
            if k not in cfgs:
                continue
            pq, data = cfgs[k]
            if np.isnan(np.concatenate([e.prob for e in data.values()])).any():
                continue
            if ds in DL:
                for a in ALPHAS:
                    for kind, mk in (("z", "alpha_means"), ("P", "alpha_means_p")):
                        s = ndcg(ds, ranked_run(pq.index, data, interp(a, system, kind)), qrels)
                        R[mk][lab].setdefault(ds, {})[float(a)] = float(s.mean())
            else:
                a = R["alpha_star"].get(alpha_of)
                if a is not None:
                    R["fused"][(ds, lab)] = ndcg(ds, ranked_run(pq.index, data, interp(a, system, "z")), qrels)
                ap = R["alpha_star_p"].get(alpha_of)
                if ap is not None and ds in BEIR5:
                    R["fused_p"][(ds, lab)] = ndcg(ds, ranked_run(pq.index, data, interp(ap, system, "P")), qrels)
            R["rrf"][(ds, lab)] = ndcg(ds, ranked_run(pq.index, data, rrf), qrels)

        # (c) agreement within each triplet and with BM25
        for b, trip in TRIPLET.items():
            orders = {}
            for name, system, phrasing in trip:
                k = key(system, phrasing, ds)
                if k in cfgs:
                    orders[name] = {q: model_order(e) for q, e in cfgs[k][1].items()}
            orders["BM25"] = {q: e.docids for q, e in next(iter(cfgs.values()))[1].items()}  # first-stage order
            names = ["untuned", "Kev iso", "reranker", "BM25"]
            for i, x in enumerate(names):
                for y in names[i + 1:]:
                    if x not in orders or y not in orders:
                        continue
                    vals = [agreement(orders[x][q], orders[y][q]) for q in orders[x] if q in orders[y]
                            and len(orders[x][q]) > 1]
                    R["agree"][(b, f"{x} ↔ {y}")][ds] = tuple(float(np.nanmean(v)) for v in zip(*vals))
        log(f"{ds}: {len(cfgs)} configurations, {time.time() - t0:.0f}s")
    # alpha* if only DL sets exist
    if "_done" not in R["alpha_star"]:
        tune_alpha(R)
    R["alpha_star"].pop("_done", None)
    return R


def tune_alpha(R):
    """alpha* per fusion row from DL19+20 only (mean nDCG@10 over the grid; the lowest alpha among ties)."""
    for mk, sk in (("alpha_means", "alpha_star"), ("alpha_means_p", "alpha_star_p")):
        for lab, *_ in FUSION_ROWS:
            per = R[mk].get(lab, {})
            if all(d in per for d in DL):
                obj = [np.mean([per[d][a] for d in DL]) for a in ALPHAS]
                R[sk][lab] = float(ALPHAS[int(np.argmax(obj))])
    R["alpha_star"]["_done"] = True


# ----------------------------------------------------------------------------------------------- (a) tables
def depth_tables(R):
    lines = ["## (a) Rerank depth", "",
             "nDCG@10 ×100 when only the BM25 top-k is reranked by the stored score and the rest keeps BM25 order "
             "below it. ≈ = Kev joint: approximate, since its probabilities came from a state with all 100 passages. "
             "*best − 100*: gain of the best depth over the full top-100; *sets < 100*: sets whose best depth is "
             "below 100.", ""]
    out = {}

    def row(label, vals_by_k, per_set, total):
        means = {kk: v for kk, v in vals_by_k.items()}
        if any(v != v for v in means.values()):
            return None
        best = max(KS, key=lambda kk: (round(means[kk], 12), kk))
        peaks = sum(1 for d, v in per_set.items() if max(KS, key=lambda kk: (round(v[kk], 12), kk)) < 100)
        out[label] = (means, best, peaks, len(per_set))
        return (f"| {label} | " + " | ".join(fmt(means[kk]) for kk in KS) + f" | {best} | "
                f"{100 * (means[best] - means[100]):+.1f} | {peaks}/{len(per_set)} |")

    # reproduction
    bm = set_mean({d: float(R["bm25"][d].mean()) for d in REPRO if d in R["bm25"]}, REPRO)[0]
    lines += ["**Reproduction sets** (mean over the 7 collections; BM25 = " + fmt(bm) + ")", "",
              "| System | k=10 | k=20 | k=30 | k=50 | k=100 | best k | best − 100 | sets < 100 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for label, system, phrasing in REPRO_ROWS:
        per = {d: R["depth"][(d, key(system, phrasing, d))] for d in REPRO if (d, key(system, phrasing, d)) in R["depth"]}
        if len(per) < len(REPRO):
            lines.append(f"| {label} | pending ({len(per)}/7) |||||||")
            continue
        lines.append(row(label, {kk: float(np.mean([per[d][kk] for d in REPRO])) for kk in KS}, per, 7)
                     or f"| {label} | – |||||||")
    # extension
    bm_e, _ = ext_mean({d: float(R["bm25"][d].mean()) for d in EXT8 + CQA if d in R["bm25"]})
    lines += ["", "**Extension sets** (mean over the 9 sets, CQADupStack averaged over its 12 forums first; "
              "BM25 on the samples = " + fmt(bm_e) + "; *sets < 100* counts the 9 sets)", "",
              "| System | k=10 | k=20 | k=30 | k=50 | k=100 | best k | best − 100 | sets < 100 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for label, system, phrasing in EXT_ROWS:
        per_ds = {d: R["depth"][(d, key(system, phrasing, d))] for d in EXT8 + CQA
                  if (d, key(system, phrasing, d)) in R["depth"]}
        _, n = ext_mean({d: 1.0 for d in per_ds})
        if n == 0:
            continue
        if n < 9:
            lines.append(f"| {label} | pending ({n}/9) |||||||")
            continue
        means = {kk: ext_mean({d: v[kk] for d, v in per_ds.items()})[0] for kk in KS}
        per9 = {d: per_ds[d] for d in EXT8}
        per9["cqadupstack"] = {kk: float(np.mean([per_ds[f][kk] for f in CQA])) for kk in KS}
        lines.append(row(label, means, per9, 9) or f"| {label} | – |||||||")
    lines += ["", f"Parity check: k = 100 reproduces the stored perquery.csv for all {len(R['depth_parity'])} "
              f"configurations (max |Δ nDCG@10| = {max(R['depth_parity']):.1e})." if R["depth_parity"] else ""]
    return lines, out, bm, bm_e


# ----------------------------------------------------------------------------------------------- (b) tables
def fusion_tables(R):
    lines = ["## (b) Fusion with BM25", "",
             "*fused*: α·minmax(z) + (1 − α)·minmax(BM25 score), both min-max normalised per query, z = the model's "
             "log-odds (the stored logit for Qwen3-Reranker and the untuned models, logit(P) for Kev), α (weight on "
             "the model) tuned on the mean of DL19 and DL20 over α ∈ {0, 0.05, …, 1} and applied unchanged to the "
             "other sets (DL19+20 values are therefore in-sample). *RRF*: 1/(60 + rank_BM25) + 1/(60 + rank_model), "
             "no parameter. *sig.*: paired t-test per set, Holm over the 5 BEIR / 9 extension sets: sets where fused "
             "is significantly better / worse than the model alone and than BM25. *fused on P*: the same interpolation "
             "with the raw probability α·P + (1 − α)·minmax(BM25) (its own α*, also tuned on DL19+20); where P "
             "saturates near 1 (untuned Qwen3) it carries almost no ranking signal next to BM25, so that variant "
             "falls back to BM25 or to the model alone. nDCG@10 ×100.", ""]
    summary = {}
    bm_dl = set_mean({d: float(R["bm25"][d].mean()) for d in DL if d in R["bm25"]}, DL)[0]
    bm_b = set_mean({d: float(R["bm25"][d].mean()) for d in BEIR5 if d in R["bm25"]}, BEIR5)[0]
    lines += [f"**Reproduction sets** (BM25: DL19+20 {fmt(bm_dl)}, BEIR-5 {fmt(bm_b)})", "",
              "| System | α* | DL alone | DL fused | BEIR-5 alone | BEIR-5 fused | BEIR-5 RRF | fused vs alone (+/−) "
              "| fused vs BM25 (+/−) | α* on P | BEIR-5 fused on P |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab, system, phrasing, _ in FUSION_ROWS:
        a = R["alpha_star"].get(lab)
        if a is None:
            lines.append(f"| {lab} | pending |||||||||| ")
            continue
        ap = R["alpha_star_p"].get(lab)
        fp, nfp = set_mean({d: float(R["fused_p"][(d, lab)].mean()) for d in BEIR5 if (d, lab) in R["fused_p"]}, BEIR5)
        alone = {d: R["alone"][(d, key(system, phrasing, d))] for d in REPRO if (d, key(system, phrasing, d)) in R["alone"]}
        fused = {d: R["fused"][(d, lab)] for d in BEIR5 if (d, lab) in R["fused"]}
        rr = {d: R["rrf"][(d, lab)] for d in BEIR5 if (d, lab) in R["rrf"]}
        dl_alone = set_mean({d: float(alone[d].mean()) for d in DL if d in alone}, DL)[0]
        dl_fused = float(np.mean([R["alpha_means"][lab][d][a] for d in DL]))
        b_alone, na = set_mean({d: float(alone[d].mean()) for d in BEIR5 if d in alone}, BEIR5)
        b_fused, nf = set_mean({d: float(v.mean()) for d, v in fused.items()}, BEIR5)
        b_rrf, nr = set_mean({d: float(v.mean()) for d, v in rr.items()}, BEIR5)
        s1 = sig_count(fused, alone, BEIR5)
        s2 = sig_count(fused, R["bm25"], BEIR5)
        summary[("repro", lab)] = dict(alpha=a, dl_alone=dl_alone, dl_fused=dl_fused, alone=b_alone, fused=b_fused,
                                       rrf=b_rrf, sig_alone=s1, sig_bm25=s2, alpha_p=ap, fused_p=fp)
        lines.append(f"| {lab} | {a:.2f} | {fmt(dl_alone)} | {fmt(dl_fused)} | {cell(b_alone, na, 5)} | "
                     f"{cell(b_fused, nf, 5)} | {cell(b_rrf, nr, 5)} | {s1[0]}/{s1[1]} of {s1[2]} | "
                     f"{s2[0]}/{s2[1]} of {s2[2]} | {fmt(ap, 2, 1)} | {cell(fp, nfp, 5)} |")
    bm_e = ext_mean({d: float(R["bm25"][d].mean()) for d in EXT8 + CQA if d in R["bm25"]})[0]
    lines += ["", f"**Extension sets** (9-set means, CQADupStack forums averaged first; BM25 {fmt(bm_e)}; "
              "task rows use the α* of the paper-question row)", "",
              "| System | α* | alone | fused | RRF | fused vs alone (+/−) | fused vs BM25 (+/−) |",
              "|---|---|---|---|---|---|---|"]
    ext_rows = []
    for lab, system, phrasing, alpha_of in FUSION_ROWS:
        ext_rows.append((lab + (", answer q." if "Reranker" not in lab else ", web instr."), lab, system, phrasing,
                         alpha_of))
        for tl, ts, tp, ta in FUSION_EXT_TASK:
            if ta == lab:
                ext_rows.append((tl, tl, ts, tp, ta))
    for shown, lab, system, phrasing, alpha_of in ext_rows:
        a = R["alpha_star"].get(alpha_of)
        alone = {d: R["alone"][(d, key(system, phrasing, d))] for d in EXT8 + CQA
                 if (d, key(system, phrasing, d)) in R["alone"]}
        if not alone:
            continue
        fused = {d: R["fused"][(d, lab)] for d in EXT8 + CQA if (d, lab) in R["fused"]}
        rr = {d: R["rrf"][(d, lab)] for d in EXT8 + CQA if (d, lab) in R["rrf"]}
        m_alone, na = ext_mean({d: float(v.mean()) for d, v in alone.items()})
        m_fused, nf = ext_mean({d: float(v.mean()) for d, v in fused.items()})
        m_rrf, nr = ext_mean({d: float(v.mean()) for d, v in rr.items()})
        if na < 9:
            lines.append(f"| {shown} | {fmt(a, 2, 1)} | pending ({na}/9) ||||| ")
            continue
        s1 = sig_count(fused, alone, EXT9)
        s2 = sig_count(fused, R["bm25"], EXT9)
        summary[("ext", shown)] = dict(alpha=a, alone=m_alone, fused=m_fused, rrf=m_rrf, sig_alone=s1, sig_bm25=s2)
        lines.append(f"| {shown} | {fmt(a, 2, 1)} | {fmt(m_alone)} | {cell(m_fused, nf, 9)} | {cell(m_rrf, nr, 9)} | "
                     f"{s1[0]}/{s1[1]} of {s1[2]} | {s2[0]}/{s2[1]} of {s2[2]} |")
    # alpha curves on DL (compact)
    lines += ["", "α curve on DL19+20 (mean nDCG@10 ×100, min-max z fusion; α = 0 is BM25, α = 1 the model alone):", "",
              "| System | " + " | ".join(f"{a:.1f}" for a in ALPHAS[::4]) + " |", "|---" * (len(ALPHAS[::4]) + 1) + "|"]
    for lab, *_ in FUSION_ROWS:
        per = R["alpha_means"].get(lab, {})
        if not all(d in per for d in DL):
            continue
        lines.append(f"| {lab} | " + " | ".join(fmt(np.mean([per[d][float(a)] for d in DL])) for a in ALPHAS[::4]) + " |")
    return lines, summary


# ----------------------------------------------------------------------------------------------- (c) tables
def agreement_tables(R):
    lines = ["## (c) Ranking agreement", "",
             "Mean per-query Kendall τ over the 100 candidates, extrapolated RBO (p = 0.9, ~86% of its weight on the "
             "top 10) and top-10 overlap, between the rankings of the paper-question configurations (Kev isolated; "
             "Qwen3-Reranker with the web instruction). Averaged per set, then over the 7 reproduction sets and the "
             "9 extension sets (CQADupStack forums first); *RBO (8 ext)*: the 8 extension sets without CQADupStack. "
             "Two random orders of 100 passages give τ = 0, RBO ≈ 0.10 and top-10 overlap 0.10. Note: Kev is a LoRA "
             "on Qwen3-*-Base, while the paper's untuned model is the post-trained Qwen3 chat model.", "",
             "| Backbone | Pair | τ (7) | RBO (7) | top-10 (7) | τ (ext) | RBO (ext) | top-10 (ext) | RBO (8 ext) |",
             "|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    order = ["untuned ↔ Kev iso", "Kev iso ↔ reranker", "untuned ↔ reranker", "untuned ↔ BM25", "Kev iso ↔ BM25",
             "reranker ↔ BM25"]
    for b in ("0.6b", "8b"):
        for pair in order:
            per = R["agree"].get((b, pair))
            if not per:
                continue
            res = []
            for i in range(3):
                m7, n7 = set_mean({d: v[i] for d, v in per.items() if d in REPRO}, REPRO)
                me, ne = ext_mean({d: v[i] for d, v in per.items() if d not in REPRO})
                res.append((m7, n7, me, ne))
            m8, n8 = set_mean({d: v[1] for d, v in per.items() if d in EXT8}, EXT8)
            res.append((m8, n8))
            summ[(b, pair)] = res
            lines.append(f"| Qwen3-{b.upper()} | {pair} | " + " | ".join(cell(r[0], r[1], 7, 3, 1) for r in res[:3])
                         + " | " + " | ".join(cell(r[2], r[3], 9, 3, 1) for r in res[:3]) + f" | {cell(m8, n8, 8, 3, 1)} |")
    lines += ["", "RBO (p = 0.9) per reproduction set:", "",
              "| Backbone | Pair | " + " | ".join(LABEL[d] for d in REPRO) + " |", "|---" * (len(REPRO) + 2) + "|"]
    for b in ("0.6b", "8b"):
        for pair in order[:3]:
            per = R["agree"].get((b, pair), {})
            lines.append(f"| Qwen3-{b.upper()} | {pair} | " + " | ".join(fmt(per[d][1], 3, 1) if d in per else "–"
                                                                       for d in REPRO) + " |")
    return lines, summ


# ----------------------------------------------------------------------------------------------- (d) cost
def shard_cost(ds, system, phrasing):
    d = cfg_dir(ds, system, phrasing)
    try:
        man = json.load(open(os.path.join(d, "manifest.json")))
    except (OSError, json.JSONDecodeError):
        return None
    tot = defaultdict(float)
    for s in man.get("merged_from") or [d]:
        try:
            met = json.load(open(os.path.join(s, "manifest.json")))["config"]["metrics"]
        except (OSError, KeyError, json.JSONDecodeError):
            return None
        if met.get("energy_j") is None:
            return None
        for k in ("rerank_wall_s", "energy_j", "n_queries", "n_pairs"):
            tot[k] += float(met.get(k) or 0)
        tot["shards"] += 1
    return tot


def cost_table(R, fig_path):
    lines = ["## (d) Cost and quality", "",
             "Per system on the 7 reproduction sets: GPU-seconds and GPU-board energy (NVML) per query on one H100, "
             "summed over the 8 shard manifests of each set (rerank loop only, model loading excluded), averaged "
             "over the 7 sets like nDCG@10. *frontier*: no other system is both cheaper and better.", "",
             "| System | GPU-s / query | kJ / query | GPU-h, 7 sets | nDCG@10 (7) | frontier |",
             "|---|---|---|---|---|---|"]
    pts = []
    for label, system, phrasing in REPRO_ROWS:
        cs = {d: shard_cost(d, system, phrasing) for d in REPRO}
        nd = {d: R["alone"][(d, (system, phrasing))] for d in REPRO if (d, (system, phrasing)) in R["alone"]}
        if any(v is None for v in cs.values()) or len(nd) < 7:
            lines.append(f"| {label} | pending ||||| ")
            continue
        gs = float(np.mean([c["rerank_wall_s"] / c["n_queries"] for c in cs.values()]))
        kj = float(np.mean([c["energy_j"] / c["n_queries"] for c in cs.values()])) / 1000
        gh = sum(c["rerank_wall_s"] for c in cs.values()) / 3600
        m = float(np.mean([v.mean() for v in nd.values()]))
        pts.append(dict(label=label, system=system, phrasing=phrasing, gs=gs, kj=kj, gh=gh, ndcg=m))
    for p in pts:
        p["frontier"] = not any(q["gs"] < p["gs"] and q["ndcg"] > p["ndcg"] for q in pts if q is not p)
    for p in pts:
        lines.append(f"| {p['label']} | {p['gs']:.2f} | {p['kj']:.2f} | {p['gh']:.2f} | {fmt(p['ndcg'])} | "
                     f"{'yes' if p['frontier'] else ''} |")
    lines += ["", "BM25 (CPU, no GPU) = " + fmt(set_mean({d: float(R['bm25'][d].mean()) for d in REPRO}, REPRO)[0])
              + ". For scale, the paper's Jev joint costs $1.11 per 1,000 queries through the API (its Table 2; not "
              "comparable in units).", "", "![cost frontier](results/figures/fig4_cost_frontier.png)", ""]
    if pts:
        plot_cost([p for p in pts if p["label"] in dict((r[0], 1) for r in REPRO_ROWS[:8])], float(set_mean({d: float(R['bm25'][d].mean()) for d in REPRO}, REPRO)[0]), fig_path)
    return lines, pts


def plot_cost(pts, bm25, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.lines import Line2D

    INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    # Fixed categorical order (same roles/colors as fig2): untuned, Kev joint, Kev isolated, reranker, S1Rank q.
    COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]

    def role(p):
        if p["phrasing"] == "s1rank" or p["system"] in ("qwen3-0.6b-prompted", "qwen3-8b-prompted"):
            return 4
        if "reranker" in p["system"]:
            return 3
        if "joint" in p["system"]:
            return 1
        if "isolated" in p["system"]:
            return 2
        return 0
    names = ["Untuned (asked zero-shot)", "Decision FT: Kev joint", "Decision FT: Kev isolated",
             "Reranker FT: Qwen3-Reranker", "S1Rank question (untuned / Kev iso)"]
    short = {"Qwen3-0.6B (untuned)": "Qwen3-0.6B", "Kev-0.6B joint ≈": "Kev-0.6B joint",
             "Kev-0.6B isolated": "Kev-0.6B iso", "Qwen3-Reranker-0.6B": "QR-0.6B", "Qwen3-8B (untuned)": "Qwen3-8B",
             "Kev-8B joint ≈": "Kev-8B joint", "Kev-8B isolated": "Kev-8B iso", "Qwen3-Reranker-8B": "QR-8B",
             "Qwen3-0.6B, S1Rank q.": "Qwen3-0.6B S1R", "Kev-0.6B isolated, S1Rank q.": "Kev-0.6B iso S1R",
             "Qwen3-8B, S1Rank q.": "Qwen3-8B S1R", "Kev-8B isolated, S1Rank q.": "Kev-8B iso S1R"}
    fig, ax = plt.subplots(figsize=(7.2, 4.9), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_xscale("log")
    fr = sorted([p for p in pts if p["frontier"]], key=lambda p: p["gs"])
    if len(fr) > 1:
        xs, ys = [], []
        for i, p in enumerate(fr):
            if i:
                xs.append(p["gs"])
                ys.append(fr[i - 1]["ndcg"] * 100)
            xs.append(p["gs"])
            ys.append(p["ndcg"] * 100)
        ax.plot(xs, ys, color=AXIS, linewidth=1.5, zorder=1, linestyle="-")
    ax.axhline(bm25 * 100, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    xmin = min(p["gs"] for p in pts) / 1.8
    ax.text(xmin * 1.05, bm25 * 100 + 0.8, f"BM25 {bm25 * 100:.1f} (CPU only)", color=INK2, fontsize=8, va="bottom")
    offsets = {"Qwen3-0.6B": (6, -10), "Qwen3-0.6B S1R": (6, 2), "Kev-0.6B iso": (6, 2), "Kev-0.6B iso S1R": (6, -10),
               "Kev-0.6B joint": (6, -3), "QR-0.6B": (-8, 6), "Qwen3-8B": (-8, -12), "Qwen3-8B S1R": (-8, 6),
               "Kev-8B iso": (8, -10), "Kev-8B iso S1R": (8, 4), "Kev-8B joint": (8, -3), "QR-8B": (8, 2)}
    for p in pts:
        r = role(p)
        big = "8b" in p["system"]
        ax.scatter([p["gs"]], [p["ndcg"] * 100], s=70 if big else 52, marker="o" if big else "s", color=COLORS[r],
                   edgecolor="white", linewidth=1.5, zorder=3)
        lab = short.get(p["label"], p["label"])
        dx, dy = offsets.get(lab, (6, 2))
        ax.annotate(lab, (p["gs"], p["ndcg"] * 100), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                    color=INK, ha="right" if dx < 0 else "left", va="bottom", zorder=4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(xmin, max(p["gs"] for p in pts) * 2.2)
    ax.set_ylim(min(10, min(p["ndcg"] * 100 for p in pts) - 4), max(p["ndcg"] * 100 for p in pts) + 6)
    ax.set_xlabel("GPU-seconds per query (H100, log scale)", color=INK2, fontsize=9)
    ax.set_ylabel("nDCG@10, mean of 7 collections", color=INK2, fontsize=9)
    ax.set_title("Cost vs. quality on the 7 reproduction collections", color=INK, fontsize=11, loc="left")
    used = sorted({role(p) for p in pts})
    handles = [Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=COLORS[r],
                      markeredgecolor="white", label=names[r]) for r in used]
    handles += [Line2D([], [], marker="s", linestyle="", markersize=6, color=INK2, label="0.6B"),
                Line2D([], [], marker="o", linestyle="", markersize=7, color=INK2, label="8B"),
                Line2D([], [], color=AXIS, linewidth=1.5, label="cost-quality frontier")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=7.5,
              frameon=False, labelcolor=INK2, columnspacing=1.2, handletextpad=0.3)
    ticks = [t for t in (0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- (e) bootstrap
BOOT_ROWS = [("BM25", "bm25", "")] + [r for r in EXT_ROWS if "joint" not in r[0]]


def bootstrap_tables(R, n_boot, seed=42):
    lines = ["## (e) Query-bootstrap 95% CIs on the extension averages", "",
             f"Stratified bootstrap ({n_boot:,} resamples): queries are resampled within each sampled set and each "
             "CQADupStack forum (500 / 100 queries), the 9-set average is recomputed (forums averaged first); "
             "percentile intervals, nDCG@10 ×100. Gaps are paired (same resamples).", ""]
    series = {}
    for lab, system, phrasing in BOOT_ROWS:
        per = {}
        for d in EXT8 + CQA:
            if system == "bm25":
                if d in R["bm25"]:
                    per[d] = R["bm25"][d]
            elif (d, key(system, phrasing, d)) in R["alone"]:
                per[d] = R["alone"][(d, key(system, phrasing, d))]
        series[lab] = per
    rng = np.random.default_rng(seed)
    boots = {lab: {} for lab in series}
    for d in EXT8 + CQA:
        have = [lab for lab in series if d in series[lab]]
        if not have:
            continue
        qids = sorted(set.intersection(*[set(series[lab][d].index) for lab in have]))
        idx = rng.integers(0, len(qids), size=(n_boot, len(qids)))
        for lab in have:
            v = series[lab][d].reindex(qids).to_numpy(dtype=float)
            boots[lab][d] = v[idx].mean(axis=1)

    def avg(lab):
        b = boots[lab]
        if not all(d in b for d in EXT8 + CQA):
            return None, None
        point = ext_mean({d: float(series[lab][d].mean()) for d in EXT8 + CQA})[0]
        dist = (sum(b[d] for d in EXT8) + np.mean([b[f] for f in CQA], axis=0)) / 9
        return point, dist

    res = {}
    lines += ["| System | 9-set avg | 95% CI | ± half-width |", "|---|---|---|---|"]
    for lab, *_ in BOOT_ROWS:
        point, dist = avg(lab)
        if point is None:
            n = ext_mean({d: 1.0 for d in boots[lab]})[1]
            if n:
                lines.append(f"| {lab} | pending ({n}/9) ||| ")
            continue
        lo, hi = np.percentile(dist, [2.5, 97.5])
        res[lab] = (point, lo, hi)
        lines.append(f"| {lab} | {fmt(point)} | [{fmt(lo)}, {fmt(hi)}] | ±{100 * (hi - lo) / 2:.1f} |")
    gaps = []
    for b in ("0.6B", "8B"):
        gaps += [(f"Qwen3-Reranker-{b} − Kev-{b} isolated (paper q./web instr.)",
                  f"Qwen3-Reranker-{b}, web instr.", f"Kev-{b} isolated, answer q."),
                 (f"Kev-{b} isolated − Qwen3-{b} (paper q.)", f"Kev-{b} isolated, answer q.", f"Qwen3-{b}, answer q."),
                 (f"Qwen3-{b}: task − answer q.", f"Qwen3-{b}, task q.", f"Qwen3-{b}, answer q."),
                 (f"Kev-{b} isolated: task − answer q.", f"Kev-{b} isolated, task q.", f"Kev-{b} isolated, answer q."),
                 (f"Qwen3-Reranker-{b}: task − web instr.", f"Qwen3-Reranker-{b}, task instr.",
                  f"Qwen3-Reranker-{b}, web instr.")]
    lines += ["", "| Gap | Δ 9-set avg | 95% CI | ± half-width |", "|---|---|---|---|"]
    gap_res = {}
    for name, x, y in gaps:
        px, dx = avg(x)
        py, dy = avg(y)
        if px is None or py is None:
            lines.append(f"| {name} | pending ||| ")
            continue
        lo, hi = np.percentile(dx - dy, [2.5, 97.5])
        gap_res[name] = (px - py, lo, hi)
        lines.append(f"| {name} | {100 * (px - py):+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
                     f"±{100 * (hi - lo) / 2:.1f} |")
    # per-set half-widths
    lines += ["", "Per-set 95% CI half-widths (±, nDCG@10 ×100; CQADup = forum average):", "",
              "| System | " + " | ".join(LABEL[d] for d in EXT9) + " |", "|---" * (len(EXT9) + 1) + "|"]
    hw_max = 0.0
    for lab, *_ in BOOT_ROWS:
        b = boots[lab]
        if not b:
            continue
        cells = []
        for d in EXT9:
            if d == "cqadupstack":
                dist = np.mean([b[f] for f in CQA], axis=0) if all(f in b for f in CQA) else None
            else:
                dist = b.get(d)
            if dist is None:
                cells.append("–")
                continue
            lo, hi = np.percentile(dist, [2.5, 97.5])
            cells.append(f"{100 * (hi - lo) / 2:.1f}")
            hw_max = max(hw_max, 100 * (hi - lo) / 2)
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    return lines, res, gap_res, hw_max


# ----------------------------------------------------------------------------------------------- findings
SHORT = {"Qwen3-0.6B (untuned)": "Qwen3-0.6B", "Kev-0.6B joint ≈": "Kev-0.6B joint", "Kev-0.6B joint": "Kev-0.6B joint",
         "Kev-0.6B isolated": "Kev-0.6B iso", "Qwen3-Reranker-0.6B": "QR-0.6B", "Qwen3-8B (untuned)": "Qwen3-8B",
         "Kev-8B joint ≈": "Kev-8B joint", "Kev-8B joint": "Kev-8B joint", "Kev-8B isolated": "Kev-8B iso",
         "Qwen3-Reranker-8B": "QR-8B"}


def findings(depth, bm, fus, agr, agree_per_set, cost, boot, gaps, hw_set_max):
    """3-6 bullets, every number taken from the tables above; claims are phrased from the numbers."""
    f = []
    x100 = lambda v: f"{100 * v:.1f}"  # noqa: E731
    repro_labels = [r[0] for r in REPRO_ROWS[:8]]
    # (a) depth
    if all(lab in depth for lab in repro_labels):
        early = [lab for lab in repro_labels if depth[lab][1] < 100]
        late = [lab for lab in repro_labels if depth[lab][1] == 100]
        txt = "; ".join(f"{SHORT[lab]} {x100(depth[lab][0][depth[lab][1]])} at k={depth[lab][1]} vs "
                        f"{x100(depth[lab][0][100])} at k=100 ({depth[lab][2]}/7 sets peak below 100)" for lab in early)
        above = [SHORT[lab] for lab in early if max(depth[lab][0].values()) > bm["repro"]]
        s = (f"**Depth.** On the 7 reproduction sets, {len(early)} of 8 systems peak before k=100: {txt}. "
             + ("None of them beats BM25 (" + x100(bm["repro"]) + ") at any depth" if not above else
                "Of these, only " + ", ".join(above) + (" beats" if len(above) == 1 else " beat") + " BM25 ("
                + x100(bm["repro"]) + ") at any depth") + ". "
             + "Peaking at k=100: " + "; ".join(
                 f"{SHORT[lab]} {x100(depth[lab][0][10])} → {x100(depth[lab][0][100])} from k=10 to 100" for lab in late)
             + ".")
        ext = [lab for lab in depth if lab not in dict((r[0], 1) for r in REPRO_ROWS)]
        e_early = [lab for lab in ext if depth[lab][1] < 100]
        e_rr = [lab for lab in ext if "Reranker" in lab]
        if ext:
            s += (f" Extension ({len(ext)} finished rows): {len(e_early)} peak before k=100"
                  + (", all of them untuned or Kev rows" if all("Reranker" not in x for x in e_early) else "")
                  + "".join("; e.g. " + "; ".join(ex) for ex in [[
                      f"{lab} {x100(depth[lab][0][depth[lab][1]])} at k={depth[lab][1]} vs {x100(depth[lab][0][100])}"
                      for lab in e_early if "8B" in lab]] if ex)
                  + (". Every Qwen3-Reranker row peaks at k=100" if all(depth[x][1] == 100 for x in e_rr) else "")
                  + ".")
        f.append(s)
    # (b) fusion
    g = lambda lab: fus.get(("repro", lab))  # noqa: E731
    small = [lab for lab in ("Qwen3-0.6B (untuned)", "Kev-0.6B isolated", "Kev-0.6B joint") if g(lab)]
    if small and g("Kev-8B isolated") and g("Qwen3-Reranker-8B"):
        rescued = [lab for lab in small if g(lab)["fused"] > bm["beir5"] + 0.005]
        ext_small = [fus.get(("ext", lab + ", answer q.")) for lab in small]
        s = ("**Fusion, decision models.** " + (
            "On BEIR-5, fusion does not lift the 0.6B models more than 0.5 points above BM25" if not rescued else
            "On BEIR-5, fusion lifts " + ", ".join(SHORT[x] for x in rescued) + " more than 0.5 points above BM25")
            + ": α* = " + "/".join(f"{g(lab)['alpha']:.2f}" for lab in small) + " ("
            + "/".join(SHORT[lab] for lab in small) + "), BEIR-5 fused " + "/".join(x100(g(lab)["fused"]) for lab in small)
            + f" vs BM25 {x100(bm['beir5'])} (DL19+20, in-sample: "
            + "/".join(x100(g(lab)["dl_fused"]) for lab in small) + f" vs {x100(bm['dl'])})")
        if all(v is not None for v in ext_small[:2]):
            s += ", extension " + "/".join(x100(v["fused"]) for v in ext_small[:2]) + f" vs {x100(bm['ext'])}"
        k8, j8, q8, u8 = g("Kev-8B isolated"), g("Kev-8B joint"), g("Qwen3-Reranker-8B"), g("Qwen3-8B (untuned)")
        s += (f". At 8B it helps Kev: Kev-8B iso {x100(k8['alone'])} → {x100(k8['fused'])} on BEIR-5 (α* = "
              f"{k8['alpha']:.2f}; significantly better than alone on {k8['sig_alone'][0]}/{k8['sig_alone'][2]} sets)")
        if j8:
            s += (f", Kev-8B joint {x100(j8['alone'])} → {x100(j8['fused'])}"
                  + (f" (still below BM25, significantly on {j8['sig_bm25'][1]}/{j8['sig_bm25'][2]})"
                     if j8["fused"] < bm["beir5"] else ""))
        if u8:
            s += (f"; it helps the untuned Qwen3-8B too ({x100(u8['alone'])} → {x100(u8['fused'])}, α* = "
                  f"{u8['alpha']:.2f}), so after fusion Kev-8B iso − untuned Qwen3-8B is "
                  f"{100 * (k8['fused'] - u8['fused']):+.1f} points on BEIR-5 (alone: "
                  f"{100 * (k8['alone'] - u8['alone']):+.1f})")
        s += (f"; fused Kev-8B iso stays {x100(q8['alone'] - k8['fused'])} points below Qwen3-Reranker-8B alone "
              f"({x100(q8['alone'])})." if k8["fused"] < q8["alone"] else ".")
        f.append(s)
    r6, r8, u8 = g("Qwen3-Reranker-0.6B"), g("Qwen3-Reranker-8B"), g("Qwen3-8B (untuned)")
    e6, e8 = fus.get(("ext", "Qwen3-Reranker-0.6B, web instr.")), fus.get(("ext", "Qwen3-Reranker-8B, web instr."))
    eu8 = fus.get(("ext", "Qwen3-8B (untuned), answer q."))
    if r6 and r8:
        s = (f"**Fusion, rerankers and RRF.** The DL-tuned weight is α* = {r6['alpha']:.2f} (QR-0.6B) and "
             f"{r8['alpha']:.2f} (QR-8B), so interpolation moves BEIR-5 by {100 * (r6['fused'] - r6['alone']):+.1f}/"
             f"{100 * (r8['fused'] - r8['alone']):+.1f}")
        if e6 and e8:
            s += (f" and the extension by {100 * (e6['fused'] - e6['alone']):+.1f}/"
                  f"{100 * (e8['fused'] - e8['alone']):+.1f}")
        s += (f"; RRF {'hurts' if r8['rrf'] < r8['alone'] else 'helps'} them (QR-8B {x100(r8['alone'])} → "
              f"{x100(r8['rrf'])} on BEIR-5" + (f", {x100(e8['alone'])} → {x100(e8['rrf'])} on the extension" if e8
                                                else "") + ")")
        if u8:
            s += (f". For the untuned Qwen3-8B, interpolation and RRF both help: BEIR-5 {x100(u8['alone'])} → "
                  f"{x100(u8['fused'])} fused / {x100(u8['rrf'])} RRF"
                  + (f", extension {x100(eu8['alone'])} → {x100(eu8['fused'])} / {x100(eu8['rrf'])}" if eu8 else ""))
        u6 = g("Qwen3-0.6B (untuned)")
        if u8 and u6 and u8.get("fused_p") == u8.get("fused_p") and u6.get("fused_p") == u6.get("fused_p"):
            s += (f". Interpolating the raw P(yes) instead of its min-max log-odds fails where P saturates: α*_P = "
                  f"{u8['alpha_p']:.2f} / {u6['alpha_p']:.2f} (Qwen3-8B / Qwen3-0.6B) and BEIR-5 "
                  f"{x100(u8['fused_p'])} / {x100(u6['fused_p'])}, i.e. the model alone or BM25 "
                  f"({x100(u8['alone'])} / {x100(bm['beir5'])})")
        f.append(s + ".")
    # (c) agreement
    x, y, z = agr.get(("8b", "untuned ↔ Kev iso")), agr.get(("8b", "Kev iso ↔ reranker")), agr.get(("8b", "untuned ↔ reranker"))
    if x and y and x[1][1] == 7 and y[1][1] == 7:
        pu, pr = agree_per_set.get(("8b", "untuned ↔ Kev iso"), {}), agree_per_set.get(("8b", "Kev iso ↔ reranker"), {})
        n_u = [d for d in REPRO if d in pu and d in pr and pu[d][1] > pr[d][1]]
        exc = [LABEL[d] for d in REPRO if d in pu and d in pr and d not in n_u]
        closer = ("more like its untuned sibling than like Qwen3-Reranker-8B" if x[1][0] > y[1][0] else
                  "more like Qwen3-Reranker-8B than like its untuned sibling")
        s = (f"**Agreement.** At 8B, Kev isolated ranks {closer}: RBO {x[1][0]:.3f} vs "
             f"{y[1][0]:.3f} (τ {x[0][0]:.3f} vs {y[0][0]:.3f}) on the 7 sets, closer to the untuned model on "
             f"{len(n_u)}/7" + (f" (not on {', '.join(exc)})" if exc else "")
             + (f"; untuned ↔ reranker {z[1][0]:.3f}" if z else ""))
        if x[3][1] == 8 and y[3][1] == 8:
            s += f"; extension without CQADupStack {x[3][0]:.3f} vs {y[3][0]:.3f}"
        a6 = [agr.get(("0.6b", p)) for p in ("untuned ↔ Kev iso", "Kev iso ↔ reranker", "untuned ↔ reranker")]
        if all(a6):
            s += (f". At 0.6B the three rank almost independently (RBO {min(v[1][0] for v in a6):.3f}–"
                  f"{max(v[1][0] for v in a6):.3f}; random ≈ 0.10), Kev-0.6B no closer to its untuned sibling "
                  f"({a6[0][1][0]:.3f}) than to the reranker ({a6[1][1][0]:.3f})"
                  if a6[0][1][0] <= a6[1][1][0] else
                  f". At 0.6B the three rank almost independently (RBO {min(v[1][0] for v in a6):.3f}–"
                  f"{max(v[1][0] for v in a6):.3f}; random ≈ 0.10)")
        f.append(s + ".")
    # (d) cost
    c = {p["label"]: p for p in cost}
    if all(lab in c for lab in ("Qwen3-Reranker-0.6B", "Qwen3-Reranker-8B", "Kev-8B isolated", "Qwen3-8B (untuned)")):
        q6, q8, k8, u8c = (c[lab] for lab in ("Qwen3-Reranker-0.6B", "Qwen3-Reranker-8B", "Kev-8B isolated",
                                               "Qwen3-8B (untuned)"))
        fr = [SHORT.get(p["label"], p["label"]) for p in sorted(cost, key=lambda p: p["gs"]) if p["frontier"]]
        s = (f"**Cost (H100, per query).** Frontier: {', '.join(fr)}. QR-0.6B needs {q6['gs']:.2f} GPU-s and "
             f"{q6['kj']:.2f} kJ for {x100(q6['ndcg'])}, QR-8B {q8['gs']:.2f} GPU-s and {q8['kj']:.2f} kJ for "
             f"{x100(q8['ndcg'])}; Kev-8B iso {k8['gs']:.2f} GPU-s and {k8['kj']:.2f} kJ "
             f"({k8['gs'] / q8['gs']:.1f}× / {k8['kj'] / q8['kj']:.1f}× QR-8B) for {x100(k8['ndcg'])}")
        if "Kev-8B joint ≈" in c:
            j = c["Kev-8B joint ≈"]
            s += f", Kev-8B joint {j['gs']:.2f} GPU-s for {x100(j['ndcg'])}"
        s += (f". Untuned Qwen3-8B has the same size and fp32 weights and needs {u8c['gs']:.2f} GPU-s, so Kev's "
              f"{k8['gs'] / u8c['gs']:.1f}× comes from its inference path as run (kev package, LoRA), not model size.")
        f.append(s)
    # (e) CIs
    if boot:
        hw = [100 * (hi - lo) / 2 for _, lo, hi in boot.values()]
        incl0 = [n for n, (gg, lo, hi) in gaps.items() if lo <= 0 <= hi]
        s = (f"**Extension CIs.** The 9-set averages have 95% half-widths of ±{min(hw):.1f} to ±{max(hw):.1f} "
             f"points (single sets up to ±{hw_set_max:.1f}). Gaps: " + "; ".join(
                 f"{n} {100 * gg:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]" for n, (gg, lo, hi) in gaps.items()) + ". "
             + (f"Only {', '.join(incl0)} include{'s' if len(incl0) == 1 else ''} 0." if incl0 else
                "None includes 0."))
        pend = 10 - len(gaps)
        if pend:
            s += f" {pend} of 10 gaps pending (runs not merged yet)."
        f.append(s)
    return ["## Findings", ""] + [f"- {x}" for x in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(C, "results", "extra_analyses.md"))
    ap.add_argument("--fig", default=os.path.join(C, "results", "figures", "fig4_cost_frontier.png"))
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    t0 = time.time()
    R = collect()
    la, depth, bm7, bme = depth_tables(R)
    lb, fus = fusion_tables(R)
    lc, agr = agreement_tables(R)
    ld, cost = cost_table(R, a.fig)
    le, boot, gaps, hw_max = bootstrap_tables(R, a.boot)
    bm_b = set_mean({d: float(R["bm25"][d].mean()) for d in BEIR5 if d in R["bm25"]}, BEIR5)[0]
    bm_dl = set_mean({d: float(R["bm25"][d].mean()) for d in DL if d in R["bm25"]}, DL)[0]
    lf = findings(depth, {"repro": bm7, "beir5": bm_b, "ext": bme, "dl": bm_dl}, fus, agr, R["agree"], cost, boot,
                  gaps, hw_max)
    pend = []
    for lab, system, phrasing in EXT_ROWS:
        miss = [d for d in EXT8 + CQA if (d, key(system, phrasing, d)) not in R["alone"]]
        if miss and len(miss) < len(EXT8 + CQA):
            sets = sorted({"cqadupstack (" + str(sum(m.startswith("cqa") for m in miss)) + " forums)"
                           if m.startswith("cqa") else m for m in miss})
            pend.append(f"{lab}: {', '.join(sets)}")
    head = [f"Analyses of our stored per-pair outputs (no new model runs), by `repro/extra_analyses.py` "
            f"({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}; {R['n_cfg']} merged configurations). "
            "nDCG@10 ×100 from the authors' `cdm.evaluation.evaluate`; fused and compared rankings break score ties by "
            "BM25 rank, depth runs keep the stored scores.",
            ""]
    if pend:
        head += ["Pending (no merged run yet): " + "; ".join(pend) + ".", ""]
    text = "\n".join(head + la + [""] + lb + [""] + lc + [""] + ld + [""] + le + [""] + lf) + "\n"
    with open(a.out, "w") as f:
        f.write(text)
    print(text)
    log(f"done in {time.time() - t0:.0f}s -> {a.out}, {a.fig}")


if __name__ == "__main__":
    main()
