"""
Why does Kev's joint mode collapse? (results/joint_anatomy.md). Zero GPU: reads only stored outputs.

Kev-0.6B and Kev-8B, joint vs isolated mode, the paper's (answer) question, on the 7 reproduction sets.
  (i)   per-query joint - isolated nDCG@10 gap vs the state length in tokens (shard responses.jsonl.gz:
        usage.input_tokens summed over a query's states / number of states; bins <8k, 8-16k, 16-32k, >32k) and vs
        window splits (states per query - 1);
  (ii)  position effects: mean P(yes) by BM25 position decile, joint vs isolated, relevant vs non-relevant passages
        (relevant = grade >= 2 on TREC DL, >= 1 on BEIR; unjudged = non-relevant), and within-query AUC by state half;
  (iii) lag test: per query, Spearman(joint P(D_i), isolated P(D_{i+s})) for s = -3..3 and the partial Spearman given
        isolated P(D_i), averaged per collection and then over collections, with a query-bootstrap CI (queries
        resampled within each collection); null pair: Kev-8B isolated vs untuned Qwen3-8B (both isolated scorers);
  (iv)  window sweep: nDCG@10 vs candidates per state k (k = 1 isolated, k = 100 joint) and reversed candidate order,
        on dl19 dl20 trec-covid scifact (s100); runs without a merged perquery.csv print "pending".

  PYTHONPATH=<decision-rerank>/src python joint_anatomy.py [--work <cs291a_work>] [--out <CS291A>/results/joint_anatomy.md]
"""

import argparse
import glob
import gzip
import json
import os
import random
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from cdm.runs import read_qrels

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = "/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work"
REPRO = ["dl19", "dl20", "trec-covid", "nfcorpus", "scifact", "touche", "dbpedia"]
LABEL = {"dl19": "DL19", "dl20": "DL20", "trec-covid": "COVID", "nfcorpus": "NFC", "scifact": "SciF",
         "touche": "Touché", "dbpedia": "DBP"}
THR = {d: (2 if d.startswith("dl") else 1) for d in REPRO}
SIZES = [("0.6b", "0.6B"), ("8b", "8B")]
BINS = [(0, 8000, "<8k"), (8000, 16000, "8-16k"), (16000, 32000, "16-32k"), (32000, 10 ** 9, ">32k")]
SHIFTS = list(range(-3, 4))
N_BOOT = 1000
SWEEP_SETS = [("dl19", ""), ("dl20", ""), ("trec-covid", ""), ("scifact", "s100")]
SWEEP_K = [2, 5, 10, 25, 50]


# ---------------------------------------------------------------- loading
def odir(work, ds, system, ph, subset=""):
    return os.path.join(work, "outputs", ds, "bm25-d100", system, ph, *([subset] if subset else []))


def ready(work, ds, system, ph, subset=""):
    return os.path.exists(os.path.join(odir(work, ds, system, ph, subset), "perquery.csv"))


def perquery(work, ds, system, ph, subset=""):
    p = os.path.join(odir(work, ds, system, ph, subset), "perquery.csv")
    if not os.path.exists(p):
        return None
    return pd.read_csv(p, dtype={"qid": str}).set_index("qid")["nDCG@10"]


def scores(work, ds, system, ph, subset=""):
    """qid -> probabilities in BM25 order (index = first_stage_rank - 1), and qid -> docids in the same order."""
    rows = {}
    with gzip.open(os.path.join(odir(work, ds, system, ph, subset), "scores.jsonl.gz"), "rt") as f:
        for line in f:
            r = json.loads(line)
            rows.setdefault(r["qid"], []).append((r["first_stage_rank"], r["docid"], r["prob"]))
    probs, docs = {}, {}
    for q, v in rows.items():
        v.sort()
        probs[q] = np.array([x[2] for x in v], dtype=float)
        docs[q] = [x[1] for x in v]
    return probs, docs


def states(work, ds, system, ph):
    """qid -> (number of states, summed input tokens, summed candidates), from the shard responses of a merged run."""
    out = {}
    for path in sorted(glob.glob(os.path.join(odir(work, ds, system, ph), "shard*of8", "responses.jsonl.gz"))):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                n, t, c = out.get(r["qid"], (0, 0, 0))
                out[r["qid"]] = (n + 1, t + r["usage"]["input_tokens"], c + r["n"])
    return out


def boot_mean_ci(x, n=N_BOOT, seed=42):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def ols(y, X):
    """OLS coefficients and classical 95% CIs."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sigma2 = resid @ resid / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.pinv(X.T @ X)))
    return beta, beta - 1.96 * se, beta + 1.96 * se


def within_auc(probs, labels):
    """Pooled within-query AUC: P(a relevant candidate scores above a non-relevant one of the same query), ties 1/2.
    probs/labels: lists of per-query arrays. Returns (AUC, number of (rel, non-rel) pairs)."""
    num = den = 0.0
    for p, y in zip(probs, labels):
        nr, nn = int(y.sum()), int((~y).sum())
        if nr == 0 or nn == 0:
            continue
        r = stats.rankdata(p)
        num += r[y].sum() - nr * (nr + 1) / 2
        den += nr * nn
    return (num / den if den else float("nan")), den


# ---------------------------------------------------------------- (i) state length and splits
def length_section(data):
    lines = ["## (i) Joint − isolated gap vs state length and window splits", "",
             "Per query: gap = joint − isolated nDCG@10 (×100); tokens/state = summed `usage.input_tokens` of the "
             "query's joint states / number of states; cands/state = candidates per state (from the shard responses). "
             "Queries without BM25 candidates (15 on NFCorpus) have no state and are left out. 95% CI: query "
             "bootstrap.", ""]
    out, fe = {}, {}
    for size, S in SIZES:
        qs = data["q"].get(size)
        if qs is None or qs.empty:
            lines += [f"Kev-{S}: pending", ""]
            continue
        lines += [f"**Kev-{S}** ({len(qs)} queries)", "",
                  "| tokens/state | queries | collections (queries) | cands/state | isolated | joint | gap [95% CI] | "
                  "joint/isolated |", "|---|---|---|---|---|---|---|---|"]
        for lo, hi, name in BINS:
            b = qs[(qs.tok >= lo) & (qs.tok < hi)]
            if b.empty:
                lines.append(f"| {name} | 0 | | | | | | |")
                continue
            c = boot_mean_ci(b.gap)
            comp = ", ".join(f"{LABEL[d]} {n}" for d, n in b.ds.value_counts().reindex(REPRO).dropna().astype(int).items())
            lines.append(f"| {name} | {len(b)} | {comp} | {b.cps.mean():.0f} | {b.iso.mean():.1f} | {b.joint.mean():.1f} "
                         f"| {b.gap.mean():+.1f} [{c[0]:+.1f}, {c[1]:+.1f}] | {b.joint.mean() / b.iso.mean():.2f} |")
            out[(size, name)] = (len(b), b.iso.mean(), b.joint.mean(), b.gap.mean(), c[0], c[1])
        lines.append("")
        D = pd.get_dummies(qs.ds).to_numpy(float)
        lt, lc = np.log2(qs.tok.to_numpy(float)), np.log2(qs.cps.to_numpy(float))
        y = qs.gap.to_numpy(float)
        b1, l1, h1 = ols(y, np.column_stack([D, lt]))
        b2, l2, h2 = ols(y, np.column_stack([D, lt, lc]))
        fe[size] = ((b1[-1], l1[-1], h1[-1]), (b2[-2], l2[-2], h2[-2]), (b2[-1], l2[-1], h2[-1]))
    lines += ["Per collection: median tokens/state, queries with a split state, mean gap and the within-collection "
              "Spearman ρ(tokens/state, gap).", "",
              "| Collection | median tokens/state | split queries | gap 0.6B | ρ 0.6B (p) | gap 8B | ρ 8B (p) |",
              "|---|---|---|---|---|---|---|"]
    for ds in REPRO:
        cells, med, spl = [], None, None
        for size, _ in SIZES:
            qs = data["q"].get(size)
            d = qs[qs.ds == ds] if qs is not None and not qs.empty else pd.DataFrame()
            if d.empty:
                cells += ["pending", ""]
                continue
            med, spl = d.tok.median(), int((d.splits > 0).sum())
            r = stats.spearmanr(d.tok, d.gap)
            cells += [f"{d.gap.mean():+.1f}", f"{r.statistic:+.2f} ({r.pvalue:.2g})"]
        head = f"| {LABEL[ds]} | {med:,.0f} | {spl} | " if med is not None else f"| {LABEL[ds]} | pending | | "
        lines.append(head + " | ".join(cells) + " |")
    lines += ["", "Collection fixed-effects OLS of the gap (nDCG points per doubling, 95% CI): (a) on log2 tokens/state; "
              "(b) on log2 tokens/state and log2 cands/state together (NFCorpus has many queries with < 100 BM25 hits, "
              "so its short states are also small ones).", "",
              "| Model | (a) tokens | (b) tokens | (b) cands |", "|---|---|---|---|"]
    for size, S in SIZES:
        if size not in fe:
            lines.append(f"| Kev-{S} | pending | | |")
            continue
        lines.append(f"| Kev-{S} | " + " | ".join(f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]" for m, lo, hi in fe[size]) + " |")
    lines += ["", "Window splits (a state over Kev's 64k-token limit is halved). Only Touché has split queries:", "",
              "| Model | Touché, 0 splits: queries, gap | ≥ 1 split: queries, gap | median tokens/state (0 / ≥ 1) |",
              "|---|---|---|---|"]
    for size, S in SIZES:
        qs = data["q"].get(size)
        if qs is None or qs.empty:
            lines.append(f"| Kev-{S} | pending | | |")
            continue
        t = qs[qs.ds == "touche"]
        a, b = t[t.splits == 0], t[t.splits > 0]
        lines.append(f"| Kev-{S} | {len(a)}, {a.gap.mean():+.1f} | {len(b)}, {b.gap.mean():+.1f} | "
                     f"{a.tok.median():,.0f} / {b.tok.median():,.0f} |")
        out[(size, "split")] = (len(a), a.gap.mean(), len(b), b.gap.mean(), b.tok.min(), b.tok.max())
    lines.append("")
    return lines, out, fe


# ---------------------------------------------------------------- (ii) position
def position_section(data):
    lines = ["## (ii) Position: mean P(yes) by BM25 position decile", "",
             "Mean over the 7 collections of each collection's mean P(yes) per decile of the BM25 rank (1-10, ..., "
             "91-100; in joint mode also the position in the state, except in split Touché states). rel = relevant "
             "(grade ≥ 2 on DL, ≥ 1 on BEIR), non = judged non-relevant or unjudged; sep = rel − non.", ""]
    lines += ["| Model | Row | " + " | ".join(f"{10 * i + 1}-{10 * i + 10}" for i in range(10)) + " |",
              "|---" * 12 + "|"]
    out = {}
    for size, S in SIZES:
        tabs = {}
        for mode in ("iso", "joint"):
            for grp in ("rel", "non"):
                per = [[np.mean(v) if len(v) else np.nan for v in data["pos"][(size, mode, ds)][grp]]
                       for ds in REPRO if (size, mode, ds) in data["pos"]]
                tabs[(mode, grp)] = np.nanmean(np.array(per), axis=0) if per else None
        if any(v is None for v in tabs.values()):
            lines.append(f"| Kev-{S} | pending |" + " |" * 10)
            continue
        for mode, name in (("iso", "isolated"), ("joint", "joint")):
            for grp in ("rel", "non"):
                lines.append(f"| Kev-{S} | {name} {grp} | " + " | ".join(f"{x:.3f}" for x in tabs[(mode, grp)]) + " |")
        for mode, name in (("iso", "isolated"), ("joint", "joint")):
            sep = tabs[(mode, "rel")] - tabs[(mode, "non")]
            lines.append(f"| Kev-{S} | {name} sep | " + " | ".join(f"{x:+.3f}" for x in sep) + " |")
        out[size] = tabs
    lines += ["", "Within-query AUC (a relevant candidate scored above a non-relevant one of the same query, pairs "
              "pooled over queries) in the first and second half of the BM25 top-100, isolated vs joint. A position "
              "effect of the joint state shows as a larger joint drop from 1-50 to 51-100 than the isolated one.", "",
              "| Collection | 0.6B iso 1-50 / 51-100 | 0.6B joint 1-50 / 51-100 | 8B iso 1-50 / 51-100 | "
              "8B joint 1-50 / 51-100 |", "|---|---|---|---|---|"]
    auc = {}
    for ds in REPRO + ["macro"]:
        cells = []
        for size, _ in SIZES:
            for mode in ("iso", "joint"):
                if ds == "macro":
                    v = [auc[(size, mode, d)] for d in REPRO if (size, mode, d) in auc]
                    if len(v) < len(REPRO):
                        cells.append("pending")
                        continue
                    h = tuple(np.nanmean(np.array(v), axis=0))
                else:
                    a = data["auc"].get((size, mode, ds))
                    if a is None:
                        cells.append("pending")
                        continue
                    h = (a[0][0], a[1][0])
                auc[(size, mode, ds)] = h
                cells.append(f"{h[0]:.3f} / {h[1]:.3f}")
        lines.append(f"| {'mean of 7' if ds == 'macro' else LABEL[ds]} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines, out, auc


# ---------------------------------------------------------------- (iii) lag test
def lag_matrix(J, I, qids):
    """Per query: Spearman(J_i, I_{i+s}) and partial Spearman(J_i, I_{i+s} | I_i) for every s in SHIFTS."""
    R = np.full((len(qids), len(SHIFTS)), np.nan)
    P = np.full((len(qids), len(SHIFTS)), np.nan)
    for a, q in enumerate(qids):
        pj, pi = J[q], I[q]
        n = min(len(pj), len(pi))
        if n < 10:
            continue
        for b, s in enumerate(SHIFTS):
            if s < 0:
                x, y, z = pj[-s:n], pi[: n + s], pi[-s:n]
            else:
                x, y, z = pj[: n - s], pi[s:n], pi[: n - s]
            x, y, z = stats.rankdata(x), stats.rankdata(y), stats.rankdata(z)
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            rxy = np.corrcoef(x, y)[0, 1]
            R[a, b] = rxy
            if s != 0 and np.std(z) > 0:
                rxz, ryz = np.corrcoef(x, z)[0, 1], np.corrcoef(y, z)[0, 1]
                den = np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
                if den > 1e-9:
                    P[a, b] = (rxy - rxz * ryz) / den
    return R, P


def macro_boot(mats, seed=42):
    """Per-collection (queries x shifts) matrices -> macro mean over collections and bootstrap draws (queries
    resampled within collection; the same seed gives the same draws for matrices of the same shapes)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        point = np.nanmean([np.nanmean(m, axis=0) for m in mats], axis=0)
        rng = np.random.default_rng(seed)
        idx = [rng.integers(0, len(m), size=(N_BOOT, len(m))) for m in mats]
        draws = np.array([np.nanmean([np.nanmean(m[ix[b]], axis=0) for m, ix in zip(mats, idx)], axis=0)
                          for b in range(N_BOOT)])
    return point, draws


def pct(d):
    return np.percentile(d, 2.5, axis=0), np.percentile(d, 97.5, axis=0)


LAG_PAIRS = [("Kev-0.6B joint vs Kev-0.6B isolated", ("kev-0.6b-joint", "answer"), ("kev-0.6b-isolated", "answer")),
             ("Kev-8B joint vs Kev-8B isolated", ("kev-8b-joint", "answer"), ("kev-8b-isolated", "answer")),
             ("null: Kev-8B isolated vs Qwen3-8B (untuned)", ("kev-8b-isolated", "answer"),
              ("qwen3-8b-prompted-answer", "none")),
             ("Kev-0.6B joint, reversed order vs Kev-0.6B isolated", ("kev-0.6b-joint-rev", "answer"),
              ("kev-0.6b-isolated", "answer")),
             ("Kev-8B joint, reversed order vs Kev-8B isolated", ("kev-8b-joint-rev", "answer"),
              ("kev-8b-isolated", "answer"))]
NULL = LAG_PAIRS[2][0]


def lag_section(work, data):
    lines = ["## (iii) Lag test: does the joint answer for document i come from its neighbours?", "",
             "ρ(s) = per-query Spearman between the first model's P(D_i) and the second's P(D_{i+s}) (i = BM25 rank = "
             "position in the joint state; s < 0: a document earlier in the state), averaged per collection, then "
             "over the collections. 95% CI: query bootstrap within collection (1,000 resamples). The null pair are "
             "two isolated scorers (no shared state), so its ρ(±s) is what the similarity of BM25 neighbours alone "
             "produces. asym = ρ(−1) − ρ(+1). In the reversed-order runs D_{i+1} is the earlier document in the "
             "state, so a leak that follows the state order would turn asym negative.", ""]
    mats = {}  # (pair, ds) -> (R, P, qids)
    i0, im, ip = SHIFTS.index(0), SHIFTS.index(-1), SHIFTS.index(1)
    for name, a, b in LAG_PAIRS:
        for ds in REPRO:
            if ready(work, ds, *a) and ready(work, ds, *b):
                J, I = data["probs"](ds, *a), data["probs"](ds, *b)
                qids = sorted(set(J) & set(I))
                R, P = lag_matrix(J, I, qids)
                mats[(name, ds)] = (R, P, tuple(qids))

    def boot(name, sets):
        pt, draws = macro_boot([mats[(name, ds)][0] for ds in sets])
        ppt, pdraws = macro_boot([mats[(name, ds)][1] for ds in sets])
        return dict(pt=pt, draws=draws, ppt=ppt, pdraws=pdraws, sets=tuple(sets),
                    qsets=tuple(mats[(name, ds)][2] for ds in sets))

    res = {}
    lines += ["| Pair | " + " | ".join(f"ρ(s={s:+d})" for s in SHIFTS) + " | asym |", "|---" * (len(SHIFTS) + 2) + "|"]
    plines = ["", "Partial Spearman of the first model's P(D_i) with the second's P(D_{i+s}) given the second's own "
              "P(D_i): what a neighbour's isolated judgement adds beyond the document's own.", "",
              "| Pair | " + " | ".join(f"s={s:+d}" for s in SHIFTS if s) + " |", "|---" * len(SHIFTS) + "|"]
    for name, _, _ in LAG_PAIRS:
        sets = [ds for ds in REPRO if (name, ds) in mats]
        if not sets:
            lines.append(f"| {name} | " + "pending | " * len(SHIFTS) + " |")
            plines.append(f"| {name} | " + "pending | " * (len(SHIFTS) - 1))
            continue
        r = res[name] = boot(name, sets)
        lo, hi = pct(r["draws"])
        plo, phi = pct(r["pdraws"])
        alo, ahi = pct(r["draws"][:, im] - r["draws"][:, ip])
        tag = "" if len(sets) == len(REPRO) else f" ({len(sets)}/7 sets: {','.join(LABEL[d] for d in sets)})"
        lines.append(f"| {name}{tag} | " + " | ".join(f"{p:.3f} [{l:.3f}, {h:.3f}]" for p, l, h in zip(r["pt"], lo, hi))
                     + f" | {r['pt'][im] - r['pt'][ip]:+.3f} [{alo:+.3f}, {ahi:+.3f}] |")
        plines.append(f"| {name}{tag} | " + " | ".join(f"{r['ppt'][k]:+.3f} [{plo[k]:+.3f}, {phi[k]:+.3f}]"
                                                         for k, s in enumerate(SHIFTS) if s) + " |")
    lines += plines + [""]
    # Paired excess over the null on the same collections and queries (-> the same bootstrap draws).
    lines += ["Excess over the null pair on the same collections (pair − null, paired query bootstrap): ρ(0), partial "
              "ρ at s = −1 and s = +1, asym. The forward joint runs are repeated on the collections of the "
              "reversed-order runs.", "",
              "| Pair | collections | Δρ(0) | Δ partial s=−1 | Δ partial s=+1 | Δ asym |", "|---|---|---|---|---|---|"]
    excess, sub = {}, {}
    rows = [(n, None) for n, _, _ in LAG_PAIRS if n != NULL]
    for fwd, rev in ((LAG_PAIRS[0][0], LAG_PAIRS[3][0]), (LAG_PAIRS[1][0], LAG_PAIRS[4][0])):
        if rev in res and len(res[rev]["sets"]) < len(REPRO):
            rows.insert(rows.index((rev, None)), (fwd, res[rev]["sets"]))
    for name, sets in rows:
        sets = sets or (res[name]["sets"] if name in res else None)
        if sets is None or not all((NULL, ds) in mats and (name, ds) in mats for ds in sets):
            lines.append(f"| {name} | | pending | | | |")
            continue
        r, nl = boot(name, sets), boot(NULL, sets)
        sub[(name, tuple(sets))] = r
        if r["qsets"] != nl["qsets"]:
            lines.append(f"| {name} | {','.join(LABEL[d] for d in sets)} | n/a (other queries than the null) | | | |")
            continue
        vals = []
        for v, d in ((r["pt"][i0] - nl["pt"][i0], r["draws"][:, i0] - nl["draws"][:, i0]),
                     (r["ppt"][im] - nl["ppt"][im], r["pdraws"][:, im] - nl["pdraws"][:, im]),
                     (r["ppt"][ip] - nl["ppt"][ip], r["pdraws"][:, ip] - nl["pdraws"][:, ip]),
                     ((r["pt"][im] - r["pt"][ip]) - (nl["pt"][im] - nl["pt"][ip]),
                      (r["draws"][:, im] - r["draws"][:, ip]) - (nl["draws"][:, im] - nl["draws"][:, ip]))):
            vals.append((v, np.percentile(d, 2.5), np.percentile(d, 97.5)))
        excess[(name, tuple(sets))] = vals
        lines.append(f"| {name} | {'all 7' if len(sets) == len(REPRO) else ','.join(LABEL[d] for d in sets)} | "
                     + " | ".join(f"{v:+.3f} [{l:+.3f}, {h:+.3f}]" for v, l, h in vals) + " |")
    lines += ["", "Per collection, ρ(−1) / ρ(0) / ρ(+1):", "",
              "| Pair | " + " | ".join(LABEL[d] for d in REPRO) + " |", "|---" * (len(REPRO) + 1) + "|"]
    for name, _, _ in LAG_PAIRS:
        cells = []
        for ds in REPRO:
            if (name, ds) not in mats:
                cells.append("pending")
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                m = np.nanmean(mats[(name, ds)][0], axis=0)
            cells.append(f"{m[im]:.2f} / {m[i0]:.2f} / {m[ip]:.2f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines, res, excess, sub


# ---------------------------------------------------------------- (iv) window sweep
def sample_qids(work, ds, n, seed=42):
    """The rerank CLI's --sample: random.Random(seed).sample(queries in candidates order, n), sorted by qid."""
    with gzip.open(os.path.join(work, "runs", ds, "bm25-d100", "candidates.jsonl.gz"), "rt") as f:
        qids = [json.loads(line)["qid"] for line in f]
    return sorted(random.Random(seed).sample(qids, n))


def find_run(work, ds, system, subset):
    """A sweep run's (phrasing, subset) with a merged perquery.csv, answer question only (the k = 1 / k = 100 columns
    are answer-question runs, so another question must not stand in for a pending one); the sampled subset first,
    else the full set. None if pending."""
    for sub in ([subset, ""] if subset else [""]):
        if ready(work, ds, system, "answer", sub):
            return "answer", sub
    return None


def position_bias(run, iso, k, reverse, qids):
    """Mean per-query Spearman(position in the state, P) of the run and of the isolated run under the same positions
    (mod k; reversed order: position = n - rank), and the share of top-10 slots that sit in the last ~30% of their
    state, run vs isolated."""
    rr, ri, share_r, share_i = [], [], [], []
    for q in qids:
        pr, pi = run[q], iso[q]
        n = min(len(pr), len(pi))
        if n < 10:
            continue
        idx = np.arange(n)
        if reverse:
            pos, ws = n - 1 - idx, np.full(n, n)
        else:
            pos, ws = idx % k, np.minimum(k, n - (idx // k) * k)  # position in its state, size of that state
        late = pos >= ws - np.maximum(1, np.round(0.3 * ws))  # last ~30% of the state (the last one for k = 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a, b = stats.spearmanr(pos, pr[:n]).statistic, stats.spearmanr(pos, pi[:n]).statistic
        if np.isfinite(a) and np.isfinite(b):
            rr.append(a)
            ri.append(b)
        for p, acc in ((pr[:n], share_r), (pi[:n], share_i)):
            top = np.lexsort((idx, -p))[:10]  # ranking: P, ties by BM25 rank
            acc.append(late[top].mean())
    return float(np.mean(rr)), float(np.mean(ri)), float(np.mean(share_r)), float(np.mean(share_i))


def sweep_section(work):
    lines = ["## (iv) Window sweep: nDCG@10 (×100) vs candidates per state k", "",
             "k = 1 is isolated mode and k = 100 joint mode (existing runs; on SciFact restricted to the same 100 "
             "sampled queries, seed 42). rev: joint state with the candidates in reversed BM25 order. Runs still on "
             "the GPU queue show \"pending\" and fill in on the next run of this script.", ""]
    cols = [1] + SWEEP_K + [100, "rev"]
    lines += ["| Model | Collection | " + " | ".join(f"k={c}" if c != "rev" else "rev" for c in cols) + " |",
              "|---" * (len(cols) + 2) + "|"]
    blines = ["Position bias inside a state: mean per-query Spearman ρ(position in the state, P), run / isolated "
              "mode under the same positions (> 0: later candidates of a state get higher P; relevance alone makes "
              "it ≤ 0, noise 0), and in brackets the share of top-10 slots held by candidates in the last ~30% of "
              "their state (the last one for k = 2), run / isolated; with no position preference it is about 30% "
              "(50% for k = 2) minus the pull of relevance towards early BM25 ranks.", "",
              "| Model | Collection | " + " | ".join(f"k={c}" if c != "rev" else "rev" for c in cols[1:]) + " |",
              "|---" * (len(cols) + 1) + "|"]
    out, bias = {}, {}
    for size, S in SIZES:
        means = {c: [] for c in cols}
        for ds, subset in SWEEP_SETS:
            qsub = sample_qids(work, ds, int(subset[1:])) if subset else None
            cells, bcells = [], []
            iso_p = None
            for c in cols:
                where = None
                if c == 1:
                    where = ("kev-%s-isolated" % size, "answer", "") if ready(work, ds, f"kev-{size}-isolated", "answer") else None
                elif c == 100:
                    where = ("kev-%s-joint" % size, "answer", "") if ready(work, ds, f"kev-{size}-joint", "answer") else None
                else:
                    system = f"kev-{size}-joint-rev" if c == "rev" else f"kev-{size}-w{c}"
                    f = find_run(work, ds, system, subset)
                    where = (system, *f) if f else None
                if where is None:
                    cells.append("pending")
                    if c != 1:
                        bcells.append("pending")
                    continue
                x = perquery(work, ds, *where)
                if qsub is not None:
                    if len(x) == len(qsub) and set(x.index) != set(qsub):
                        cells.append("sample mismatch")
                        if c != 1:
                            bcells.append("")
                        continue
                    x = x.reindex([q for q in qsub if q in x.index])
                v = 100 * x.mean()
                out[(size, ds, c)] = v
                means[c].append(v)
                cells.append(f"{v:.1f}")
                if c == 1:
                    iso_p = scores(work, ds, *where)[0]
                    continue
                if iso_p is None:
                    bcells.append("")
                    continue
                run_p = scores(work, ds, *where)[0]
                b = position_bias(run_p, iso_p, 100 if c in (100, "rev") else c, c == "rev", list(x.index))
                bias[(size, ds, c)] = b
                bcells.append(f"{b[0]:+.2f} / {b[1]:+.2f} ({100 * b[2]:.0f}% / {100 * b[3]:.0f}%)")
            lines.append(f"| Kev-{S} | {LABEL[ds]}{' (s100)' if subset else ''} | " + " | ".join(cells) + " |")
            blines.append(f"| Kev-{S} | {LABEL[ds]}{' (s100)' if subset else ''} | " + " | ".join(bcells) + " |")
        lines.append(f"| Kev-{S} | mean of 4 | " + " | ".join(
            f"{np.mean(means[c]):.1f}" if len(means[c]) == len(SWEEP_SETS) else "pending" for c in cols) + " |")
        for c in cols:
            if len(means[c]) == len(SWEEP_SETS):
                out[(size, "mean", c)] = float(np.mean(means[c]))
    lines += [""] + blines + [""]
    return lines, out, bias


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "joint_anatomy.md"))
    a = ap.parse_args()
    work = a.work
    qrels = {ds: read_qrels(os.path.join(work, "runs", ds, "bm25-d100", "qrels.tsv")) for ds in REPRO}
    cache = {}

    def load(ds, system, ph):
        if (ds, system, ph) not in cache:
            cache[(ds, system, ph)] = scores(work, ds, system, ph)
        return cache[(ds, system, ph)]

    data = {"q": {}, "pos": {}, "auc": {}, "probs": lambda ds, s, p: load(ds, s, p)[0]}
    pend = []
    for size, S in SIZES:
        rows = []
        for ds in REPRO:
            j, i = (f"kev-{size}-joint", "answer"), (f"kev-{size}-isolated", "answer")
            if not (ready(work, ds, *j) and ready(work, ds, *i)):
                pend.append(f"Kev-{S} {LABEL[ds]}")
                continue
            gj, gi = perquery(work, ds, *j), perquery(work, ds, *i)
            st = states(work, ds, *j)
            for q in gj.index.intersection(gi.index):
                if q in st:
                    n, t, c = st[q]
                    rows.append(dict(ds=ds, qid=q, joint=100 * gj[q], iso=100 * gi[q], gap=100 * (gj[q] - gi[q]),
                                     tok=t / n, cps=c / n, splits=n - 1))
            PJ, DJ = load(ds, *j)
            PI, DI = load(ds, *i)
            acc = {m: {"rel": [[] for _ in range(10)], "non": [[] for _ in range(10)]} for m in ("iso", "joint")}
            halves = {m: ([[], []], [[], []]) for m in ("iso", "joint")}  # (probs, labels) per half
            for q in sorted(set(PJ) & set(PI)):
                n = min(len(PJ[q]), len(PI[q]))
                assert DJ[q][:n] == DI[q][:n], (ds, q)  # same candidates at the same BM25 ranks
                g = [qrels[ds].get(q, {}).get(d) for d in DJ[q][:n]]
                rel = np.array([x is not None and x >= THR[ds] for x in g])
                for k in range(n):
                    grp = "rel" if rel[k] else "non"
                    acc["joint"][grp][k // 10].append(PJ[q][k])
                    acc["iso"][grp][k // 10].append(PI[q][k])
                for m, P in (("joint", PJ[q]), ("iso", PI[q])):
                    for h, sl in enumerate((slice(0, 50), slice(50, n))):
                        halves[m][0][h].append(P[:n][sl])
                        halves[m][1][h].append(rel[sl])
            for m in ("iso", "joint"):
                data["pos"][(size, m, ds)] = acc[m]
                data["auc"][(size, m, ds)] = tuple(within_auc(halves[m][0][h], halves[m][1][h]) for h in (0, 1))
        data["q"][size] = pd.DataFrame(rows) if rows else None

    l1, o1, fe = length_section(data)
    l2, o2, auc = position_section(data)
    l3, o3, excess, sub = lag_section(work, data)
    l4, o4, bias = sweep_section(work)

    # ---------------- findings (every number below is computed above)
    fb = ["## Findings", ""]

    def bins_txt(size):
        return "; ".join(f"{nm} {o1[(size, nm)][3]:+.1f} (n={o1[(size, nm)][0]}, joint/isolated "
                         f"{o1[(size, nm)][2] / o1[(size, nm)][1]:.2f})" for _, _, nm in BINS if (size, nm) in o1)

    if "8b" in fe:
        gaps = [o1[("8b", nm)][3] for _, _, nm in BINS if ("8b", nm) in o1]
        (a1, al, ah), (b1, bl, bh), _ = fe["8b"]
        sp = o1.get(("8b", "split"))
        fb.append(f"- Kev-8B degrades with the state length: gap by tokens/state {bins_txt('8b')}"
                  + (" (wider in every bin)" if all(x > y for x, y in zip(gaps, gaps[1:])) else "")
                  + f". It holds within collections too: {a1:+.1f} [{al:+.1f}, {ah:+.1f}] nDCG points per doubling of "
                  f"tokens/state, {b1:+.1f} [{bl:+.1f}, {bh:+.1f}] at a fixed number of candidates per state."
                  + (f" Halving at 64k does not help: the {sp[2]} split Touché queries (halves of "
                     f"{sp[4] / 1000:.0f}-{sp[5] / 1000:.0f}k tokens) lose {sp[3]:+.1f} vs {sp[1]:+.1f} unsplit."
                     if sp else ""))
    if "0.6b" in fe:
        (a1, al, ah), _, _ = fe["0.6b"]
        lo8 = o1.get(("0.6b", "<8k"))
        fb.append(f"- Kev-0.6B is already broken at TREC DL length: gap by tokens/state {bins_txt('0.6b')}; within "
                  f"collections {a1:+.1f} [{al:+.1f}, {ah:+.1f}] per doubling. Only the <8k bin is close to isolated, "
                  f"and it consists of NFCorpus queries with a handful of candidates (mean "
                  f"{data['q']['0.6b'].query('tok < 8000').cps.mean():.0f} per state), where reranking has little room. "
                  "This is consistent with the ≤ 7,552-token training states the paper quotes from the Kev-0.8B/4B "
                  "model cards.")
    # Position: recency bias of Kev-0.6B (decile table, window runs), none for Kev-8B at k = 100; AUC by half.
    if "0.6b" in o2 and "8b" in o2 and all(("8b", m, "macro") in auc and ("0.6b", m, "macro") in auc
                                           for m in ("iso", "joint")):
        t6, t8 = o2["0.6b"], o2["8b"]
        A = {k: auc[k] for k in auc if k[2] == "macro"}
        strong = sorted(((v[0], k) for k, v in bias.items() if k[0] == "0.6b" and k[2] not in (100, "rev")),
                        reverse=True)
        sb = ""
        if strong:
            v, (sz, ds, c) = strong[0]
            b = bias[(sz, ds, c)]
            sb = (f" The window runs make it plain: with k = {c} on {LABEL[ds]} {100 * b[2]:.0f}% of the top-10 slots go "
                  f"to the last ~30% of each state (isolated {100 * b[3]:.0f}%), ρ(position, P) {b[0]:+.2f} vs "
                  f"{b[1]:+.2f} isolated, nDCG@10 {o4.get((sz, ds, c), float('nan')):.1f}.")
        rv = [(ds, o4[("0.6b", ds, "rev")]) for ds, _ in SWEEP_SETS if ("0.6b", ds, "rev") in o4]
        if rv:
            sb += (" Reversing the candidate order, which puts the BM25 top at the end of the state, turns the bias into "
                   "a BM25 prior: Kev-0.6B joint reversed " + ", ".join(
                       f"{LABEL[ds]} {v:.1f} (forward {o4.get(('0.6b', ds, 100), float('nan')):.1f}, isolated "
                       f"{o4.get(('0.6b', ds, 1), float('nan')):.1f})" for ds, v in rv) + ".")
        k8 = [k for k in bias if k[0] == "8b" and k[2] == 100]
        s8 = (" Kev-8B in full joint mode keeps ρ(position, P) negative (" + ", ".join(
            f"{LABEL[k[1]]} {bias[k][0]:+.2f} vs {bias[k][1]:+.2f} isolated" for k in k8) + ")") if k8 else " Kev-8B"
        fb.append(f"- Position: Kev-0.6B favours the later candidates of a state. In joint mode its mean P rises from "
                  f"ranks 1-10 to 91-100 (relevant {t6[('joint', 'rel')][0]:.3f} → {t6[('joint', 'rel')][9]:.3f}, "
                  f"non-relevant {t6[('joint', 'non')][0]:.3f} → {t6[('joint', 'non')][9]:.3f}) while isolated it "
                  f"falls (non-relevant {t6[('iso', 'non')][0]:.3f} → {t6[('iso', 'non')][9]:.3f}), and its "
                  f"within-query AUC is at chance ({A[('0.6b', 'joint', 'macro')][0]:.3f} / "
                  f"{A[('0.6b', 'joint', 'macro')][1]:.3f} in positions 1-50 / 51-100, isolated "
                  f"{A[('0.6b', 'iso', 'macro')][0]:.3f} / {A[('0.6b', 'iso', 'macro')][1]:.3f})." + sb + s8
                  + f"; its joint loss is spread over all positions (AUC {A[('8b', 'iso', 'macro')][0]:.3f} / "
                  f"{A[('8b', 'iso', 'macro')][1]:.3f} isolated vs {A[('8b', 'joint', 'macro')][0]:.3f} / "
                  f"{A[('8b', 'joint', 'macro')][1]:.3f} joint) and falls on the relevant passages (mean P in ranks "
                  f"1-10 {t8[('iso', 'rel')][0]:.3f} → {t8[('joint', 'rel')][0]:.3f}, non-relevant "
                  f"{t8[('iso', 'non')][0]:.3f} → {t8[('joint', 'non')][0]:.3f}).")
    # Reversed order: does the asymmetry follow the state order?
    revs, flips = [], []
    for fwd, rev in ((LAG_PAIRS[0][0], LAG_PAIRS[3][0]), (LAG_PAIRS[1][0], LAG_PAIRS[4][0])):
        if rev in o3:
            sets = o3[rev]["sets"]
            ef, er = excess.get((fwd, sets)), excess.get((rev, sets))
            if ef and er:
                flips.append(er[3][2] < 0 < ef[3][1])  # CIs on opposite sides of 0
                pf, pr = sub[(fwd, sets)]["pt"], sub[(rev, sets)]["pt"]
                revs.append(f"{rev.split(',')[0]} ({','.join(LABEL[d] for d in sets)}): asym excess over the null "
                            f"{er[3][0]:+.3f} [{er[3][1]:+.3f}, {er[3][2]:+.3f}] reversed vs {ef[3][0]:+.3f} "
                            f"[{ef[3][1]:+.3f}, {ef[3][2]:+.3f}] forward; ρ with the isolated P of the document before "
                            f"D_i in the state vs of D_i itself: forward ρ(−1) {pf[2]:.3f} vs ρ(0) {pf[3]:.3f}, "
                            f"reversed ρ(+1) {pr[4]:.3f} vs ρ(0) {pr[3]:.3f}")
    all7 = tuple(REPRO)
    have = [n for n in ("Kev-0.6B joint vs Kev-0.6B isolated", "Kev-8B joint vs Kev-8B isolated")
            if (n, all7) in excess]
    if have and NULL in o3:
        nl = o3[NULL]
        parts = []
        for name in have:
            r, ex = o3[name], excess[(name, all7)]
            parts.append(f"{name.split(' joint')[0]} ρ(−1) / ρ(0) / ρ(+1) = {r['pt'][2]:.3f} / {r['pt'][3]:.3f} / "
                         f"{r['pt'][4]:.3f}, asymmetry ρ(−1) − ρ(+1) above the null by {ex[3][0]:+.3f} "
                         f"[{ex[3][1]:+.3f}, {ex[3][2]:+.3f}], partial ρ with the preceding document above the null "
                         f"by {ex[1][0]:+.3f} [{ex[1][1]:+.3f}, {ex[1][2]:+.3f}]")
        fb.append(f"- Lag test: the joint answer for D_i mostly loses D_i's own signal (ρ(0) far below the null), and "
                  f"what it keeps leans towards the document before it in the state. Null pair (two isolated scorers): ρ(−1) / ρ(0) / ρ(+1) = "
                  f"{nl['pt'][2]:.3f} / {nl['pt'][3]:.3f} / {nl['pt'][4]:.3f}, symmetric. " + "; ".join(parts) + "."
                  + ((" With the candidate order reversed the asymmetry changes sign, so the leak follows the order "
                      "of the state, not BM25 adjacency: " if all(flips) else " Reversed candidate order: ")
                     + "; ".join(revs) + "." if revs else ""))
    # Window sweep: per row with any finished sweep cell.
    cols = [1] + SWEEP_K + [100, "rev"]
    rows_done = []
    for s_, S in SIZES:
        for ds, sub in SWEEP_SETS:
            if any((s_, ds, c) in o4 for c in SWEEP_K + ["rev"]):
                rows_done.append(f"Kev-{S} {LABEL[ds]}: " + ", ".join(
                    (f"k={c}" if c != "rev" else "rev") + f" {o4[(s_, ds, c)]:.1f}" for c in cols if (s_, ds, c) in o4))
    n_pend = sum((s_, ds, c) not in o4 for s_, _ in SIZES for ds, _ in SWEEP_SETS for c in SWEEP_K + ["rev"])
    n_all = len(SIZES) * len(SWEEP_SETS) * (len(SWEEP_K) + 1)
    tail = (" Pending joint/isolated pairs: " + ", ".join(pend) + ".") if pend else ""
    if rows_done:
        fb.append("- Window sweep (nDCG@10 by candidates per state; " + f"{n_all - n_pend} of {n_all} sweep/rev cells "
                  "finished, the rest pending): " + "; ".join(rows_done) + "."
                  + tail)
    else:
        fb.append("- Window sweep (k = 2, 5, 10, 25, 50) and reversed-order joint runs: all pending; so far k = 1 vs "
                  "k = 100 on the 4 sweep sets: " + "; ".join(
                      f"Kev-{S} {o4.get((s_, 'mean', 1), float('nan')):.1f} → "
                      f"{o4.get((s_, 'mean', 100), float('nan')):.1f}" for s_, S in SIZES) + "." + tail)
    fb.append("")

    md = ["# Anatomy of Kev's joint-mode collapse", "",
          "Generated by `repro/joint_anatomy.py` from the stored per-pair outputs (scores.jsonl.gz, perquery.csv) and "
          "the shard responses (responses.jsonl.gz). Kev-0.6B and Kev-8B, the paper's question (\"Does document {doc} "
          "answer the query?\"), joint (all candidates of a query in one state, halved if over 64k tokens) vs isolated "
          "(one candidate per state), 7 reproduction collections, all queries.", ""]
    md += l1 + l2 + l3 + l4 + fb
    # [final] every planned run has finished: a cell still without data was not run (the reversed-order and window
    # runs cover DL19, DL20, TREC-COVID and SciFact-s100 only).
    text = "\n".join(md) + "\n"
    text = text.replace(" Runs still on the GPU queue show \"pending\" and fill in on the next run of this script.", "")
    text = text.replace("finished, the rest pending)", "finished)").replace("pending", "not run")
    with open(a.out, "w") as fh:
        fh.write(text)
    print("\n".join(fb))
    print("wrote", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
