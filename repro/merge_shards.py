"""
Merge the shards of one `cdm rerank ... --shard i/n` configuration into the result of the whole configuration.

Every shard writes outputs/<dataset>/<first stage>/<system>/<phrasing>/<subset>-shard<i>of<n>/ (scores.jsonl.gz,
manifest.json, ...). This script re-selects the same queries as `cdm rerank` (same --max-queries/--sample/seed),
checks that every query with candidates was scored exactly once, evaluates the merged run with the authors' own
evaluate()/calibration() and writes one row to $CDM_RESULTS/results.csv with the subset of the whole configuration
("" for all queries, "s<N>" for a sample). Totals (pairs, tokens, cost, GPU seconds) are summed over the shards.

  PYTHONPATH=<decision-rerank>/src python merge_shards.py DATASET SYSTEM PHRASING --shards 8 [--sample N] [--bm25]

--bm25 also writes a first-stage row (system bm25, same subset) so sampled sets have a BM25 reference on the same
queries.
"""

import argparse
import glob
import gzip
import json
import os
import random
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("system")
    ap.add_argument("phrasing")
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--first-stage", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bm25", action="store_true")
    args = ap.parse_args()

    from cdm.config import OUTPUTS_FOLDER
    from cdm.datasets import get_dataset
    from cdm.evaluation import calibration, evaluate, judged_pairs
    from cdm.rerankers import get_system
    from cdm.results_csv import save_result
    from cdm.runs import read_candidates, read_qrels, run_dir, write_run

    ds = get_dataset(args.dataset)
    fs = args.first_stage or ds.default_first_stage
    cache = run_dir(args.dataset, fs)
    queries = list(read_candidates(os.path.join(cache, "candidates.jsonl.gz")))
    subset = ""
    if args.sample and args.sample < len(queries):
        queries = sorted(random.Random(args.seed).sample(queries, args.sample), key=lambda q: q.qid)
        subset = f"s{args.sample}"
    qrels = read_qrels(os.path.join(cache, "qrels.tsv"))

    base = os.path.join(OUTPUTS_FOLDER, args.dataset, fs, args.system, args.phrasing)
    shard_dirs = [
        os.path.join(base, f"{subset + '-' if subset else ''}shard{i}of{args.shards}") for i in range(args.shards)
    ]
    missing_dirs = [d for d in shard_dirs if not os.path.exists(os.path.join(d, "manifest.json"))]
    if missing_dirs:
        print(f"incomplete: {len(missing_dirs)} shard(s) without manifest, e.g. {missing_dirs[0]}", file=sys.stderr)
        return 2

    run = {q.qid: {} for q in queries}
    scored, seen = [], set()
    totals = {k: 0.0 for k in ("n_pairs", "input_tokens", "api_cost_usd", "requests", "window_splits", "rerank_wall_s")}
    truncated, lat_p50 = 0.0, []
    devices = set()
    for d in shard_dirs:
        with gzip.open(os.path.join(d, "scores.jsonl.gz"), "rt") as f:
            for line in f:
                r = json.loads(line)
                if (r["qid"], r["docid"]) in seen:
                    print(f"duplicate pair {r['qid']} {r['docid']} in {d}", file=sys.stderr)
                    return 3
                seen.add((r["qid"], r["docid"]))
                run.setdefault(r["qid"], {})[r["docid"]] = r["score"]
                if r.get("prob") is not None:
                    scored.append((r["qid"], r["docid"], r["prob"]))
        m = json.load(open(os.path.join(d, "manifest.json")))
        metrics = m.get("config", {}).get("metrics") or m.get("metrics", {})  # cdm manifests: config.metrics
        for k in totals:
            totals[k] += float(metrics.get(k) or 0)
        truncated += float(metrics.get("truncated_frac") or 0) * float(metrics.get("n_pairs") or 0)
        if metrics.get("latency_p50_ms") is not None:
            lat_p50.append(float(metrics["latency_p50_ms"]))
        devices.add(str(m.get("hardware", {}).get("gpu", "cpu")))

    expected = sum(len(q.candidates) for q in queries)
    if len(seen) != expected:
        print(f"incomplete: {len(seen)} of {expected} pairs scored", file=sys.stderr)
        return 4

    means, per_query = evaluate(run, qrels, ds.rel_threshold)
    calib = {}
    if scored:
        probs, labels = judged_pairs(scored, qrels, ds.rel_threshold)
        calib = {**calibration(probs, labels), "n_judged_nonrel_pairs": len(labels) - sum(labels)}
        allp = calibration(*judged_pairs(scored, qrels, ds.rel_threshold, unjudged_as_nonrelevant=True))
        calib.update(ECE_unjudged0=allp["ECE"], Brier_unjudged0=allp["Brier"])
    stats = {
        **means,
        **calib,
        **{k: v for k, v in totals.items() if v},
        "n_pairs": int(totals["n_pairs"]),
        "truncated_frac": truncated / max(totals["n_pairs"], 1),
        "latency_p50_ms": float(np.median(lat_p50)) if lat_p50 else None,
        "shards": args.shards,
        "device": ",".join(sorted(devices)),
    }
    if stats.get("api_cost_usd"):
        stats["api_cost_usd_per_1k_queries"] = stats["api_cost_usd"] / max(len(queries), 1) * 1000

    out = os.path.join(base, subset) if subset else base
    os.makedirs(out, exist_ok=True)
    with gzip.open(os.path.join(out, "scores.jsonl.gz"), "wt") as f:
        for d in shard_dirs:
            with gzip.open(os.path.join(d, "scores.jsonl.gz"), "rt") as g:
                f.write(g.read())
    write_run(os.path.join(out, "run.trec.gz"), run, tag=f"{args.system}-{args.phrasing}")
    per_query.to_csv(os.path.join(out, "perquery.csv"))
    json.dump({"merged_from": shard_dirs, "metrics": stats}, open(os.path.join(out, "manifest.json"), "w"), indent=1)

    spec = get_system(args.system)
    save_result(
        {
            "job": "rerank",
            "system": args.system,
            "model": spec.model_id,
            "dataset": args.dataset,
            "first_stage": fs,
            "phrasing": args.phrasing,
            "variant": "",
            "subset": subset,
        },
        {**stats, "rel_threshold": ds.rel_threshold, "split": ds.split, "output": out},
    )
    print(f"{args.system} {args.dataset} [{args.phrasing}] {subset or 'all'}: nDCG@10={means['nDCG@10']:.4f} "
          f"over {means['n_queries']} queries, {stats['n_pairs']} pairs")

    if args.bm25:
        bm25_run = {q.qid: {c.docid: c.score for c in q.candidates} for q in queries}
        bm, _ = evaluate(bm25_run, qrels, ds.rel_threshold)
        save_result(
            {"job": "first-stage", "system": "bm25", "model": ds.index, "dataset": args.dataset, "first_stage": "",
             "phrasing": "", "variant": "d100", "subset": subset},
            {**bm, "rel_threshold": ds.rel_threshold, "split": ds.split},
        )
        print(f"bm25 {args.dataset} {subset or 'all'}: nDCG@10={bm['nDCG@10']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
