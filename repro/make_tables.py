"""
Build the result tables of the README from the paper's released results.csv and ours.

  python make_tables.py --paper <decision-rerank>/results/results.csv --ours <cs291a_work>/results_ours/results.csv \
      --out <CS291A>/results

Writes results/reproduction.md (ours vs paper, nDCG@10 x100, per collection), results/extension.md (the other
MTEB-R/BEIR sets) and results/all_rows.csv (every whole-configuration row of ours, small columns only).
"""

import argparse
import os

import pandas as pd

REPRO = ["dl19", "dl20", "trec-covid", "nfcorpus", "scifact", "touche", "dbpedia"]
REPRO_LABEL = {"dl19": "DL19", "dl20": "DL20", "trec-covid": "COVID", "nfcorpus": "NFC", "scifact": "SciF",
               "touche": "Touché", "dbpedia": "DBP"}
EXT = ["nq", "hotpotqa", "fiqa", "arguana", "quora", "scidocs", "fever", "climate-fever", "cqadupstack"]
EXT_LABEL = {"nq": "NQ", "hotpotqa": "HotpotQA", "fiqa": "FiQA", "arguana": "ArguAna", "quora": "Quora",
             "scidocs": "SCIDOCS", "fever": "FEVER", "climate-fever": "C-FEVER", "cqadupstack": "CQADup"}
# (system, phrasing, label) in table order; phrasing "none" for models without a question.
SYSTEMS = [
    ("bm25", "", "BM25"),
    ("qwen3-0.6b-prompted-answer", "none", "Qwen3-0.6B (untuned)"),
    ("kev-0.6b-joint", "answer", "Kev-0.6B joint"),
    ("kev-0.6b-isolated", "answer", "Kev-0.6B isolated"),
    ("qwen3-reranker-0.6b", "none", "Qwen3-Reranker-0.6B"),
    ("qwen3-8b-prompted-answer", "none", "Qwen3-8B (untuned)"),
    ("kev-8b-joint", "answer", "Kev-8B joint"),
    ("kev-8b-isolated", "answer", "Kev-8B isolated"),
    ("qwen3-reranker-8b", "none", "Qwen3-Reranker-8B"),
    ("jev-joint", "answer", "Jev joint"),
    ("jev-isolated", "answer", "Jev isolated"),
]
ABLATION = [  # S1Rank's question (paper Table 4)
    ("qwen3-0.6b-prompted", "none", "Qwen3-0.6B (untuned), S1Rank q."),
    ("kev-0.6b-isolated", "s1rank", "Kev-0.6B isolated, S1Rank q."),
    ("qwen3-8b-prompted", "none", "Qwen3-8B (untuned), S1Rank q."),
    ("kev-8b-isolated", "s1rank", "Kev-8B isolated, S1Rank q."),
    ("jev-joint", "s1rank", "Jev joint, S1Rank q."),
]
EXT_SYSTEMS = [
    ("bm25", "", "BM25"),
    ("qwen3-0.6b-prompted-answer", "none", "Qwen3-0.6B, answer q."),
    ("qwen3-0.6b-prompted-task", "none", "Qwen3-0.6B, task q."),
    ("kev-0.6b-isolated", "answer", "Kev-0.6B isolated, answer q."),
    ("kev-0.6b-isolated", "task", "Kev-0.6B isolated, task q."),
    ("kev-0.6b-joint", "answer", "Kev-0.6B joint, answer q."),
    ("kev-0.6b-joint", "task", "Kev-0.6B joint, task q."),
    ("qwen3-reranker-0.6b", "none", "Qwen3-Reranker-0.6B, web instr."),
    ("qwen3-reranker-0.6b-task", "none", "Qwen3-Reranker-0.6B, task instr."),
    ("qwen3-8b-prompted-answer", "none", "Qwen3-8B, answer q."),
    ("qwen3-8b-prompted-task", "none", "Qwen3-8B, task q."),
    ("kev-8b-isolated", "answer", "Kev-8B isolated, answer q."),
    ("kev-8b-isolated", "task", "Kev-8B isolated, task q."),
    ("qwen3-reranker-8b", "none", "Qwen3-Reranker-8B, web instr."),
    ("qwen3-reranker-8b-task", "none", "Qwen3-Reranker-8B, task instr."),
    ("jev-joint", "answer", "Jev joint, answer q."),
    ("jev-joint", "task", "Jev joint, task q."),
]
TASK_PHRASES = {"counter", "duplicate", "evidence", "cited"}


def load(path: str) -> pd.DataFrame:
    if not path or not os.path.exists(path):
        return pd.DataFrame(columns=["job", "system", "dataset", "first_stage", "phrasing", "variant", "subset"])
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df[df.get("variant", "").isin(["", "d100"])]


def lookup(df: pd.DataFrame, system: str, phrasing: str, dataset: str, subset: str = "") -> float:
    if df.empty:
        return float("nan")
    if system == "bm25":
        m = (df.job == "first-stage") & (df.system == "bm25") & (df.dataset == dataset) & (df.subset == subset)
    else:
        m = (df.job == "rerank") & (df.system == system) & (df.dataset == dataset) & (df.subset == subset)
        m &= df.first_stage.isin(["bm25-d100", ""])
        if phrasing == "task":
            m &= df.phrasing.isin(TASK_PHRASES | ({"answer"} if dataset not in TASK_DATASETS else set()))
        else:
            m &= df.phrasing == phrasing
    rows = df[m]
    if rows.empty:
        return float("nan")
    return 100 * float(rows.iloc[-1]["nDCG@10"])


TASK_DATASETS = {"arguana", "quora", "fever", "climate-fever", "scifact", "scidocs"} | {
    f"cqadupstack-{f}" for f in ("android", "english", "gaming", "gis", "mathematica", "physics", "programmers",
                                 "stats", "tex", "unix", "webmasters", "wordpress")}


def fmt(v: float) -> str:
    return "–" if v != v else f"{v:.1f}"


def reproduction(paper: pd.DataFrame, ours: pd.DataFrame) -> str:
    head = "| System | Source | " + " | ".join(REPRO_LABEL[d] for d in REPRO) + " | Avg7 | Δ Avg7 |"
    lines = [head, "|" + "---|" * (len(REPRO) + 4)]
    for systems in (SYSTEMS, ABLATION):
        for system, phrasing, label in systems:
            p = [lookup(paper, system, phrasing, d) for d in REPRO]
            o = [lookup(ours, system, phrasing, d) for d in REPRO]
            pa = sum(p) / len(p) if all(x == x for x in p) else float("nan")
            oa = sum(o) / len(o) if all(x == x for x in o) else float("nan")
            if all(x != x for x in o) and all(x != x for x in p):
                continue
            lines.append(f"| {label} | paper | " + " | ".join(fmt(x) for x in p) + f" | {fmt(pa)} | |")
            cells = []
            for a, b in zip(o, p):
                cells.append("pending" if a != a else (f"{a:.1f}" + (f" ({a - b:+.1f})" if b == b else "")))
            delta = f"{oa - pa:+.1f}" if oa == oa and pa == pa else ""
            lines.append(f"| {label} | **ours** | " + " | ".join(cells) + f" | {fmt(oa)} | {delta} |")
    return "\n".join(lines)


def calibration(paper: pd.DataFrame, ours: pd.DataFrame) -> str:
    """ECE and Brier on the judged pairs of DL19/DL20 (relevant = grade >= 2), ours vs paper (paper RQ2 metrics)."""
    def get(df, system, phrasing, d, col):
        m = (df.job == "rerank") & (df.system == system) & (df.dataset == d) & (df.phrasing == phrasing)
        m &= (df.first_stage == "bm25-d100") & (df.subset == "")
        r = df[m]
        return float(r.iloc[-1][col]) if len(r) and r.iloc[-1].get(col, "") not in ("", None) else float("nan")

    lines = ["| System | ECE DL19 paper | ECE DL19 ours | ECE DL20 paper | ECE DL20 ours | Brier DL19 paper | Brier DL19 ours "
             "| Brier DL20 paper | Brier DL20 ours |", "|---" * 9 + "|"]
    for system, phrasing, label in SYSTEMS[1:] + ABLATION:
        vals = []
        for col in ("ECE", "Brier"):
            for d in ("dl19", "dl20"):
                vals += [get(paper, system, phrasing, d, col), get(ours, system, phrasing, d, col)]
        if all(v != v for v in vals[1::2]):
            continue
        lines.append(f"| {label} | " + " | ".join("–" if v != v else f"{v:.3f}" for v in vals) + " |")
    return "\n".join(lines)


def cqa_mean(df: pd.DataFrame, system: str, phrasing: str, subset_of) -> float:
    vals = [lookup(df, system, phrasing, f"cqadupstack-{f}", subset_of(f"cqadupstack-{f}"))
            for f in ("android", "english", "gaming", "gis", "mathematica", "physics", "programmers", "stats",
                      "tex", "unix", "webmasters", "wordpress")]
    return sum(vals) / len(vals) if all(v == v for v in vals) else float("nan")


def extension(ours: pd.DataFrame, samples: dict) -> str:
    def subset_of(d):
        return f"s{samples[d]}" if samples.get(d) else ""

    head = "| System | " + " | ".join(EXT_LABEL[d] for d in EXT) + " | Avg |"
    lines = [head, "|" + "---|" * (len(EXT) + 2)]
    for system, phrasing, label in EXT_SYSTEMS:
        vals = []
        for d in EXT:
            if d == "cqadupstack":
                vals.append(cqa_mean(ours, system, phrasing, subset_of))
            else:
                vals.append(lookup(ours, system, phrasing, d, subset_of(d)))
        if all(v != v for v in vals):
            continue
        avg = sum(vals) / len(vals) if all(v == v for v in vals) else float("nan")
        lines.append(f"| {label} | " + " | ".join(fmt(v) for v in vals) + f" | {fmt(avg)} |")
    # Is the sample representative? BM25 on the sample vs on all test queries (= Pyserini 2CR).
    full = [cqa_mean(ours, "bm25", "", lambda d: "") if d == "cqadupstack" else lookup(ours, "bm25", "", d)
            for d in EXT]
    lines += ["", "BM25 on the sampled queries vs on all test queries (the latter equals Pyserini 2CR):", "",
              "| | " + " | ".join(EXT_LABEL[d] for d in EXT) + " |", "|" + "---|" * (len(EXT) + 1),
              "| BM25, all queries | " + " | ".join(fmt(v) for v in full) + " |",
              "| BM25, sample | " + " | ".join(fmt(cqa_mean(ours, "bm25", "", subset_of) if d == "cqadupstack"
                                                  else lookup(ours, "bm25", "", d, subset_of(d))) for d in EXT) + " |"]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", default="", help="dataset=N,... the --sample of each extension dataset")
    args = ap.parse_args()
    samples = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in args.samples.split(",") if kv}
    paper, ours = load(args.paper), load(args.ours)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "reproduction.md"), "w") as f:
        f.write("nDCG@10 ×100 on the BM25 top-100. *paper*: the authors' released results.csv; *ours*: our rerun "
                "(in brackets: ours − paper).\n\n" + reproduction(paper, ours) + "\n")
    with open(os.path.join(args.out, "calibration.md"), "w") as f:
        f.write("Calibration of P(relevant) on the judged pairs of TREC DL (relevant = grade >= 2): expected calibration "
                "error (15 bins) and Brier score, per collection (the paper's Table 3 averages DL19-23).\n\n"
                + calibration(paper, ours) + "\n")
    with open(os.path.join(args.out, "extension.md"), "w") as f:
        f.write("nDCG@10 ×100 on the BM25 top-100 (sampled queries where noted in the README).\n\n"
                + extension(ours, samples) + "\n")
    keep = [c for c in ["job", "system", "dataset", "first_stage", "phrasing", "subset", "nDCG@10", "R@100", "RR@10",
                        "ECE", "Brier", "n_queries", "n_pairs", "input_tokens", "api_cost_usd", "truncated_frac",
                        "rerank_wall_s", "device", "updated_at"] if c in ours.columns]
    ours = ours[~ours.subset.str.contains("shard")] if not ours.empty else ours
    ours[keep].to_csv(os.path.join(args.out, "all_rows.csv"), index=False)
    print(open(os.path.join(args.out, "reproduction.md")).read())
    print(open(os.path.join(args.out, "extension.md")).read())


if __name__ == "__main__":
    main()
