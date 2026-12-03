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

REPRO7 = ["dl19", "dl20", "trec-covid", "nfcorpus", "scifact", "touche", "dbpedia"]
REPRO = ["dl19", "dl20", "dl21", "dl22", "dl23", "trec-covid", "nfcorpus", "scifact", "touche", "dbpedia"]
REPRO_LABEL = {"dl19": "DL19", "dl20": "DL20", "dl21": "DL21", "dl22": "DL22", "dl23": "DL23", "trec-covid": "COVID",
               "nfcorpus": "NFC", "scifact": "SciF", "touche": "Touché", "dbpedia": "DBP"}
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
    # Qwen3.5 backbones (paper Table 1, extra runs)
    ("qwen3.5-0.8b-prompted-answer", "none", "Qwen3.5-0.8B (untuned)"),
    ("kev-0.8b-joint", "answer", "Kev-0.8B joint"),
    ("kev-0.8b-isolated", "answer", "Kev-0.8B isolated"),
    ("prism-0.8b", "none", "Prism-0.8B (reranker FT)"),
    ("qwen3.5-4b-prompted-answer", "none", "Qwen3.5-4B (untuned)"),
    ("kev-4b-joint", "answer", "Kev-4B joint"),
    ("kev-4b-isolated", "answer", "Kev-4B isolated"),
    ("prism-4b", "none", "Prism-4B (reranker FT)"),
    ("qwen3.5-9b-prompted-answer", "none", "Qwen3.5-9B (untuned)"),
    ("kev-9b-joint", "answer", "Kev-9B joint"),
    ("kev-9b-isolated", "answer", "Kev-9B isolated"),
    ("clef-flash-joint", "answer", "Clef-Flash joint"),
    ("clef-flash-isolated", "answer", "Clef-Flash isolated"),
    ("prism-9b", "none", "Prism-9B (reranker FT)"),
    ("qwen3.8-27b-prompted-answer", "none", "Qwen3.8-27B (untuned)"),
    ("kev-27b-joint", "answer", "Kev-27B joint"),
    ("kev-27b-isolated", "answer", "Kev-27B isolated"),
    ("clef-joint", "answer", "Clef (27B) joint"),
    ("clef-isolated", "answer", "Clef (27B) isolated"),
    ("bge-m3", "none", "bge-reranker-v2-m3 (Table 2 context)"),
    ("monot5-3b", "none", "monoT5-3B (Table 2 context)"),
    ("jev-joint", "answer", "Jev joint"),
    ("jev-isolated", "answer", "Jev isolated"),
]
ABLATION = [  # S1Rank's question (paper Table 4)
    ("qwen3-0.6b-prompted", "none", "Qwen3-0.6B (untuned), S1Rank q."),
    ("kev-0.6b-joint", "s1rank", "Kev-0.6B joint, S1Rank q."),
    ("kev-0.6b-isolated", "s1rank", "Kev-0.6B isolated, S1Rank q."),
    ("qwen3-8b-prompted", "none", "Qwen3-8B (untuned), S1Rank q."),
    ("kev-8b-joint", "s1rank", "Kev-8B joint, S1Rank q."),
    ("kev-8b-isolated", "s1rank", "Kev-8B isolated, S1Rank q."),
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
    ("clef-isolated", "s1rank", "Clef (27B) isolated, S1Rank q."),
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
    ("qwen3.5-0.8b-prompted-answer", "none", "Qwen3.5-0.8B, answer q."),
    ("kev-0.8b-isolated", "answer", "Kev-0.8B isolated, answer q."),
    ("prism-0.8b", "none", "Prism-0.8B"),
    ("qwen3.5-4b-prompted-answer", "none", "Qwen3.5-4B, answer q."),
    ("kev-4b-isolated", "answer", "Kev-4B isolated, answer q."),
    ("prism-4b", "none", "Prism-4B"),
    ("qwen3.5-9b-prompted-answer", "none", "Qwen3.5-9B, answer q."),
    ("kev-9b-isolated", "answer", "Kev-9B isolated, answer q."),
    ("prism-9b", "none", "Prism-9B"),
    ("qwen3.8-27b-prompted-answer", "none", "Qwen3.8-27B, answer q."),
    ("kev-27b-isolated", "answer", "Kev-27B isolated, answer q."),
    ("clef-flash-isolated", "answer", "Clef-Flash isolated, answer q."),
    ("jev-joint", "answer", "Jev joint, answer q."),
    ("jev-joint", "task", "Jev joint, task q."),
]
TASK_PHRASES = {"counter", "duplicate", "evidence", "cited"}


def load(path: str) -> pd.DataFrame:
    if not path or not os.path.exists(path):
        return pd.DataFrame(columns=["job", "system", "dataset", "first_stage", "phrasing", "variant", "subset"])
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df  # every lookup filters its own variant (rerank: "" else "a100"; first stage: d100; posthoc: method)


def lookup(df: pd.DataFrame, system: str, phrasing: str, dataset: str, subset: str = "") -> float:
    if df.empty:
        return float("nan")
    if system == "bm25":  # DL21-23: the official top-100 pools (= BM25 top-100) are recorded as system "official"
        m = (df.job == "first-stage") & (df.system.isin(["bm25", "official"])) & (df.dataset == dataset)
        m &= (df.subset == subset) & (df.variant.isin(["d100", ""]))
    else:
        m = (df.job == "rerank") & (df.system == system) & (df.dataset == dataset) & (df.subset == subset)
        m &= df.first_stage.isin(["bm25-d100", "official-d100", ""])
        if phrasing == "task":
            m &= df.phrasing.isin(TASK_PHRASES | ({"answer"} if dataset not in TASK_DATASETS else set()))
        else:
            m &= df.phrasing == phrasing
    rows = df[m]
    if system != "bm25" and not rows.empty:  # prefer the default run; the paper's DL19/20 context rows are "a100"
        rows = rows[rows.variant == ""] if (rows.variant == "").any() else rows[rows.variant == "a100"]
    if rows.empty:
        return float("nan")
    return 100 * float(rows.iloc[-1]["nDCG@10"])


TASK_DATASETS = {"arguana", "quora", "fever", "climate-fever", "scifact", "scidocs"} | {
    f"cqadupstack-{f}" for f in ("android", "english", "gaming", "gis", "mathematica", "physics", "programmers",
                                 "stats", "tex", "unix", "webmasters", "wordpress")}


def fmt(v: float) -> str:
    return "–" if v != v else f"{v:.1f}"


def _mean(v):
    return sum(v) / len(v) if v and all(x == x for x in v) else float("nan")


def reproduction(paper: pd.DataFrame, ours: pd.DataFrame) -> str:
    head = ("| System | Source | " + " | ".join(REPRO_LABEL[d] for d in REPRO) +
            " | Avg7 | Avg10 | Δ Avg7 | Δ Avg10 |")
    lines = [head, "|" + "---|" * (len(REPRO) + 6)]
    for systems in (SYSTEMS, ABLATION):
        for system, phrasing, label in systems:
            p = {d: lookup(paper, system, phrasing, d) for d in REPRO}
            o = {d: lookup(ours, system, phrasing, d) for d in REPRO}
            if all(x != x for x in o.values()) and all(x != x for x in p.values()):
                continue
            pa7, oa7 = _mean([p[d] for d in REPRO7]), _mean([o[d] for d in REPRO7])
            pa10, oa10 = _mean([p[d] for d in REPRO]), _mean([o[d] for d in REPRO])
            lines.append(f"| {label} | paper | " + " | ".join(fmt(p[d]) for d in REPRO) +
                         f" | {fmt(pa7)} | {fmt(pa10)} | | |")
            missing = "not run (no API key)" if system.startswith("jev") else "pending"
            cells = [missing if o[d] != o[d] else (f"{o[d]:.1f}" + (f" ({o[d] - p[d]:+.1f})" if p[d] == p[d] else ""))
                     for d in REPRO]
            d7 = f"{oa7 - pa7:+.1f}" if oa7 == oa7 and pa7 == pa7 else ""
            d10 = f"{oa10 - pa10:+.1f}" if oa10 == oa10 and pa10 == pa10 else ""
            lines.append(f"| {label} | **ours** | " + " | ".join(cells) + f" | {fmt(oa7)} | {fmt(oa10)} | {d7} | {d10} |")
    return "\n".join(lines)


def calibration(paper: pd.DataFrame, ours: pd.DataFrame) -> str:
    """ECE and Brier on the judged pairs of DL19/DL20 (relevant = grade >= 2), ours vs paper (paper RQ2 metrics)."""
    def get(df, system, phrasing, d, col):
        m = (df.job == "rerank") & (df.system == system) & (df.dataset == d) & (df.phrasing == phrasing)
        m &= (df.first_stage.isin(["bm25-d100", "official-d100"])) & (df.subset == "") & (df.variant == "")
        r = df[m]
        return float(r.iloc[-1][col]) if len(r) and r.iloc[-1].get(col, "") not in ("", None) else float("nan")

    dls = ["dl19", "dl20", "dl21", "dl22", "dl23"]
    lines = ["| System | " + " | ".join(f"ECE {d.upper()} paper / ours" for d in dls) +
             " | ECE DL19-23 mean paper / ours | Brier DL19-23 mean paper / ours |", "|---" * 8 + "|"]
    for system, phrasing, label in SYSTEMS[1:] + ABLATION:
        cells, ours_any = [], False
        for d in dls:
            a, b = get(paper, system, phrasing, d, "ECE"), get(ours, system, phrasing, d, "ECE")
            ours_any |= b == b
            cells.append(("–" if a != a else f"{a:.3f}") + " / " + ("–" if b != b else f"{b:.3f}"))
        if not ours_any:
            continue
        for col in ("ECE", "Brier"):
            a = _mean([get(paper, system, phrasing, d, col) for d in dls])
            b = _mean([get(ours, system, phrasing, d, col) for d in dls])
            cells.append(("–" if a != a else f"{a:.3f}") + " / " + ("pending" if b != b else f"{b:.3f}"))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


LADDER_Q = ["related", "s1rank", "answer", "answer_p1", "answer_p2", "exact"]
LADDER_SETS = ["dl19", "dl20", "trec-covid", "dbpedia"]


def ladder(ours: pd.DataFrame) -> str:
    """Question-strictness ladder: nDCG@10 (mean of DL19, DL20, COVID, DBPedia) and ECE on DL19/DL20 at grade >= 2."""
    def sysq(base, q):
        # (system, phrasing) of question q for a model family
        kind, size = base
        if kind == "prompted":
            name = {"s1rank": f"qwen3-{size}-prompted", "answer": f"qwen3-{size}-prompted-answer"}.get(
                q, f"qwen3-{size}-prompted-{q}")
            return name, "none"
        if kind == "reranker":
            return ({"answer": f"qwen3-reranker-{size}"}.get(q, f"qwen3-reranker-{size}-{q}"), "none")
        return f"kev-{size}-{kind}", q

    def get(df, system, phrasing, d, col):
        m = (df.job == "rerank") & (df.system == system) & (df.dataset == d) & (df.phrasing == phrasing)
        m &= (df.first_stage.isin(["bm25-d100", "official-d100"])) & (df.subset == "")
        r = df[m]
        return float(r.iloc[-1][col]) if len(r) and r.iloc[-1].get(col, "") not in ("", None) else float("nan")

    fams = [(("prompted", "0.6b"), "Qwen3-0.6B (untuned)"), (("isolated", "0.6b"), "Kev-0.6B isolated"),
            (("reranker", "0.6b"), "Qwen3-Reranker-0.6B (instruction)"), (("prompted", "8b"), "Qwen3-8B (untuned)"),
            (("isolated", "8b"), "Kev-8B isolated"), (("joint", "8b"), "Kev-8B joint"),
            (("reranker", "8b"), "Qwen3-Reranker-8B (instruction)")]
    lines = ["| System | " + " | ".join(f"{q} nDCG / ECE" for q in LADDER_Q) + " | ECE averaged over |",
             "|---" * (len(LADDER_Q) + 2) + "|"]
    dls = ("dl19", "dl20", "dl21", "dl22", "dl23")
    for base, label in fams:
        avail = {q: {d for d in dls if get(ours, *sysq(base, q), d, "ECE") == get(ours, *sysq(base, q), d, "ECE")}
                 for q in LADDER_Q}
        present = [a for a in avail.values() if a]
        common = sorted(set.intersection(*present)) if present else []
        cells = []
        for q in LADDER_Q:
            system, phrasing = sysq(base, q)
            nd = _mean([get(ours, system, phrasing, d, "nDCG@10") for d in LADDER_SETS])
            ece = _mean([get(ours, system, phrasing, d, "ECE") for d in common]) if common else float("nan")
            cells.append("–" if nd != nd else f"{100 * nd:.1f} / " + ("–" if ece != ece else f"{ece:.3f}"))
        if any(c != "–" for c in cells):
            span = "DL19–23" if len(common) == 5 else ", ".join(d.upper() for d in common)
            lines.append(f"| {label} | " + " | ".join(cells) + f" | {span} |")
    return "\n".join(lines)


SCALE = [("qwen3-0.6b-prompted-answer", "0.6B"), ("qwen3-1.7b-prompted-answer", "1.7B"),
         ("qwen3-4b-prompted-answer", "4B"), ("qwen3-8b-prompted-answer", "8B"), ("qwen3-14b-prompted-answer", "14B (bf16)"),
         ("qwen3-30b-a3b-prompted-answer", "30B-A3B MoE (bf16)"), ("qwen3-32b-prompted-answer", "32B (bf16)"),
         ("qwen3-8b-prompted-answer-bf16", "8B, bf16 control"), ("qwen3-0.6b-base-answer", "0.6B-Base (completion)"),
         ("qwen3-8b-base-answer", "8B-Base (completion)")]


def scale(ours: pd.DataFrame) -> str:
    lines = ["| Untuned Qwen3, paper's question | " + " | ".join(REPRO_LABEL[d] for d in REPRO) + " | Avg7 | Avg10 |",
             "|" + "---|" * (len(REPRO) + 3)]
    for system, label in SCALE + [("qwen3-reranker-0.6b", "ref: Qwen3-Reranker-0.6B"),
                                  ("qwen3-reranker-8b", "ref: Qwen3-Reranker-8B")]:
        v = {d: lookup(ours, system, "none", d) for d in REPRO}
        if all(x != x for x in v.values()):
            continue
        lines.append(f"| {label} | " + " | ".join(fmt(v[d]) for d in REPRO) +
                     f" | {fmt(_mean([v[d] for d in REPRO7]))} | {fmt(_mean(list(v.values())))} |")
    return "\n".join(lines)


def wording_paper_sets(ours: pd.DataFrame) -> str:
    sets = ["trec-covid", "nfcorpus", "scifact", "touche", "dbpedia"]
    pairs = [("Qwen3-Reranker-0.6B", ("qwen3-reranker-0.6b", "none"), ("qwen3-reranker-0.6b-task", "none")),
             ("Qwen3-Reranker-8B", ("qwen3-reranker-8b", "none"), ("qwen3-reranker-8b-task", "none")),
             ("Qwen3-0.6B (SciFact: evidence q.)", ("qwen3-0.6b-prompted-answer", "none"), ("qwen3-0.6b-prompted-task", "none")),
             ("Qwen3-8B (SciFact: evidence q.)", ("qwen3-8b-prompted-answer", "none"), ("qwen3-8b-prompted-task", "none")),
             ("Kev-0.6B isolated (SciFact: evidence q.)", ("kev-0.6b-isolated", "answer"), ("kev-0.6b-isolated", "evidence")),
             ("Kev-8B isolated (SciFact: evidence q.)", ("kev-8b-isolated", "answer"), ("kev-8b-isolated", "evidence"))]
    lines = ["| System | " + " | ".join(f"{REPRO_LABEL[d]} paper wording → task" for d in sets) + " |",
             "|" + "---|" * (len(sets) + 1)]
    for label, a, b in pairs:
        cells = []
        for d in sets:
            x, y = lookup(ours, a[0], a[1], d), lookup(ours, b[0], b[1], d)
            cells.append("–" if y != y else f"{x:.1f} → {y:.1f} ({y - x:+.1f})")
        if any(c != "–" for c in cells):
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def graded(ours: pd.DataFrame) -> str:
    """Binary yes/no (paper) vs graded 0-3 readout (expected grade) on the 10 collections."""
    def ece(system, phrasing):
        vals = []
        for d in ("dl19", "dl20", "dl21", "dl22", "dl23"):
            m = (ours.job == "rerank") & (ours.system == system) & (ours.dataset == d) & (ours.phrasing == phrasing)
            m &= ours.subset == ""
            r = ours[m]
            if len(r) and r.iloc[-1].get("ECE", "") not in ("", None):
                vals.append(float(r.iloc[-1]["ECE"]))
        return sum(vals) / len(vals) if vals else float("nan")

    rows = [("Qwen3-0.6B (untuned)", ("qwen3-0.6b-prompted-answer", "none"), ("qwen3-0.6b-prompted-graded", "none")),
            ("Qwen3-8B (untuned)", ("qwen3-8b-prompted-answer", "none"), ("qwen3-8b-prompted-graded", "none")),
            ("Kev-0.6B isolated", ("kev-0.6b-isolated", "answer"), ("kev-0.6b-isolated-score", "grade")),
            ("Kev-8B isolated", ("kev-8b-isolated", "answer"), ("kev-8b-isolated-score", "grade"))]
    lines = ["| System | readout | " + " | ".join(REPRO_LABEL[d] for d in REPRO) + " | Avg10 | ECE DL19-23 (P(grade ≥ 2)) |",
             "|" + "---|" * (len(REPRO) + 4)]
    for label, a, b in rows:
        for tag, (sys_, ph) in (("yes/no (paper)", a), ("graded 0-3", b)):
            v = {d: lookup(ours, sys_, ph, d) for d in REPRO}
            if all(x != x for x in v.values()):
                continue
            e = ece(sys_, ph)
            lines.append(f"| {label} | {tag} | " + " | ".join(fmt(v[d]) for d in REPRO) +
                         f" | {fmt(_mean(list(v.values())))} | {'–' if e != e else f'{e:.3f}'} |")
    return "\n".join(lines)


T4 = [  # (label, (system, phrasing) with S1Rank's question, (system, phrasing) with the paper's question)
    ("Qwen3-0.6B", ("qwen3-0.6b-prompted", "none"), ("qwen3-0.6b-prompted-answer", "none")),
    ("Kev-0.6B joint", ("kev-0.6b-joint", "s1rank"), ("kev-0.6b-joint", "answer")),
    ("Kev-0.6B isolated", ("kev-0.6b-isolated", "s1rank"), ("kev-0.6b-isolated", "answer")),
    ("Qwen3-8B", ("qwen3-8b-prompted", "none"), ("qwen3-8b-prompted-answer", "none")),
    ("Kev-8B joint", ("kev-8b-joint", "s1rank"), ("kev-8b-joint", "answer")),
    ("Kev-8B isolated", ("kev-8b-isolated", "s1rank"), ("kev-8b-isolated", "answer")),
    ("Qwen3.5-0.8B", ("qwen3.5-0.8b-prompted", "none"), ("qwen3.5-0.8b-prompted-answer", "none")),
    ("Kev-0.8B joint", ("kev-0.8b-joint", "s1rank"), ("kev-0.8b-joint", "answer")),
    ("Kev-0.8B isolated", ("kev-0.8b-isolated", "s1rank"), ("kev-0.8b-isolated", "answer")),
    ("Qwen3.5-4B", ("qwen3.5-4b-prompted", "none"), ("qwen3.5-4b-prompted-answer", "none")),
    ("Kev-4B joint", ("kev-4b-joint", "s1rank"), ("kev-4b-joint", "answer")),
    ("Kev-4B isolated", ("kev-4b-isolated", "s1rank"), ("kev-4b-isolated", "answer")),
    ("Qwen3.5-9B", ("qwen3.5-9b-prompted", "none"), ("qwen3.5-9b-prompted-answer", "none")),
    ("Kev-9B joint", ("kev-9b-joint", "s1rank"), ("kev-9b-joint", "answer")),
    ("Kev-9B isolated", ("kev-9b-isolated", "s1rank"), ("kev-9b-isolated", "answer")),
    ("Clef-Flash joint", ("clef-flash-joint", "s1rank"), ("clef-flash-joint", "answer")),
    ("Clef-Flash isolated", ("clef-flash-isolated", "s1rank"), ("clef-flash-isolated", "answer")),
    ("Qwen3.8-27B", ("qwen3.8-27b-prompted", "none"), ("qwen3.8-27b-prompted-answer", "none")),
    ("Kev-27B joint", ("kev-27b-joint", "s1rank"), ("kev-27b-joint", "answer")),
    ("Kev-27B isolated", ("kev-27b-isolated", "s1rank"), ("kev-27b-isolated", "answer")),
    ("Clef joint", ("clef-joint", "s1rank"), ("clef-joint", "answer")),
    ("Clef isolated", ("clef-isolated", "s1rank"), ("clef-isolated", "answer")),
]


def table4(paper: pd.DataFrame, ours: pd.DataFrame) -> str:
    """Paper Table 4: S1Rank's question (Rel.) vs the paper's (Ans.): Avg10 nDCG@10 and DL19-23 mean ECE."""
    def ece(df, system, phrasing):
        vals = []
        for d in ("dl19", "dl20", "dl21", "dl22", "dl23"):
            m = (df.job == "rerank") & (df.system == system) & (df.dataset == d) & (df.phrasing == phrasing)
            m &= df.first_stage.isin(["bm25-d100", "official-d100"]) & (df.subset == "") & (df.variant == "")
            r = df[m]
            if len(r) and r.iloc[-1].get("ECE", "") not in ("", None):
                vals.append(float(r.iloc[-1]["ECE"]))
        return sum(vals) / len(vals) if len(vals) == 5 else float("nan")

    def avg(df, sp):
        return _mean([lookup(df, sp[0], sp[1], d) for d in REPRO])

    lines = ["| System | Avg Rel. paper / ours | Avg Ans. paper / ours | Δ paper / ours | ECE Rel. paper / ours | "
             "ECE Ans. paper / ours |", "|---|---|---|---|---|---|"]
    for label, rel, ans in T4:
        pr, pa, orl, oa = avg(paper, rel), avg(paper, ans), avg(ours, rel), avg(ours, ans)
        er_p, ea_p, er_o, ea_o = ece(paper, *rel), ece(paper, *ans), ece(ours, *rel), ece(ours, *ans)
        if orl != orl and oa != oa:
            continue
        f3 = lambda v: "–" if v != v else f"{v:.3f}"  # noqa: E731
        d_p = f"{pa - pr:+.1f}" if pa == pa and pr == pr else "–"
        d_o = f"{oa - orl:+.1f}" if oa == oa and orl == orl else "pending"
        lines.append(f"| {label} | {fmt(pr)} / {'pending' if orl != orl else fmt(orl)} | {fmt(pa)} / {fmt(oa)} | "
                     f"{d_p} / {d_o} | {f3(er_p)} / {f3(er_o) if er_o == er_o else 'pending'} | {f3(ea_p)} / {f3(ea_o)} |")
    return "\n".join(lines)


POSTHOC = [("qwen3-reranker-0.6b", "Qwen3-Reranker-0.6B"), ("qwen3-reranker-8b", "Qwen3-Reranker-8B"),
           ("prism-0.8b", "Prism-0.8B"), ("prism-4b", "Prism-4B"), ("prism-9b", "Prism-9B"),
           ("monot5-3b", "monoT5-3B"), ("bge-m3", "bge-reranker-v2-m3")]


def posthoc_table(paper: pd.DataFrame, ours: pd.DataFrame) -> str:
    """Paper Table 3, post-hoc columns: ECE native / temperature / Platt and F1@.5 native / Platt, DL19-23 means."""
    def mean(df, system, method, col):
        m = (df.job == "posthoc") & (df.system == system) & (df.variant == method)
        m &= df.dataset.isin(["dl19", "dl20", "dl21", "dl22", "dl23"])
        r = df[m]
        vals = [float(x) for x in r[col] if x not in ("", None)] if col in r else []
        return sum(vals) / len(vals) if len(vals) == 5 else float("nan")

    f3 = lambda v: "–" if v != v else f"{v:.3f}"  # noqa: E731
    f1 = lambda v: "–" if v != v else f"{100 * v:.1f}"  # noqa: E731
    lines = ["| Reranker | ECE N paper / ours | ECE T paper / ours | ECE P paper / ours | F1@.5 N paper / ours | "
             "F1@.5 P paper / ours |", "|---|---|---|---|---|---|"]
    for system, label in POSTHOC:
        cells = []
        for method, col, f in (("native", "ECE", f3), ("temperature", "ECE", f3), ("platt", "ECE", f3),
                               ("native", "cut_F1@0.5", f1), ("platt", "cut_F1@0.5", f1)):
            a, b = mean(paper, system, method, col), mean(ours, system, method, col)
            cells.append(f"{f(a)} / {f(b) if b == b else 'pending'}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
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
    with open(os.path.join(args.out, "ladder.md"), "w") as f:
        f.write("Question strictness and paraphrases (TREC DL grades: 1 related, 2 answers, 3 dedicated + exact): "
                "nDCG@10 ×100 averaged over DL19, DL20, TREC-COVID, DBPedia, and ECE on judged TREC DL pairs at "
                "grade ≥ 2 (per row, the mean over the TREC DL sets that every question of the row was run on). *answer* = the paper's question, *s1rank* = S1Rank's.\n\n" + ladder(ours) + "\n")
    with open(os.path.join(args.out, "scale.md"), "w") as f:
        f.write("Does scale close the gap? Untuned Qwen3 models of increasing size asked the paper's question "
                "(nDCG@10 ×100), against the 0.6B/8B reranker fine-tunes.\n\n" + scale(ours) + "\n")
    with open(os.path.join(args.out, "wording_paper_sets.md"), "w") as f:
        f.write("Task-specific wording on the paper's own BEIR sets (nDCG@10 ×100, all queries): Qwen3-Reranker with "
                "each dataset's MTEB instruction; untuned/Kev with the evidence question on SciFact (claims).\n\n"
                + wording_paper_sets(ours) + "\n")
    with open(os.path.join(args.out, "posthoc.md"), "w") as f:
        f.write("Paper Table 3, post-hoc calibration of the reranker fine-tunes: temperature (T) and Platt (P) scaling "
                "fitted on the BM25 top-100 of the first 1,000 MS MARCO dev queries (authors' `cdm posthoc`), "
                "evaluated on TREC DL 2019–2023 (means; ECE on judged pairs, F1@.5 = fixed cutoff at p ≥ 0.5); "
                "paper / ours.\n\n" + posthoc_table(paper, ours) + "\n")
    with open(os.path.join(args.out, "table4.md"), "w") as f:
        f.write("Paper Table 4, question wording: S1Rank's question (Rel.) vs the paper's (Ans.), 10-collection average "
                "nDCG@10 ×100 and ECE (mean over TREC DL 2019–2023, judged pairs, grade ≥ 2); paper / ours.\n\n"
                + table4(paper, ours) + "\n")
    with open(os.path.join(args.out, "graded.md"), "w") as f:
        f.write("Binary yes/no vs graded 0-3 relevance (nDCG@10 ×100). Untuned models read the logits of the digits "
                "0-3 after a prompt with the TREC DL grade definitions; Kev answers a Score question with the same four "
                "levels. Ranking by the expected grade; P(relevant) = P(grade ≥ 2) on TREC DL.\n\n" + graded(ours) + "\n")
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
