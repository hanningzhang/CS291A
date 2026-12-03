"""
System Two probe: does letting untuned Qwen3-8B think before its yes/no answer help reranking and calibration?

Same pairs (BM25 top-100 of DL19/DL20), same user turn (the paper's "answer" question), same passage truncation
(prompt <= 1024 tokens with the thinking-off template) and same readout as the paper's untuned rows
(cdm/rerankers/prompted.py): P(yes) = softmax over logsumexp of the yes-variants vs the no-variants
("yes","Yes"," yes"," Yes" / "no","No"," no"," No") at the first answer token. Only the assistant turn differs:

  off      chat template with enable_thinking=False: "<|im_start|>assistant\n<think>\n\n</think>\n\n" -> read
  think@B  chat template with enable_thinking=True: "<|im_start|>assistant\n" + greedy thinking (temperature 0,
           stopped at "</think>") + "</think>\n\n" -> read. If the thinking is not closed within B tokens it is cut
           at B tokens and force-closed with "\n</think>\n\n" (budget forcing).

The thinking is generated once with the largest budget; think@B for a smaller B uses its first B tokens, which is
what greedy decoding with max_tokens=B would produce (up to batch-level numerical noise in vLLM).

Two readouts of every condition, each on the same thinking tokens:
  vllm-bf16  (`run`) a 1-token greedy step in vLLM with allowed_token_ids = the 8 yes/no ids, logprobs=8 and
             logprobs_mode="processed_logprobs": the log-probs are a log-softmax over exactly those 8 logits, so
             z_yes - z_no equals the paper's logit difference (the normaliser cancels). One engine end to end, but
             bf16 logits tie a few percent of the passages within a query.
  hf-fp32    (`readhf`, the headline) the paper's own readout, cdm PromptedJudge (transformers, fp32 + TF32).
"off" is also compared pair by pair with the paper code's own run (outputs/<dl>/bm25-d100/qwen3-8b-prompted-answer/
none) as the sanity check. Results: results/system_two.md.

  run     (inside the vLLM container, one GPU per process): thinking generation + vLLM readout
          python system_two.py run --shard i --nshards 8 --out $W/system_two [--limit N]
  readhf  (the project venv, one GPU per process): fp32 readout of the thinking that `run` wrote
          python system_two.py readhf --shard i --nshards 8 --out $W/system_two
  eval    (the project venv: cdm.evaluation, ir_measures, scipy): summary.json, perquery_ndcg10.csv, tables.md
          python system_two.py eval --nshards 8 --out $W/system_two
"""

import argparse
import gzip
import json
import math
import os
import time

H = "/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning"
W = f"{H}/cs291a_work"
MODEL = f"{H}/models/Qwen3-8B"
COLLECTIONS = ("dl19", "dl20")
QUESTION = 'Query: {query}\nDocument: {doc}\n\nDoes the document answer the query? Answer with only "yes" or "no".'
DOC = "\x00DOC\x00"
MAX_LENGTH = 1024  # the paper's prompt budget for untuned models
THINK_OPEN, THINK_CLOSE, NL, NLNL, IM_END = 151667, 151668, 198, 271, 151645
BUDGETS = (128, 256, 512, 1024, 2048)  # think@B conditions read out; the generation runs with max(BUDGETS)


def load_pairs(limit=None):
    pairs = []
    for col in COLLECTIONS:
        with gzip.open(f"{W}/runs/{col}/bm25-d100/candidates.jsonl.gz", "rt") as f:
            for n, line in enumerate(f):
                if limit is not None and n >= limit:
                    break
                q = json.loads(line)
                for c in q["candidates"]:
                    pairs.append(dict(col=col, qid=str(q["qid"]), query=q["query"], docid=str(c["docid"]),
                                      rank=int(c["rank"]), text=c["text"]))
    return pairs


def render(tok, thinking):
    msgs = [{"role": "user", "content": QUESTION.format(query="{query}", doc=DOC)}]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    return s.split(DOC)


def build_ids(tok, pairs):
    """Token ids of the thinking-off and thinking-on prompts; passages cut exactly as PromptedJudge._ids does."""
    (pre_off, suf_off), (pre_on, suf_on) = render(tok, False), render(tok, True)
    suf_off_ids, suf_on_ids = (tok.encode(s, add_special_tokens=False) for s in (suf_off, suf_on))
    assert suf_off_ids == suf_on_ids + [THINK_OPEN, NLNL, THINK_CLOSE, NLNL], (suf_off_ids, suf_on_ids)
    cache = {}
    for p in pairs:
        if p["query"] not in cache:
            cache[p["query"]] = tuple(tok.encode(x.replace("{query}", p["query"]), add_special_tokens=False)
                                      for x in (pre_off, pre_on))
        po, pn = cache[p["query"]]
        assert po == pn
        budget = max(1, MAX_LENGTH - len(po) - len(suf_off_ids))
        doc = tok(p["text"], add_special_tokens=False, truncation=True, max_length=budget)["input_ids"]
        p["off_ids"] = po + doc + suf_off_ids
        p["on_ids"] = pn + doc + suf_on_ids
    return pairs


def thinking_ids(gen, natural, budget):
    """Assistant tokens before the answer for think@budget; also whether the budget was hit."""
    if natural and len(gen) < budget:
        return gen + [THINK_CLOSE, NLNL], False
    return gen[:budget] + [NL, THINK_CLOSE, NLNL], True


def cmd_run(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    yes = [tok.encode(v, add_special_tokens=False)[0] for v in ("yes", "Yes", " yes", " Yes")]
    no = [tok.encode(v, add_special_tokens=False)[0] for v in ("no", "No", " no", " No")]
    pairs = build_ids(tok, load_pairs(a.limit))[a.shard::a.nshards]
    os.makedirs(a.out, exist_ok=True)
    tag = f"shard{a.shard}of{a.nshards}" + (f"-limit{a.limit}" if a.limit else "")
    max_think = max(BUDGETS)
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=MAX_LENGTH + max_think + 16, gpu_memory_utilization=0.90,
              enable_prefix_caching=True, logprobs_mode="processed_logprobs", max_logprobs=20, seed=0)
    t_load = time.time() - t0
    print(f"[{tag}] {len(pairs)} pairs, model loaded in {t_load:.0f}s", flush=True)

    gen_path = f"{a.out}/gen_{tag}.jsonl.gz"
    t1 = time.time()
    if os.path.exists(gen_path):
        gens = {(g["col"], g["qid"], g["docid"]): g for g in map(json.loads, gzip.open(gen_path, "rt"))}
        t_gen = None
    else:
        sp = SamplingParams(temperature=0.0, max_tokens=max_think, stop_token_ids=[THINK_CLOSE],
                            skip_special_tokens=False)
        outs = llm.generate([TokensPrompt(prompt_token_ids=p["on_ids"]) for p in pairs], sp)
        gens = {}
        with gzip.open(gen_path + ".tmp", "wt") as f:
            for p, o in zip(pairs, outs):
                c = o.outputs[0]
                ids = list(c.token_ids)
                natural = c.finish_reason == "stop"
                eos = bool(ids) and ids[-1] == IM_END
                if ids and ids[-1] in (THINK_CLOSE, IM_END):
                    ids = ids[:-1]
                g = dict(col=p["col"], qid=p["qid"], docid=p["docid"], rank=p["rank"], natural=natural, eos=eos,
                         n=len(ids), ids=ids, text=tok.decode(ids))
                gens[(p["col"], p["qid"], p["docid"])] = g
                f.write(json.dumps(g) + "\n")
        os.replace(gen_path + ".tmp", gen_path)
        t_gen = time.time() - t1
        print(f"[{tag}] generation {t_gen:.0f}s", flush=True)

    # Readout: one prompt per distinct (pair, assistant prefix); think@B with B > thinking length = full thinking.
    t2 = time.time()
    seqs, index = [], {}
    jobs = []
    for p in pairs:
        g = gens[(p["col"], p["qid"], p["docid"])]
        conds = {"off": (p["off_ids"], False)}
        for b in BUDGETS:
            th, hit = thinking_ids(g["ids"], g["natural"], b)
            conds[f"think@{b}"] = (p["on_ids"] + th, hit)
        row = dict(col=p["col"], qid=p["qid"], docid=p["docid"], rank=p["rank"], think_len=g["n"],
                   natural=g["natural"], eos=g["eos"])
        for c, (ids, hit) in conds.items():
            key = tuple(ids)
            if key not in index:
                index[key] = len(seqs)
                seqs.append(ids)
            jobs.append((row, c, index[key], hit))
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=len(yes + no), allowed_token_ids=yes + no)
    outs = llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs], sp)
    lo, missing = [], 0
    for o in outs:
        lp = o.outputs[0].logprobs[0]
        got = {t: v.logprob for t, v in lp.items()}
        missing += sum(t not in got for t in yes + no)

        def lse(ids):
            v = [got[t] for t in ids if t in got and math.isfinite(got[t])]
            if not v:
                return -math.inf
            m = max(v)
            return m + math.log(sum(math.exp(x - m) for x in v))

        zy, zn = lse(yes), lse(no)
        d = zy - zn
        lo.append(d if math.isfinite(d) else (50.0 if zy > zn else -50.0))
    rows = {}
    for row, c, k, hit in jobs:
        r = rows.setdefault((row["col"], row["qid"], row["docid"]), dict(row))
        r[c] = lo[k]
        r[c + ":hit"] = hit
    t_read = time.time() - t2
    with open(f"{a.out}/scores_{tag}.jsonl", "w") as f:
        for r in rows.values():
            f.write(json.dumps(r) + "\n")
    stats = dict(shard=a.shard, nshards=a.nshards, n_pairs=len(pairs), n_readout_seqs=len(seqs),
                 missing_yesno_logprobs=missing, load_s=t_load, gen_s=t_gen, readout_s=t_read,
                 total_s=time.time() - t0, yes_ids=yes, no_ids=no, max_think=max_think, budgets=BUDGETS)
    with open(f"{a.out}/stats_{tag}.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(f"[{tag}] readout {t_read:.0f}s ({len(seqs)} seqs, {missing} missing yes/no logprobs); done", flush=True)


def cmd_readhf(a):
    """
    Re-read every condition of one shard with the paper's own readout (cdm PromptedJudge: transformers, fp32 weights,
    TF32 matmuls, left padding, logits_to_keep=1), on the thinking that `run` generated. vLLM's bf16 logits move in
    steps of 0.125-0.25 at |z| ~ 16-30, which ties many passages within a query; fp32 does not.
    """
    import torch

    from cdm.rerankers.pointwise_lm import _length_batches
    from cdm.rerankers.prompted import PromptedJudge

    t0 = time.time()
    judge = PromptedJudge("qwen3-8b-prompted-answer", MODEL, mode="chat", question="answer", max_length=MAX_LENGTH,
                          batch_size=a.batch_size, dtype="float32")
    tok, yes, no = judge.tokenizer, judge.yes_ids, judge.no_ids
    tag = f"shard{a.shard}of{a.nshards}" + (f"-limit{a.limit}" if a.limit else "")
    pairs = build_ids(tok, load_pairs(a.limit))[a.shard::a.nshards]
    for p in pairs[:: max(1, len(pairs) // 20)]:  # the same prompt ids as the paper code builds
        assert judge._ids(p["query"], [p["text"]])[0] == p["off_ids"], p["docid"]
    gens = {(g["col"], g["qid"], g["docid"]): g for g in map(json.loads, gzip.open(f"{a.out}/gen_{tag}.jsonl.gz", "rt"))}
    t_load = time.time() - t0
    seqs, index, jobs = [], {}, []
    for p in pairs:
        g = gens[(p["col"], p["qid"], p["docid"])]
        conds = {"off": p["off_ids"]}
        for b in BUDGETS:
            conds[f"think@{b}"] = p["on_ids"] + thinking_ids(g["ids"], g["natural"], b)[0]
        for c, ids in conds.items():
            k = index.setdefault(tuple(ids), len(seqs))
            if k == len(seqs):
                seqs.append(ids)
            jobs.append(((p["col"], p["qid"], p["docid"]), c, k))
    lo = [0.0] * len(seqs)
    t1 = time.time()
    for n, idx in enumerate(_length_batches([len(s) for s in seqs], a.batch_size)):
        enc = tok.pad({"input_ids": [seqs[i] for i in idx]}, return_tensors="pt").to(judge.device)
        with torch.inference_mode():
            last = judge.model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            d = torch.logsumexp(last[:, yes], dim=-1) - torch.logsumexp(last[:, no], dim=-1)
        for i, v in zip(idx, d.cpu().tolist()):
            lo[i] = v if math.isfinite(v) else 0.0
        if n % 50 == 0:
            print(f"[{tag}] batch {n}, {time.time() - t1:.0f}s", flush=True)
    rows = {}
    for key, c, k in jobs:
        rows.setdefault(key, dict(zip(("col", "qid", "docid"), key)))[c] = lo[k]
    with open(f"{a.out}/scores_hf_{tag}.jsonl", "w") as f:
        for r in rows.values():
            f.write(json.dumps(r) + "\n")
    stats = dict(shard=a.shard, n_pairs=len(pairs), n_seqs=len(seqs), load_s=t_load, readout_s=time.time() - t1,
                 total_s=time.time() - t0, yes_ids=yes, no_ids=no, batch_size=a.batch_size)
    with open(f"{a.out}/stats_hf_{tag}.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(f"[{tag}] hf readout of {len(seqs)} seqs in {stats['readout_s']:.0f}s; done", flush=True)


def cmd_eval(a):
    import glob

    import numpy as np
    import pandas as pd
    from scipy import stats as st

    from cdm.evaluation import calibration, evaluate, judged_pairs, paired_bootstrap
    from cdm.runs import read_qrels

    def load(prefix):
        files = sorted(glob.glob(f"{a.out}/{prefix}shard*of{a.nshards}.jsonl"))
        if len(files) != a.nshards:
            return None, None
        rows = {(r["col"], r["qid"], r["docid"]): r for f in files for r in map(json.loads, open(f))}
        sts = [json.load(open(f.replace("scores_", "stats_").replace(".jsonl", ".json"))) for f in files]
        return rows, sts

    meta, sts_v = load("scores_")
    assert meta is not None, "vLLM shards missing"
    engines = {"vllm-bf16": meta}
    hf, sts_h = load("scores_hf_")
    if hf is not None:
        engines["hf-fp32"] = hf
    conds = ["off"] + [f"think@{b}" for b in BUDGETS]
    sig = lambda x: 1.0 / (1.0 + math.exp(-x))
    summary = {}
    perq = {}
    for col in COLLECTIONS:
        keys = [k for k in meta if k[0] == col]
        qrels = read_qrels(f"{W}/runs/{col}/bm25-d100/qrels.tsv")
        base_dir = f"{W}/outputs/{col}/bm25-d100/qwen3-8b-prompted-answer/none"
        base = {(s["qid"], s["docid"]): s for s in map(json.loads, gzip.open(f"{base_dir}/scores.jsonl.gz", "rt"))}
        bm = json.load(open(f"{base_dir}/manifest.json"))["metrics"]
        bq = pd.read_csv(f"{base_dir}/perquery.csv", dtype={"qid": str}).set_index("qid")["nDCG@10"]
        S = summary[col] = {"paper-code": dict(nDCG10=bm["nDCG@10"], ECE=bm["ECE"], Brier=bm["Brier"],
                                               n_judged=bm["n_judged_pairs"])}
        perq[(col, "paper-code", "off")] = bq
        lens = np.array([meta[k]["think_len"] for k in keys])
        S["thinking"] = dict(mean=float(lens.mean()), median=float(np.median(lens)),
                             p90=float(np.percentile(lens, 90)), p99=float(np.percentile(lens, 99)),
                             max=int(lens.max()), frac_unfinished=float(np.mean([not meta[k]["natural"] for k in keys])),
                             frac_eos=float(np.mean([meta[k]["eos"] for k in keys])), n_pairs=len(keys),
                             **{f"frac_hit@{b}": float(np.mean(lens >= b)) for b in BUDGETS},
                             **{f"mean_tokens@{b}": float(np.minimum(lens, b).mean()) for b in BUDGETS})
        y_base = np.array([base[(k[1], k[2])]["score"] for k in keys])
        for eng, R in engines.items():
            E = S[eng] = {}
            for c in conds:
                run, scored = {}, []
                for k in keys:
                    run.setdefault(k[1], {})[k[2]] = R[k][c] - 1e-6 * meta[k]["rank"]
                    scored.append((k[1], k[2], sig(R[k][c])))
                means, pq = evaluate(run, qrels, rel_threshold=2)
                cal = calibration(*judged_pairs(scored, qrels, 2))
                z = np.array([R[k][c] for k in keys])
                ties = sum(len(v) - len(set(round(x, 6) for x in (R[(col, q, d)][c] for d in v)))
                           for q, v in run.items())
                lab = [(z[i], qrels[k[1]][k[2]]) for i, k in enumerate(keys) if k[2] in qrels.get(k[1], {})]
                E[c] = dict(nDCG10=means["nDCG@10"], AP=means["AP"], RR10=means["RR@10"], ECE=cal["ECE"],
                            Brier=cal["Brier"], n_judged=cal["n_judged_pairs"], n_queries=means["n_queries"],
                            mean_p_yes=float(np.mean(1 / (1 + np.exp(-z)))),
                            frac_p_extreme=float(np.mean(np.abs(z) > math.log(99))),
                            frac_tied_scores=ties / len(keys),
                            judged_acc=float(np.mean([(x > 0) == (g >= 2) for x, g in lab])),
                            judged_frac_yes=float(np.mean([x > 0 for x, g in lab])))
                perq[(col, eng, c)] = pq["nDCG@10"]
            q = perq[(col, eng, "off")].index
            tests = {}
            for c in conds[1:]:
                d1, d0 = perq[(col, eng, c)].reindex(q).values, perq[(col, eng, "off")].values
                t = st.ttest_rel(d1, d0)
                tests[c] = dict(delta=float(np.mean(d1 - d0)), t=float(t.statistic), p=float(t.pvalue),
                                p_bootstrap=paired_bootstrap(d1, d0), n=int(len(q)),
                                wins=int(np.sum(d1 > d0 + 1e-9)), losses=int(np.sum(d1 < d0 - 1e-9)))
            d1, d0 = perq[(col, eng, "off")].values, bq.reindex(q).values
            t = st.ttest_rel(d1, d0)
            tests["off vs paper-code"] = dict(delta=float(np.mean(d1 - d0)), p=float(t.pvalue))
            E["tests"] = tests
            # per-pair agreement of this engine's "off" with the paper code's fp32 run
            x = np.array([R[k]["off"] for k in keys])
            E["off_vs_paper_code"] = dict(
                pearson=float(np.corrcoef(x, y_base)[0, 1]), spearman=float(st.spearmanr(x, y_base)[0]),
                mean_abs_dz=float(np.abs(x - y_base).mean()), max_abs_dz=float(np.abs(x - y_base).max()),
                mean_abs_dp=float(np.abs(1 / (1 + np.exp(-x)) - 1 / (1 + np.exp(-y_base))).mean()),
                decision_agree=float(np.mean((x > 0) == (y_base > 0))))
            # post-hoc diagnostic: is it the yes/no decision or the confidence order that thinking changes?
            #   decision-only: rank by the binary decision, BM25 order within; hybrid: think@512's decision, the
            #   thinking-off log-odds within each decision group (costs both passes; not a proposed method)
            diag = {}
            for name, f in {
                "off decision-only": lambda k: float(R[k]["off"] > 0) - 1e-4 * meta[k]["rank"],
                "think@512 decision-only": lambda k: float(R[k]["think@512"] > 0) - 1e-4 * meta[k]["rank"],
                "BM25": lambda k: -float(meta[k]["rank"]),
                "hybrid": lambda k: 100.0 * (R[k]["think@512"] > 0) + float(np.clip(R[k]["off"], -50, 50)) / 1000,
            }.items():
                run = {}
                for k in keys:
                    run.setdefault(k[1], {})[k[2]] = f(k)
                diag[name] = evaluate(run, qrels, rel_threshold=2)[0]["nDCG@10"]
            diag["decision_flip_frac@512"] = float(np.mean([(R[k]["off"] > 0) != (R[k]["think@512"] > 0) for k in keys]))
            E["diagnostics"] = diag
        if "hf-fp32" in engines:  # does the engine matter for the thinking conditions too
            S["think@2048 vllm vs hf"] = dict(pearson=float(np.corrcoef(
                [meta[k]["think@2048"] for k in keys], [hf[k]["think@2048"] for k in keys])[0, 1]))
    gpu = dict(gpu_s_vllm=sum(s["total_s"] for s in sts_v), gpu_s_gen=sum(s["gen_s"] or 0 for s in sts_v),
               gpu_s_vllm_readout=sum(s["readout_s"] for s in sts_v),
               gpu_s_vllm_load=sum(s["load_s"] for s in sts_v),
               missing_yesno_logprobs=sum(s["missing_yesno_logprobs"] for s in sts_v),
               n_vllm_readout_seqs=sum(s["n_readout_seqs"] for s in sts_v), n_pairs=sum(s["n_pairs"] for s in sts_v))
    if sts_h:
        gpu.update(gpu_s_hf=sum(s["total_s"] for s in sts_h), gpu_s_hf_readout=sum(s["readout_s"] for s in sts_h),
                   n_hf_seqs=sum(s["n_seqs"] for s in sts_h))
    summary["gpu"] = gpu
    with open(f"{a.out}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    pd.DataFrame({"/".join(k): v for k, v in perq.items()}).to_csv(f"{a.out}/perquery_ndcg10.csv")

    # markdown tables
    out = []
    for eng in engines:
        out.append(f"\n### readout: {eng}\n")
        out.append("| Collection | Condition | nDCG@10 | Δ vs off | t-test p | W/L | ECE | Brier | P(yes)>.5 on judged | "
                   "acc. on judged | think tokens (mean) | hit budget |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for col in COLLECTIONS:
            S, E = summary[col], summary[col][eng]
            pc = S["paper-code"]
            out.append(f"| {col.upper()} | paper code, fp32 (README) | {100 * pc['nDCG10']:.1f} | | | | "
                       f"{pc['ECE']:.3f} | {pc['Brier']:.3f} | | | 0 | |")
            for c in conds:
                m = E[c]
                if c == "off":
                    tt, tk, hb = ("", "", ""), "0", ""
                else:
                    b = int(c.split("@")[1])
                    t = E["tests"][c]
                    tt = (f"{100 * t['delta']:+.1f}", f"{t['p']:.3f}", f"{t['wins']}/{t['losses']}")
                    tk, hb = f"{S['thinking'][f'mean_tokens@{b}']:.0f}", f"{100 * S['thinking'][f'frac_hit@{b}']:.1f}%"
                out.append(f"| {col.upper()} | {c} | {100 * m['nDCG10']:.1f} | {tt[0]} | {tt[1]} | {tt[2]} | "
                           f"{m['ECE']:.3f} | {m['Brier']:.3f} | {100 * m['judged_frac_yes']:.1f}% | "
                           f"{100 * m['judged_acc']:.1f}% | {tk} | {hb} |")
    with open(f"{a.out}/tables.md", "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    r.add_argument("--limit", type=int, default=None, help="first N queries per collection (smoke test)")
    r.add_argument("--out", default=f"{W}/system_two")
    h = sub.add_parser("readhf")
    h.add_argument("--shard", type=int, default=0)
    h.add_argument("--nshards", type=int, default=8)
    h.add_argument("--batch-size", type=int, default=32)
    h.add_argument("--limit", type=int, default=None)
    h.add_argument("--out", default=f"{W}/system_two")
    e = sub.add_parser("eval")
    e.add_argument("--nshards", type=int, default=8)
    e.add_argument("--out", default=f"{W}/system_two")
    a = ap.parse_args()
    {"run": cmd_run, "readhf": cmd_readhf, "eval": cmd_eval}[a.cmd](a)
