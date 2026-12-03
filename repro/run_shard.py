"""
One GPU's share of a node job: for every SYSTEM:PHRASINGS spec and every dataset, run the authors' `cdm rerank`
command in-process on shard i/n of the queries. The loaded model is kept between datasets (load_reranker is cached),
so an 8B model is read from disk once per process instead of once per dataset.

  python run_shard.py --shard 3/8 --specs "qwen3-reranker-8b:none kev-8b-isolated:answer" --datasets "dl19 dl20" \
      [--sample 1000]          (a dataset token "nq:500" samples 500 queries of that dataset only)
"""

import argparse
import gc
import os
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--specs", required=True)
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--sample", type=int, default=None)
    a = ap.parse_args()

    import cdm.cli.rerank as rr

    original = rr.load_reranker
    cache = {}

    def cached_load(name, **kw):
        key = (name, tuple(sorted(kw.items())), os.environ.get("CDM_DATASET", "") if name.endswith("-task") else "")
        if key not in cache:
            for old in list(cache):  # one model on the GPU at a time
                del cache[old]
            gc.collect()
            try:
                import torch

                torch.cuda.empty_cache()
            except ImportError:
                pass
            cache[key] = original(name, **kw)
        return cache[key]

    rr.load_reranker = cached_load
    failures = 0
    for spec in a.specs.split():
        system, phrasings = spec.split(":")
        for tok in a.datasets.split():
            # "dataset" or "dataset:N" (a per-dataset query sample; overrides --sample)
            d, _, n = tok.partition(":")
            sample = int(n) if n else a.sample
            args = [system, d, "--phrasings", phrasings, "--shard", a.shard]
            if sample:
                args += ["--sample", str(sample)]
            if os.environ.get("CDM_BATCH_SIZE"):  # e.g. 27B joint states that do not fit 8 at a time
                args += ["--batch-size", os.environ["CDM_BATCH_SIZE"]]
            t0 = time.time()
            print(f"=== {system} [{phrasings}] {d} shard {a.shard}", flush=True)
            try:
                rr.rerank.main(args, standalone_mode=False)
            except Exception as e:  # noqa: BLE001 -- keep going with the other datasets; the merge reports gaps
                failures += 1
                print(f"FAILED {system} {d}: {type(e).__name__}: {e}", flush=True)
                import traceback

                traceback.print_exc()
            print(f"=== done {system} {d} in {time.time() - t0:.0f} s", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
