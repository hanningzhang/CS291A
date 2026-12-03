"""
Merge every configuration whose shards have all finished but which has not been merged yet (so the 30-min
README checkpoints show results while node jobs are still running). Scans
$CDM_OUTPUTS/<dataset>/<first stage>/<system>/<phrasing>/[s<N>-]shard<i>of<n>/manifest.json.

  python merge_ready.py
"""

import glob
import os
import re
import subprocess
import sys

OUT = os.environ["CDM_OUTPUTS"]
HERE = os.path.dirname(os.path.abspath(__file__))
SHARD = re.compile(r"^(?:(s\d+)-)?shard(\d+)of(\d+)$")


def main() -> int:
    groups = {}
    for m in glob.glob(os.path.join(OUT, "*", "*", "*", "*", "*", "manifest.json")):
        shard_dir = os.path.dirname(m)
        base, name = os.path.split(shard_dir)
        g = SHARD.match(name)
        if not g:
            continue
        subset, i, n = g.group(1) or "", int(g.group(2)), int(g.group(3))
        groups.setdefault((base, subset, n), set()).add(i)
    merged = 0
    for (base, subset, n), done in sorted(groups.items()):
        if len(done) < n:
            continue
        target = os.path.join(base, subset) if subset else base
        if os.path.exists(os.path.join(target, "perquery.csv")):
            continue
        phrasing_dir, phrasing = os.path.split(base)
        system_dir, system = os.path.split(phrasing_dir)
        fs_dir, first_stage = os.path.split(system_dir)
        dataset = os.path.basename(fs_dir)
        cmd = [sys.executable, os.path.join(HERE, "merge_shards.py"), dataset, system, phrasing, "--shards", str(n),
               "--first-stage", first_stage, "--bm25"]
        if subset:
            cmd += ["--sample", subset[1:]]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print((r.stdout or "").strip().splitlines()[-2:] if r.returncode == 0 else f"FAILED {cmd[2:]}: {r.stderr[-300:]}")
        merged += r.returncode == 0
    print(f"merged {merged} configuration(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
