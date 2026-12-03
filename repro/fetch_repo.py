"""
Fetch a Hugging Face model repo at a pinned revision with pdl.py (parallel ranged downloads) into a plain directory,
then expose it as an HF cache snapshot (link_hf_cache.sh) so offline from_pretrained(repo, revision=rev) finds it.

  python fetch_repo.py REPO REVISION OUTDIR [--parts 16]
REVISION may be "main"; the resolved commit is used for the cache snapshot.
"""

import argparse
import json
import os
import subprocess
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdl import download  # noqa: E402

LINK = "/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work/link_hf_cache.sh"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("revision")
    ap.add_argument("outdir")
    ap.add_argument("--parts", type=int, default=16)
    a = ap.parse_args()
    for attempt in range(10):
        try:
            with urllib.request.urlopen(f"https://huggingface.co/api/models/{a.repo}/revision/{a.revision}",
                                        timeout=60) as r:
                info = json.load(r)
            break
        except Exception as e:  # noqa: BLE001
            print(f"api retry {attempt}: {e}", file=sys.stderr)
    sha = info["sha"]
    files = [s["rfilename"] for s in info["siblings"] if not s["rfilename"].startswith(".")]
    os.makedirs(a.outdir, exist_ok=True)
    for f in files:
        url = f"https://huggingface.co/{a.repo}/resolve/{sha}/{f}"
        out = os.path.join(a.outdir, f)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        big = f.endswith((".safetensors", ".bin", ".pt"))
        download(url, out, a.parts if big else 1)
    subprocess.run([LINK, a.repo, sha, os.path.abspath(a.outdir)], check=True)
    print(f"{a.repo}@{sha}: {len(files)} files -> {a.outdir}")


if __name__ == "__main__":
    main()
