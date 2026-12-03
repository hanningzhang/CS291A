"""
Parallel ranged download (stdlib only): the cluster throttles single connections, so a file is fetched as N byte
ranges in parallel, each retried on failure, written in place into a preallocated file.

  python pdl.py URL OUT [--parts 16]
  python pdl.py --hf REPO REVISION FILE OUTDIR [--parts 16]     (Hugging Face resolve URL)
"""

import argparse
import os
import sys
import threading
import time
import urllib.request

UA = {"User-Agent": "pdl/1.0"}


def resolve(url: str):
    """Final URL (after redirects) and size."""
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        size = int(r.headers.get("Content-Length") or 0)
        final = r.geturl()
    if not size:  # some CDNs omit the length on HEAD: ask for one byte
        req = urllib.request.Request(final, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            size = int(r.headers["Content-Range"].split("/")[-1])
    return final, size


def fetch_range(url: str, out: str, start: int, end: int, progress: list, idx: int, src: str) -> None:
    pos = start
    for attempt in range(30):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={pos}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r, open(out, "r+b") as f:
                f.seek(pos)
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    pos += len(chunk)
                    progress[idx] = pos - start
            if pos > end:
                return
        except Exception as e:  # noqa: BLE001
            print(f"  part {idx} retry {attempt}: {type(e).__name__} {str(e)[:80]}", file=sys.stderr)
            time.sleep(min(30, 2 * (attempt + 1)))
            if attempt % 5 == 4:  # signed CDN URLs expire: resolve again
                try:
                    url, _ = resolve(src)
                except Exception:  # noqa: BLE001
                    pass
    raise RuntimeError(f"part {idx} failed")


def download(url: str, out: str, parts: int) -> None:
    final, size = resolve(url)
    if os.path.exists(out) and os.path.getsize(out) == size:
        print(f"{out}: already complete ({size} B)")
        return
    tmp = out + ".pdl"
    with open(tmp, "wb") as f:
        f.truncate(size)
    step = (size + parts - 1) // parts
    progress = [0] * parts
    threads = []
    for i in range(parts):
        s, e = i * step, min(size, (i + 1) * step) - 1
        if s > e:
            continue
        t = threading.Thread(target=fetch_range, args=(final, tmp, s, e, progress, i, url), daemon=True)
        t.start()
        threads.append(t)
    t0 = time.time()
    while any(t.is_alive() for t in threads):
        time.sleep(10)
        done = sum(progress)
        print(f"  {os.path.basename(out)}: {done / 1e9:.2f}/{size / 1e9:.2f} GB, {done / 1e6 / (time.time() - t0):.1f} MB/s",
              flush=True)
    if sum(progress) < size:
        raise RuntimeError(f"{out}: incomplete ({sum(progress)} of {size})")
    os.replace(tmp, out)
    print(f"{out}: done ({size} B in {time.time() - t0:.0f} s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("args", nargs="+")
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--parts", type=int, default=16)
    a = ap.parse_args()
    if a.hf:
        repo, rev, fname, outdir = a.args
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"
        out = os.path.join(outdir, fname)
        os.makedirs(os.path.dirname(out), exist_ok=True)
    else:
        url, out = a.args
    download(url, out, a.parts)


if __name__ == "__main__":
    main()
