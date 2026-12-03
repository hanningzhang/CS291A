"""
Download Pyserini prebuilt indexes with pdl.py (parallel byte ranges; Pyserini's own single-stream download is
throttled here), check the md5 and unpack them where Pyserini looks (PYSERINI_CACHE/indexes/<name>.<md5>), so
`cdm first-stage` finds them and downloads nothing.

  PYSERINI_CACHE=... python prefetch_indexes.py DATASET [DATASET ...]      (cdm dataset names)
"""

import hashlib
import os
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdl import download  # noqa: E402


def md5sum(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(index_name: str) -> str:
    from pyserini.prebuilt_index_info import TF_INDEX_INFO
    from pyserini.util import _archive_name_to_dir_name, _download_archive_name, get_cache_home

    info = TF_INDEX_INFO[index_name]
    url, md5 = info["urls"][0], info["md5"]
    archive = info.get("filename") or _download_archive_name(url, None)
    out_dir = os.path.join(get_cache_home(), "indexes")
    target = os.path.join(out_dir, f"{_archive_name_to_dir_name(archive)}.{md5}")
    if os.path.exists(target):
        return f"{index_name}: present"
    os.makedirs(out_dir, exist_ok=True)
    tarball = os.path.join(out_dir, "pdl-" + archive)
    for attempt in range(3):
        download(url, tarball, 16)
        if md5sum(tarball) == md5:
            break
        print(f"{index_name}: md5 mismatch, retry {attempt}", flush=True)
        os.remove(tarball)
    else:
        raise RuntimeError(f"{index_name}: md5 mismatch")
    with tarfile.open(tarball) as t:
        top = [m.name for m in t if m.isdir() and "/" not in m.name.strip("/")]
        t.extractall(out_dir, filter="data")
    os.rename(os.path.join(out_dir, top[0]), target)
    os.remove(tarball)
    return f"{index_name}: done -> {target}"


def main() -> None:
    from cdm.datasets import get_dataset

    names = sorted({get_dataset(d).index for d in sys.argv[1:]})
    with ThreadPoolExecutor(4) as ex:
        for msg in ex.map(fetch, names):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
