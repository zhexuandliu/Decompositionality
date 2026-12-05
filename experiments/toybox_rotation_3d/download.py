"""Stream the Toybox archives from Zenodo and keep only the rotation videos (rx/ry/rz, plus/minus) of the chosen
categories. Zenodo does not serve byte ranges for these files, so each archive is read from the start; the stream
stops once TARGET objects per archive have all six rotation videos (or at the end of the archive).

Usage:  python download.py --out <dir> [--target 15] [--archives vehicles,animals] [--categories car,truck,cat,duck,giraffe,horse]

Resumable in the weak sense: videos already in <out> are not written again, but the archive is re-read from the start.
Writes <out>/members_<archive>.tsv (every archive member seen: name, bytes) and <out>/manifest.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tarfile
import threading
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ARCHIVES = {"vehicles": (1290757, "vehicles.tar.gz"), "animals": (1289936, "animals.tar.gz")}   # Zenodo records
ROT = ["rxplus", "rxminus", "ryplus", "ryminus", "rzplus", "rzminus"]
PAT = re.compile(r"^([a-z]+)_(\d+)_pivothead_(r[xyz](?:plus|minus))\.mp4$")


class Counting:
    def __init__(self, f):
        self.f, self.n = f, 0

    def read(self, k=-1):
        b = self.f.read(k)
        self.n += len(b)
        return b


def complete(out: Path):
    have = defaultdict(set)
    for p in out.glob("*.mp4"):
        m = PAT.match(p.name)
        if m:
            have[f"{m.group(1)}_{m.group(2)}"].add(m.group(3))
    return {o: sorted(v) for o, v in have.items()}, sorted(o for o, v in have.items() if len(v) == 6)


def stream(name, out: Path, cats, target, log, lock):
    rec, fn = ARCHIVES[name]
    url = f"https://zenodo.org/api/records/{rec}/files/{fn}/content"
    raw = Counting(urllib.request.urlopen(url, timeout=600))
    t0, last, n, kept = time.time(), 0.0, 0, 0
    members = (out / f"members_{name}.tsv").open("a")
    with tarfile.open(fileobj=raw, mode="r|gz") as t:
        for m in t:
            n += 1
            b = os.path.basename(m.name)
            members.write(f"{m.name}\t{m.size}\n")
            mm = PAT.match(b)
            if m.isfile() and mm and mm.group(1) in cats:
                dst = out / b
                if not dst.exists():
                    tmp = out / (b + ".part")
                    with tmp.open("wb") as fh:
                        shutil.copyfileobj(t.extractfile(m), fh, 1 << 22)
                    os.replace(tmp, dst)
                    kept += 1
            if time.time() - last > 60:
                last = time.time()
                members.flush()
                _, done = complete(out)
                mine = [o for o in done if o.split("_")[0] in ARCH_CATS[name]]
                with lock:
                    print(f"[{name}] {raw.n / 1e9:6.2f} GB read, {raw.n / 1e6 / (time.time() - t0):5.1f} MB/s, "
                          f"{n} members, {kept} videos saved, {len(mine)} complete objects", flush=True)
                if len(mine) >= target:
                    break
    members.close()
    _, done = complete(out)
    log[name] = {"bytes_read": raw.n, "members_seen": n, "videos_saved": kept, "seconds": round(time.time() - t0),
                 "complete": [o for o in done if o.split("_")[0] in ARCH_CATS[name]]}
    with lock:
        print(f"[{name}] finished: {log[name]['seconds'] / 3600:.1f} h, {len(log[name]['complete'])} complete objects", flush=True)


ARCH_CATS = {"vehicles": {"airplane", "car", "helicopter", "truck"}, "animals": {"cat", "duck", "giraffe", "horse"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--target", default=15, type=int, help="stop an archive once this many of its objects are complete")
    ap.add_argument("--archives", default="vehicles,animals")
    ap.add_argument("--categories", default="car,truck,cat,duck,giraffe,horse")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cats = set(a.categories.split(","))
    log, lock = {}, threading.Lock()
    th = [threading.Thread(target=stream, args=(n, a.out, cats, a.target, log, lock)) for n in a.archives.split(",")]
    for t in th:
        t.start()
    for t in th:
        t.join()
    have, done = complete(a.out)
    (a.out / "manifest.json").write_text(json.dumps({"archives": log, "complete_objects": done, "videos_per_object": have},
                                                    indent=1))
    print(len(done), "objects with all six rotation videos:", done)


if __name__ == "__main__":
    main()
