"""Stream the Toybox archives from Zenodo and keep only the rotation videos (rx/ry/rz, plus/minus) of the chosen
categories. A .tar.gz cannot be read from the middle, so each archive is read from the start; the stream
stops once TARGET objects per archive have all six rotation videos (or at the end of the archive). Zenodo serves byte
ranges, so the stream is fetched as consecutive chunks over several parallel connections (one connection is limited
to about 1 MB/s) and fed in order to the gzip/tar reader.

Usage:  python download.py --out <dir> [--workers 16] [--target 15] [--archives vehicles,animals] [--categories car,truck,cat,duck,giraffe,horse]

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
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path

ARCHIVES = {"vehicles": (1290757, "vehicles.tar.gz"), "animals": (1289936, "animals.tar.gz")}   # Zenodo records
ROT = ["rxplus", "rxminus", "ryplus", "ryminus", "rzplus", "rzminus"]
PAT = re.compile(r"^([a-z]+)_(\d+)_pivothead_(r[xyz](?:plus|minus))\.mp4$")


class RangeReader:
    """Sequential file-like reader over an HTTP resource, fetched as CHUNK-byte ranges by WORKERS parallel
    connections, at most 2*WORKERS chunks ahead of the reader. Each chunk is retried on failure."""

    def __init__(self, url, workers=16, chunk=16 << 20):
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
        self.url, self.chunk, self.ahead = url, chunk, 2 * workers
        self.pool = ThreadPoolExecutor(workers)
        self.futs, self.next_chunk, self.buf, self.pos, self.n = {}, 0, b"", 0, 0

    def _get(self, i):
        a, b = i * self.chunk, min((i + 1) * self.chunk, self.size) - 1
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    data = r.read()
                if len(data) == b - a + 1:
                    return data
            except Exception:
                pass
            time.sleep(2 ** attempt)
        raise IOError(f"chunk {i} failed")

    def _fill(self):
        last = (self.size - 1) // self.chunk
        k = self.next_chunk
        while len(self.futs) < self.ahead and k <= last:
            if k not in self.futs:
                self.futs[k] = self.pool.submit(self._get, k)
            k += 1

    def read(self, k=-1):
        parts, need = [], (k if k >= 0 else float("inf"))
        while need > 0:
            if self.pos >= len(self.buf):
                if self.next_chunk * self.chunk >= self.size:
                    break
                self._fill()
                self.buf, self.pos = self.futs.pop(self.next_chunk).result(), 0
                self.next_chunk += 1
            take = self.buf[self.pos:self.pos + need] if need != float("inf") else self.buf[self.pos:]
            self.pos += len(take)
            need -= len(take)
            parts.append(take)
        out = b"".join(parts)
        self.n += len(out)
        return out

    def close(self):
        for f in self.futs.values():
            f.cancel()
        self.pool.shutdown(wait=False, cancel_futures=True)


def complete(out: Path):
    have = defaultdict(set)
    for p in out.glob("*.mp4"):
        m = PAT.match(p.name)
        if m:
            have[f"{m.group(1)}_{m.group(2)}"].add(m.group(3))
    return {o: sorted(v) for o, v in have.items()}, sorted(o for o, v in have.items() if len(v) == 6)


def stream(name, out: Path, cats, target, log, lock, workers):
    rec, fn = ARCHIVES[name]
    url = f"https://zenodo.org/api/records/{rec}/files/{fn}/content"
    raw = RangeReader(url, workers)
    t0, n, kept = time.time(), 0, 0
    last = t0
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
    raw.close()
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
    ap.add_argument("--workers", default=16, type=int, help="parallel connections per archive")
    ap.add_argument("--categories", default="car,truck,cat,duck,giraffe,horse")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cats = set(a.categories.split(","))
    log, lock = {}, threading.Lock()
    th = [threading.Thread(target=stream, args=(n, a.out, cats, a.target, log, lock, a.workers)) for n in a.archives.split(",")]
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
