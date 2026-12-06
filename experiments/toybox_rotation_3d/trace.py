"""Per-video traces for choosing frames ~90° apart: every STEP frames, the object box (pilot's locate.object_mask:
far from the wall colour and not skin) and a 24x24 grey thumbnail of the object-centred crop (for the self-similarity
used to estimate the rotation period).

Usage:  python trace.py --videos <dir> --out traces.npz [--step 3]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "toybox_rotation_pilot"))
from locate import object_mask  # noqa: E402


def trace(path: Path, step=3):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    rows, thumbs, f = [], [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if f % step == 0:
            ok, bgr = cap.retrieve()
            im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            b = object_mask(im)
            if b is None:
                rows.append((f, np.nan, np.nan, np.nan, np.nan))
                thumbs.append(np.zeros((24, 24), np.float32))
            else:
                x0, y0, x1, y1 = b
                rows.append((f, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
                cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 0.6 + 20
                g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                crop = g[max(0, int(cy - s)):int(cy + s), max(0, int(cx - s)):int(cx + s)]
                t = cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
                thumbs.append((t - t.mean()) / (t.std() + 1e-6))
        f += 1
    cap.release()
    return fps, np.array(rows, np.float32), np.array(thumbs, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--step", default=3, type=int)
    a = ap.parse_args()
    data = dict(np.load(a.out, allow_pickle=True)) if a.out.exists() else {}
    for p in sorted(a.videos.glob("*_pivothead_r*.mp4")):
        k = p.name[:-4]
        if k + "/rows" in data:
            continue
        fps, rows, th = trace(p, a.step)
        data[k + "/rows"], data[k + "/thumbs"], data[k + "/fps"] = rows, th, np.float32(fps)
        np.savez_compressed(a.out, **data)
        print(k, len(rows), flush=True)


if __name__ == "__main__":
    main()
