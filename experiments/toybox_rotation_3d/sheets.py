"""Contact sheets for picking frames ~90° apart: the first END_S seconds of each rotation video, every STEP_S
seconds, labelled with frame index (pilot's frames.contact_sheet).

Usage:  python sheets.py --videos <dir> --out <dir> [--step 0.25] [--end 7]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "toybox_rotation_pilot"))
from frames import contact_sheet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--step", default=0.25, type=float)
    ap.add_argument("--end", default=7.0, type=float)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for p in sorted(a.videos.glob("*_pivothead_r*.mp4")):
        dst = a.out / (p.stem + ".jpg")
        if not dst.exists():
            contact_sheet(p, step_s=a.step, cols=7, thumb_w=240, end_s=a.end).save(dst, quality=72)
            print(dst.name, flush=True)


if __name__ == "__main__":
    main()
