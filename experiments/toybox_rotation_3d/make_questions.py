"""Build the 3D-rotation identification questions from the checked frame pairs.

Usage:  python make_questions.py --videos <dir with the .mp4 files> [--pairs check/pairs.json] [--out .]

* Toys: every toy in check/pairs.json except horse_23 (its two ry videos are turntable turns) and any toy with a
  low-confidence pair. One pair per (toy, rotation video): 6 per toy.
* Each pair is asked in both orders. Swapping turns A<->B, C<->D, E<->F.
* The correct letter is the one the pair SHOWS (derived from the recorded poses in check_pairs.py; it equals the
  sign mapping rz+ B, rz- A, rx+ C, rx- D, ry+ E, ry- F for every toy except car_28's rz videos).
* Images: the full recorded 1920x1080 frame, resized to 1024x576 (same for every image; no crop). Object-centred
  crops as in the pilot were tried, but the pilot's colour-based toy locator (locate.py) picks sleeves, bracelets or
  parts of the toy in many of these frames (84 of 180 pairs had large centring errors), and no answer option involves
  translation, so the full frame is used.
* Hand-mask control: not built here (it needs a reliable toy box; see README).

Writes questions.json (one record per question, answers included: never sent to a model), images/,
inputs/<qid>.json (the exact message parts) and viewer.html (answers hidden).
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "toybox_rotation_pilot"))
from frames import read_frame  # noqa: E402

PROMPT_HEAD = ("Image 1 and Image 2 show the same toy. The camera does not move; the toy is rotated between the two "
               "images.")
PROMPT_TAIL = """How was the toy rotated?
A. Turned 90° about the vertical axis, like a turntable: the side that faced the camera now faces the left of the picture.
B. Turned 90° about the vertical axis, like a turntable: the side that faced the camera now faces the right of the picture.
C. Tipped 90° about the horizontal axis: the side that faced up now faces the camera.
D. Tipped 90° about the horizontal axis: the side that faced the camera now faces up.
E. Rotated 90° clockwise in the picture plane, like turning a photo: the side that faced up now faces the right of the picture.
F. Rotated 90° counter-clockwise in the picture plane, like turning a photo: the side that faced up now faces the left of the picture.
Answer with exactly one letter."""
INVERSE = {"A": "B", "B": "A", "C": "D", "D": "C", "E": "F", "F": "E"}
AXIS = {"rz": "vertical (turntable)", "rx": "horizontal (tip)", "ry": "picture plane"}
OUT_SIZE = (1024, 576)
EXCLUDE_TOYS = {"horse_23"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--pairs", default=HERE / "check" / "pairs.json", type=Path)
    ap.add_argument("--out", default=HERE, type=Path)
    a = ap.parse_args()
    pairs = json.loads(a.pairs.read_text())["pairs"]
    low = {p["toy"] for p in pairs if p.get("confidence") == "low"}
    toys = sorted({p["toy"] for p in pairs} - low - EXCLUDE_TOYS)
    for d in ("images", "inputs"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    qs = []
    for p in sorted((p for p in pairs if p["toy"] in toys), key=lambda p: p["video"]):
        video = p["video"] + ".mp4"
        f1, f2 = int(p["start_frame"]), int(p["end_frame"])
        files = {}
        for tag, f in (("start", f1), ("end", f2)):
            fn = f"{p['video']}_f{f:04d}.jpg"
            read_frame(a.videos / video, f).resize(OUT_SIZE, Image.LANCZOS).save(a.out / "images" / fn, quality=85)
            files[tag] = fn
        base = {"toy": p["toy"], "category": p["toy"].split("_")[0], "video": video, "axis": AXIS[p["axis"]],
                "video_axis": p["axis"], "sign": p["sign"], "pick_confidence": p.get("confidence"),
                "pick_notes": p.get("notes"), "image_size": list(OUT_SIZE)}
        for swapped in (False, True):
            order = ("end", "start") if swapped else ("start", "end")
            fr = (f2, f1) if swapped else (f1, f2)
            qid = f"{p['toy']}_{p['axis']}{p['sign']}_{'swap' if swapped else 'orig'}"
            q = dict(base, qid=qid, swapped=swapped, frame_image1=fr[0], frame_image2=fr[1], 
                     image1=files[order[0]], image2=files[order[1]],
                     correct=INVERSE[p["letter"]] if swapped else p["letter"])
            qs.append(q)
            content = [{"type": "text", "text": PROMPT_HEAD + "\nImage 1:"}, {"type": "image", "file": "images/" + q["image1"]},
                       {"type": "text", "text": "Image 2:"}, {"type": "image", "file": "images/" + q["image2"]},
                       {"type": "text", "text": PROMPT_TAIL}]
            (a.out / "inputs" / f"{qid}.json").write_text(json.dumps({"content": content}, indent=1, ensure_ascii=False))
    (a.out / "questions.json").write_text(json.dumps({
        "prompt_head": PROMPT_HEAD, "prompt_tail": PROMPT_TAIL, "toys": toys,
        "excluded_toys": {"low-confidence pair": sorted(low), "ry videos are turntable turns": sorted(EXCLUDE_TOYS)},
        "questions": qs}, indent=1, ensure_ascii=False))

    cards = []
    for q in qs:
        cards.append(f"<section><h3>{q['qid']}</h3><img src='images/{q['image1']}'> <img src='images/{q['image2']}'>"
                     "</section>")
    page = ("<!doctype html><meta charset='utf-8'><title>Toybox 3D rotations</title><style>body{font-family:sans-serif;"
            "max-width:1100px;margin:20px auto}img{width:46%;border:1px solid #ccc}section{border-bottom:1px solid #eee;"
            "padding:8px 0}pre{background:#f4f4f4;padding:8px;white-space:pre-wrap}</style>"
            f"<h1>Toybox 3D rotations: {len(qs)} questions ({len(toys)} toys)</h1><p>Answers are not shown "
            "(they are in questions.json). Every question uses this prompt, with Image 1 (left) and Image 2 (right):</p>"
            f"<pre>{html.escape(PROMPT_HEAD)}\nImage 1: [image]\nImage 2: [image]\n{html.escape(PROMPT_TAIL)}</pre>"
            + "".join(cards))
    (a.out / "viewer.html").write_text(page)
    print(len(qs), "questions,", len(toys), "toys ->", a.out)


if __name__ == "__main__":
    main()
