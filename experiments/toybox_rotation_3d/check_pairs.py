"""Collect the visually picked frame pairs (one per video), derive the letter each pair shows from the recorded
pose descriptions, and build the checking pages:

* check/mapping.html: per (axis, sign), how many toys' pairs show each letter, plus one example pair;
* check/all_pairs.html: every picked pair with its derived letter, for checking frame choices.

Letters (from the prompt):
  A/B turntable (vertical axis): the side that faced the camera now faces the left (A) / right (B) of the picture.
  C/D tip (horizontal axis): the side that faced up now faces the camera (C) / the camera-facing side now faces up (D).
  E/F in the picture plane: clockwise (E) / counter-clockwise (F).

Usage:  python check_pairs.py --videos <dir> --picks <dir with group*.json> [--out check]
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "toybox_rotation_pilot"))
from frames import read_frame  # noqa: E402
from locate import center  # noqa: E402

AXIS = {"rz": "turntable (vertical axis)", "rx": "tip (horizontal axis)", "ry": "picture plane"}
# turntable plane: x = picture right, z = toward the camera
VEC = {"left": (-1, 0), "right": (1, 0), "camera": (0, 1), "away": (0, -1)}


def rot90(v, s):          # s=+1: counter-clockwise in the (x, z) plane seen from above
    x, z = v
    return (-z, x) if s > 0 else (z, -x)


def derive_letter(axis, p):
    """The letter the picked pair shows, from the recorded poses; None if the description does not determine it."""
    sf, ef, face = p.get("start_front"), p.get("end_front"), p.get("end_facing_camera")
    if axis == "rz":
        if sf not in VEC or ef not in VEC:
            if sf in ("left", "right") and face in ("front", "back"):
                ef = "camera" if face == "front" else "away"
            else:
                return None
        for s in (1, -1):
            if rot90(VEC[sf], s) == VEC[ef]:
                cam = rot90(VEC["camera"], s)
                return {(-1, 0): "A", (1, 0): "B"}.get(cam)
        return None
    if axis == "rx":
        return {"top": "C", "underside": "D"}.get(face)
    if axis == "ry":
        return {"clockwise": "E", "counterclockwise": "F"}.get(p.get("rotation_sense"))
    return None


CROP_W, CROP_H, OUT_W = 1440, 1080, 512        # checking thumbnails; question images are made later


def crop(video, frame):
    im = read_frame(video, frame)
    c = center(im)
    cx = c[0] if c else im.width / 2
    x0 = int(min(max(cx - CROP_W / 2, 0), im.width - CROP_W))
    im = im.crop((x0, 0, x0 + CROP_W, CROP_H))
    return im.resize((OUT_W, round(OUT_W * CROP_H / CROP_W)), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--picks", required=True, type=Path)
    ap.add_argument("--out", default=HERE / "check", type=Path)
    a = ap.parse_args()
    picks = {}
    for f in sorted(a.picks.glob("group*.json")):
        picks.update(json.loads(f.read_text()))
    (a.out / "img").mkdir(parents=True, exist_ok=True)
    rows, tally = [], defaultdict(Counter)
    for vid, p in sorted(picks.items()):
        toy, rot = vid.split("_pivothead_")
        axis, sign = rot[:2], rot[2:]
        letter = derive_letter(axis, p)
        tally[(axis, sign)][letter or "?"] += 1
        files = []
        for tag in ("start", "end"):
            fn = f"img/{vid}_{tag}.jpg"
            if not (a.out / fn).exists():
                crop(a.videos / f"{vid}.mp4", int(p[f"{tag}_frame"])).save(a.out / fn, quality=80)
            files.append(fn)
        rows.append(dict(p, video=vid, toy=toy, axis=axis, sign=sign, letter=letter, files=files))
    mapping = {f"{ax}{sg}": t.most_common(1)[0][0] for (ax, sg), t in tally.items()}
    for r in rows:
        r["agrees"] = r["letter"] == mapping[r["axis"] + r["sign"]]
    (a.out / "pairs.json").write_text(json.dumps({"mapping_majority": mapping, "pairs": rows}, indent=1))

    css = ("<style>body{font-family:sans-serif;font-size:13px}td{vertical-align:top;padding:4px}"
           "img{width:256px}.bad{background:#fdd}.low{background:#ffe9b3}</style>")
    head = "<!DOCTYPE html><meta charset='utf-8'>" + css
    m = [head, "<h2>Axis / sign &rarr; letter (derived from the picked pairs)</h2>",
         "<p>Letters: A/B turntable, camera-facing side goes to the left (A) / right (B); C/D tip, top comes to the camera "
         "(C) / camera-facing side goes up (D); E/F picture plane, clockwise (E) / counter-clockwise (F).</p><table border=1>"
         "<tr><th>video</th><th>axis seen</th><th>letters over toys</th><th>proposed</th><th>example (start, end)</th></tr>"]
    for ax in ("rz", "rx", "ry"):
        for sg in ("plus", "minus"):
            t = tally[(ax, sg)]
            prop = mapping[ax + sg]
            ex = next((r for r in rows if r["axis"] == ax and r["sign"] == sg and r["agrees"]
                       and r.get("confidence") == "high"), None) or next(r for r in rows if r["axis"] == ax and r["sign"] == sg)
            m.append(f"<tr><td>r{ax[1]}{sg}</td><td>{AXIS[ax]}</td><td>{dict(t)}</td><td><b>{prop}</b></td>"
                     f"<td>{ex['toy']}<br><img src='{ex['files'][0]}'> <img src='{ex['files'][1]}'></td></tr>")
    m.append("</table>")
    (a.out / "mapping.html").write_text("\n".join(m))

    h = [head, f"<h2>All {len(rows)} picked pairs</h2><p>Red: derived letter disagrees with the majority for its video "
         "type (or undetermined). Yellow: picker's confidence not high.</p><table border=1>"]
    for r in rows:
        cls = "bad" if not r["agrees"] else ("low" if r.get("confidence") != "high" else "")
        h.append(f"<tr class='{cls}'><td>{r['video']}<br>frames {r['start_frame']} &rarr; {r['end_frame']}<br>"
                 f"letter <b>{r['letter']}</b> (majority {mapping[r['axis'] + r['sign']]})<br>"
                 f"front {r.get('start_front')} &rarr; {r.get('end_front')}; facing camera: {r.get('end_facing_camera')}"
                 f"{'; ' + str(r.get('rotation_sense')) if r['axis'] == 'ry' else ''}<br>confidence {r.get('confidence')}"
                 f"<br>{html.escape(str(r.get('notes') or ''))}</td>"
                 f"<td><img src='{r['files'][0]}'></td><td><img src='{r['files'][1]}'></td></tr>")
    h.append("</table>")
    (a.out / "all_pairs.html").write_text("\n".join(h))
    print("majority mapping:", mapping)
    for (ax, sg), t in sorted(tally.items()):
        print(f"r{ax[1]}{sg}", dict(t))
    print(sum(not r["agrees"] for r in rows), "pairs disagree with the majority;",
          sum(r.get("confidence") != "high" for r in rows), "not high confidence")


if __name__ == "__main__":
    main()
