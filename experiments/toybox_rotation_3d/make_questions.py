"""Build the 3D-rotation identification questions from the checked frame pairs.

Usage:  python make_questions.py --videos <dir with the .mp4 files> [--prompt v1|v2] [--out <batch dir>]
        v1 (default, out = this folder): the prompt from the spec. v2 (out = prompt_v2/): the six rotations are
        listed before the images. v3: system prompt + concise options. v4: v3 + hints on telling the six apart.
        v5: v4 + "first decide the axis, then the direction". v6: as v5, but the answer is "<axis>, <letter>".
        v7: every option says where parts in Image 1 end up in Image 2 (valid in both orders); symmetric axis hints.
        v8: original order only (Image 1 = the upright start pose; 180 questions); options described from that pose.
        v9: as v8, 7 clear vehicles only (42 questions); turntable = back / front now faces the camera.
        v10: 7 clear vehicles, both orders (84); detailed system prompt; options say only how the toy moves.
        v10_img2only: v10 with Image 1 replaced by a grey image (control: can Image 2 alone give the answer?). Same image pairs, same answers; the images are shared (always in ./images).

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
import os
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
PROMPT_V2_HEAD = """Image 1 and Image 2 show the same toy. The camera does not move; the toy is rotated between the two images.
The rotation is one of these six. Each is a 90° turn about one of three axes:
the vertical axis (the up-down line of the picture), the horizontal axis (the left-right line of the picture),
or the axis pointing at the camera.
A. 90° about the vertical axis, like a turntable: the side that faced the camera turns to face the left of the picture.
B. 90° about the vertical axis, like a turntable: the side that faced the camera turns to face the right of the picture.
C. 90° about the horizontal axis, tipping the toy: the side that faced up turns to face the camera.
D. 90° about the horizontal axis, tipping the toy: the side that faced the camera turns to face up.
E. 90° clockwise about the axis pointing at the camera, like turning a photo: the top of the toy turns to point to the right of the picture.
F. 90° counter-clockwise about the axis pointing at the camera, like turning a photo: the top of the toy turns to point to the left of the picture.
Look at the two images below and choose the rotation that turns Image 1 into Image 2."""
PROMPT_V2_TAIL = "Answer with exactly one letter (A, B, C, D, E or F) and nothing else."
SYSTEM_V3 = ("You are an expert in 3D spatial reasoning. You will see two photos of the same toy taken by a fixed camera. "
             "Between the photos the toy was turned by 90 degrees in one of six ways. Identify which one. "
             "Reply with a single letter only, with no explanation.")
OPTIONS_V3 = """A. Turntable turn (about the vertical axis): the side facing the camera moves to the left.
B. Turntable turn (about the vertical axis): the side facing the camera moves to the right.
C. Tip (about the horizontal axis): the top of the toy comes to face the camera.
D. Tip (about the horizontal axis): the side facing the camera moves to the top.
E. Picture-plane turn, clockwise: the top of the toy moves to the right.
F. Picture-plane turn, counter-clockwise: the top of the toy moves to the left."""
PROMPT_V3_HEAD = ("Image 1 and Image 2 show the same toy, photographed by a fixed camera. Between them the toy was "
                  "turned 90° in one of six ways:\n" + OPTIONS_V3 + "\nWhich rotation turns Image 1 into Image 2?")
HINTS_V4 = """How to tell them apart:
- Picture-plane turn (E/F): the same side of the toy still faces the camera; the whole outline is turned like a rotated photo. If the toy's top now points right, it is E; if it points left, it is F.
- Turntable turn (A/B): the toy stays upright, but you now see a different side of it (for example its front or back instead of its side). If the end of the toy that was on the right of the picture now faces the camera, it is A; if the end that was on the left of the picture now faces the camera, it is B.
- Tip (C/D): the toy no longer stands upright; you now see its top or its underside. If you now look down on its top, it is C; if you now see its underside, it is D.
- Ignore the hands and where the toy is in the picture."""
PROMPT_V4_HEAD = ("Image 1 and Image 2 show the same toy, photographed by a fixed camera. Between them the toy was "
                  "turned 90° in one of six ways:\n" + OPTIONS_V3 + "\n" + HINTS_V4 + "\nWhich rotation turns Image 1 into Image 2?")
PROMPT_V3_TAIL = "Answer with one letter (A-F) only."
STEPS_V5 = ("Work in two steps: first decide the axis (picture plane, turntable or tip), then decide the direction "
            "within that axis.")
PROMPT_V5_HEAD = PROMPT_V4_HEAD.replace("\nWhich rotation turns Image 1 into Image 2?",
                                        "\n" + STEPS_V5 + "\nWhich rotation turns Image 1 into Image 2?")
SYSTEM_V6 = ("You are an expert in 3D spatial reasoning. You will see two photos of the same toy taken by a fixed camera. "
             "Between the photos the toy was turned by 90 degrees in one of six ways. Identify which one. "
             "First name the axis, then give the letter, in exactly the requested form, with no explanation.")
PROMPT_V6_TAIL = ("First name the axis (turntable, tip or picture-plane), then give the letter. Answer in exactly this "
                  "form, with nothing else: <axis>, <letter>   (for example: tip, D)")
SYSTEM_V7 = ("You are an expert in 3D spatial reasoning. You will see two photos of the same toy taken by a fixed camera. "
             "Between the photos the toy was turned 90° in one of six ways. Reply with a single letter only.")
PROMPT_V7_HEAD = """Image 1 and Image 2 show the same toy, photographed by a fixed camera. Between them the toy was turned 90° in one of six ways. Each option says where parts of the toy in Image 1 end up in Image 2:
A. Turntable turn (vertical axis): what faced the camera in Image 1 faces the left of the picture in Image 2; what faced the right faces the camera.
B. Turntable turn (vertical axis): what faced the camera in Image 1 faces the right of the picture in Image 2; what faced the left faces the camera.
C. Tip (horizontal axis): what faced up in Image 1 faces the camera in Image 2; what faced the camera faces down.
D. Tip (horizontal axis): what faced the camera in Image 1 faces up in Image 2; what faced down faces the camera.
E. Picture-plane turn, clockwise: what pointed up in Image 1 points right in Image 2; what pointed left points up.
F. Picture-plane turn, counter-clockwise: what pointed up in Image 1 points left in Image 2; what pointed right points up.
How to find the axis:
- Picture-plane turn (E/F): the same side of the toy faces the camera in both images; the outline is turned like a rotated photo.
- Turntable turn (A/B): the toy stays upright in both images, but a different side of it faces the camera.
- Tip (C/D): in one of the two images you see the toy's top or its underside.
Ignore the hands and where the toy is in the picture.
First decide the axis, then the direction. Which rotation turns Image 1 into Image 2?"""
PROMPT_V8_HEAD = """Image 1 and Image 2 show the same toy, photographed by a fixed camera. In Image 1 the toy stands upright, in its usual pose. Between the two images the toy was turned 90° in one of six ways:
A. Turntable turn (vertical axis): the toy stays upright; the side that faced the camera now faces the left of the picture, and the part that was on the right of the picture now faces the camera.
B. Turntable turn (vertical axis): the toy stays upright; the side that faced the camera now faces the right of the picture, and the part that was on the left of the picture now faces the camera.
C. Tip (horizontal axis): the toy's top now faces the camera; you look down onto its top.
D. Tip (horizontal axis): the toy's underside now faces the camera; you see its bottom (for example its wheels, feet or base).
E. Picture-plane turn, clockwise: the same side still faces the camera; the toy's top now points to the right, and the part that was on the left now points up.
F. Picture-plane turn, counter-clockwise: the same side still faces the camera; the toy's top now points to the left, and the part that was on the left now points down.
Ignore the hands and where the toy is in the picture.
First decide the axis (turntable: still upright, another side shows; tip: top or underside shows; picture plane: same side, outline turned), then the direction. Which rotation turns Image 1 into Image 2?"""
PROMPT_V9_HEAD = """Image 1 and Image 2 show the same toy vehicle, photographed by a fixed camera. In Image 1 the toy stands upright on its wheels and is seen from the side, with its front on the left of the picture. Between the two images the toy was turned 90° in one of six ways:
A. Turntable turn (vertical axis): the toy stays upright on its wheels; its back (rear end) now faces the camera.
B. Turntable turn (vertical axis): the toy stays upright on its wheels; its front (headlights, grille) now faces the camera.
C. Tip (horizontal axis): the toy's top (roof) now faces the camera; you look down onto it.
D. Tip (horizontal axis): the toy's underside now faces the camera; you see its bottom and the wheels from below.
E. Picture-plane turn, clockwise: the same side still faces the camera; its front points up and its roof points to the right.
F. Picture-plane turn, counter-clockwise: the same side still faces the camera; its front points down and its roof points to the left.
Ignore the hands and where the toy is in the picture.
First decide the axis (turntable: still upright, now seen end-on; tip: roof or underside shows; picture plane: same side, outline turned upright), then the direction. Which rotation turns Image 1 into Image 2?"""
SYSTEM_V10 = """You are an expert in 3D spatial reasoning and mental rotation.
You will see two photographs, Image 1 and Image 2, of the same rigid toy, taken by a camera that does not move. Between the two photographs a person turned the toy by exactly 90 degrees about one of three axes, defined relative to the camera:
- the vertical axis (the up-down line of the picture), as on a turntable;
- the horizontal axis (the left-right line of the picture), tipping the toy toward or away from the camera;
- the axis pointing from the camera to the toy, turning the toy within the picture like a photo turned on a table.
The person's hands hold the toy, and the toy may also shift a little within the picture. Ignore the hands, the background and the toy's position; judge only how the toy's orientation changed from Image 1 to Image 2, by comparing which parts of the toy are visible in each image and where they point.
Reply with a single letter and nothing else: no words, no explanation."""
PROMPT_V10_HEAD = """Image 1 and Image 2 show the same toy, photographed by a fixed camera. Between them the toy was rotated 90° in one of six ways:
A. Vertical axis (turntable): what faced the camera swings to the left.
B. Vertical axis (turntable): what faced the camera swings to the right.
C. Horizontal axis (tip): what faced up tips toward the camera.
D. Horizontal axis (tip): what faced the camera tips up.
E. Axis through the camera (like turning a photo): clockwise.
F. Axis through the camera (like turning a photo): counter-clockwise.
Which rotation turns Image 1 into Image 2?"""
# text before Image 1, text after Image 2, system prompt
PROMPTS = {"v1": (PROMPT_HEAD, PROMPT_TAIL, None), "v2": (PROMPT_V2_HEAD, PROMPT_V2_TAIL, None),
           "v3": (PROMPT_V3_HEAD, PROMPT_V3_TAIL, SYSTEM_V3), "v4": (PROMPT_V4_HEAD, PROMPT_V3_TAIL, SYSTEM_V3),
           "v5": (PROMPT_V5_HEAD, PROMPT_V3_TAIL, SYSTEM_V3), "v6": (PROMPT_V5_HEAD, PROMPT_V6_TAIL, SYSTEM_V6),
           "v7": (PROMPT_V7_HEAD, PROMPT_V3_TAIL, SYSTEM_V7), "v8": (PROMPT_V8_HEAD, PROMPT_V3_TAIL, SYSTEM_V7),
           "v9": (PROMPT_V9_HEAD, PROMPT_V3_TAIL, SYSTEM_V7),
           "v10": (PROMPT_V10_HEAD, PROMPT_V3_TAIL, SYSTEM_V10),
           "v10_img2only": (PROMPT_V10_HEAD, PROMPT_V3_TAIL, SYSTEM_V10)}
# control: Image 1 is replaced by a plain grey image of the same size (same text), so only Image 2 carries information
BLANK_IMAGE1 = {"v10_img2only"}
BLANK = "blank_grey.jpg"
ORIGINAL_ONLY = {"v8", "v9"}
# v9: the 7 toys whose six pairs are all clear (checked by eye) and that start with the front on the left
EASY7 = {"car_07", "car_12", "car_15", "car_22", "truck_10", "truck_14", "truck_23"}
TOYS_ONLY = {"v9": EASY7, "v10": EASY7, "v10_img2only": EASY7}   # Image 1 is always the start pose (toy upright); no swapped questions
INVERSE = {"A": "B", "B": "A", "C": "D", "D": "C", "E": "F", "F": "E"}
AXIS = {"rz": "vertical (turntable)", "rx": "horizontal (tip)", "ry": "picture plane"}
OUT_SIZE = (1024, 576)
EXCLUDE_TOYS = {"horse_23"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--pairs", default=HERE / "check" / "pairs.json", type=Path)
    ap.add_argument("--prompt", default="v1", choices=sorted(PROMPTS))
    ap.add_argument("--out", default=None, type=Path, help="default: this folder (v1), prompt_v2/ (v2)")
    a = ap.parse_args()
    a.out = a.out or (HERE if a.prompt == "v1" else HERE / f"prompt_{a.prompt}")
    head, tail, system = PROMPTS[a.prompt]
    img_dir = HERE / "images"
    rel = os.path.relpath(img_dir, a.out)
    pairs = json.loads(a.pairs.read_text())["pairs"]
    low = {p["toy"] for p in pairs if p.get("confidence") == "low"}
    toys = sorted({p["toy"] for p in pairs} - low - EXCLUDE_TOYS)
    if a.prompt in TOYS_ONLY:
        toys = sorted(set(toys) & TOYS_ONLY[a.prompt])
    img_dir.mkdir(exist_ok=True)
    if not (img_dir / BLANK).exists():
        Image.new("RGB", OUT_SIZE, (128, 128, 128)).save(img_dir / BLANK, quality=85)
    (a.out / "inputs").mkdir(parents=True, exist_ok=True)
    qs = []
    for p in sorted((p for p in pairs if p["toy"] in toys), key=lambda p: p["video"]):
        video = p["video"] + ".mp4"
        f1, f2 = int(p["start_frame"]), int(p["end_frame"])
        files = {}
        for tag, f in (("start", f1), ("end", f2)):
            fn = f"{p['video']}_f{f:04d}.jpg"
            if not (img_dir / fn).exists():
                read_frame(a.videos / video, f).resize(OUT_SIZE, Image.LANCZOS).save(img_dir / fn, quality=85)
            files[tag] = fn
        base = {"toy": p["toy"], "category": p["toy"].split("_")[0], "video": video, "axis": AXIS[p["axis"]],
                "video_axis": p["axis"], "sign": p["sign"], "pick_confidence": p.get("confidence"),
                "pick_notes": p.get("notes"), "image_size": list(OUT_SIZE)}
        for swapped in ((False,) if a.prompt in ORIGINAL_ONLY else (False, True)):
            order = ("end", "start") if swapped else ("start", "end")
            fr = (f2, f1) if swapped else (f1, f2)
            qid = f"{p['toy']}_{p['axis']}{p['sign']}_{'swap' if swapped else 'orig'}"
            q = dict(base, qid=qid, swapped=swapped, frame_image1=fr[0], frame_image2=fr[1], 
                     image1=files[order[0]], image2=files[order[1]],
                     correct=INVERSE[p["letter"]] if swapped else p["letter"])
            qs.append(q)
            img1 = BLANK if a.prompt in BLANK_IMAGE1 else q["image1"]
            content = [{"type": "text", "text": head + "\nImage 1:"}, {"type": "image", "file": f"{rel}/{img1}"},
                       {"type": "text", "text": "Image 2:"}, {"type": "image", "file": f"{rel}/{q['image2']}"},
                       {"type": "text", "text": tail}]
            msg = {"content": content} if system is None else {"system": system, "content": content}
            (a.out / "inputs" / f"{qid}.json").write_text(json.dumps(msg, indent=1, ensure_ascii=False))
    (a.out / "questions.json").write_text(json.dumps({
        "prompt_version": a.prompt, "system_prompt": system, "prompt_head": head, "prompt_tail": tail, "toys": toys,
        "excluded_toys": {"low-confidence pair": sorted(low), "ry videos are turntable turns": sorted(EXCLUDE_TOYS)},
        "questions": qs}, indent=1, ensure_ascii=False))

    cards = []
    for q in qs:
        cards.append(f"<section><h3>{q['qid']}</h3><img src='{rel}/{q['image1']}'> <img src='{rel}/{q['image2']}'>"
                     "</section>")
    page = ("<!doctype html><meta charset='utf-8'><title>Toybox 3D rotations</title><style>body{font-family:sans-serif;"
            "max-width:1100px;margin:20px auto}img{width:46%;border:1px solid #ccc}section{border-bottom:1px solid #eee;"
            "padding:8px 0}pre{background:#f4f4f4;padding:8px;white-space:pre-wrap}</style>"
            f"<h1>Toybox 3D rotations: {len(qs)} questions ({len(toys)} toys)</h1><p>Answers are not shown "
            "(they are in questions.json). Every question uses this prompt, with Image 1 (left) and Image 2 (right):</p>"
            + (f"<p>System prompt:</p><pre>{html.escape(system)}</pre><p>User message:</p>" if system else "") + f"<pre>{html.escape(head)}\nImage 1: [image]\nImage 2: [image]\n{html.escape(tail)}</pre>"
            + "".join(cards))
    (a.out / "viewer.html").write_text(page)
    print(len(qs), "questions,", len(toys), "toys ->", a.out)


if __name__ == "__main__":
    main()
