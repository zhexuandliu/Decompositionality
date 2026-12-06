"""Two easier question formats on the 7 clear vehicles (40 questions each). The rotation is given; the model checks it.

* format_mc4/ (pick the image): Image 0 shows the toy upright; a rotation is stated; which of four images A-D shows the
  toy after it? The candidates are the end frames of four of the toy's six rotation videos: the stated rotation, the
  same axis turned the other way, and two rotations about the other axes. Image 0 is the start frame of one of the two
  remaining videos, so no candidate comes from the same video as Image 0 (no matching of hands or position). The
  correct position is A, B, C, D 10 times each.
* format_tf/ (true or false): Image 1 and Image 2 (a checked pair, either order) and a stated rotation; is it the
  rotation from Image 1 to Image 2? 20 true, 20 false: 10 with the opposite direction (same axis), 10 with another
  axis; half of each with Image 1 upright, half swapped.

Rotation letters (A-F) as in the six-way questions; the text names the rotation, never the letter.

Usage:  python make_formats.py      (needs prompt_v10/questions.json and images/)
"""
from __future__ import annotations

import html
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOYS = ["car_07", "car_12", "car_15", "car_22", "truck_10", "truck_14", "truck_23"]
INVERSE = {"A": "B", "B": "A", "C": "D", "D": "C", "E": "F", "F": "E"}
AXIS_OF = {"A": "turntable", "B": "turntable", "C": "tip", "D": "tip", "E": "picture plane", "F": "picture plane"}
ROT = {
    "A": "a 90° turn about the vertical axis (like a turntable), in which what faced the camera swings to the left",
    "B": "a 90° turn about the vertical axis (like a turntable), in which what faced the camera swings to the right",
    "C": "a 90° tip about the horizontal axis, in which what faced up tips toward the camera",
    "D": "a 90° tip about the horizontal axis, in which what faced the camera tips up",
    "E": "a 90° clockwise turn about the axis through the camera (like turning a photo)",
    "F": "a 90° counter-clockwise turn about the axis through the camera (like turning a photo)",
}
SYSTEM_BODY = """You are an expert in 3D spatial reasoning and mental rotation.
You will see photographs of the same rigid toy, taken by a camera that does not move. The toy can be turned by 90 degrees about one of three axes, defined relative to the camera:
- the vertical axis (the up-down line of the picture), as on a turntable;
- the horizontal axis (the left-right line of the picture), tipping the toy toward or away from the camera;
- the axis pointing from the camera to the toy, turning the toy within the picture like a photo turned on a table.
A person's hands hold the toy, and the toy's position in the picture can differ between photographs. Ignore the hands, the background and the toy's position; judge only the toy's orientation, by looking at which parts of the toy are visible and where they point.
"""
SYSTEM_MC4 = SYSTEM_BODY + "Reply with a single letter (A, B, C or D) and nothing else: no words, no explanation."
SYSTEM_TF = SYSTEM_BODY + "Reply with a single word, True or False, and nothing else: no explanation."
N = 40


def page(title, system, qs, render):
    cards = "".join(f"<section><h3>{q['qid']}</h3>{render(q)}</section>" for q in qs)
    return ("<!doctype html><meta charset='utf-8'><title>" + title + "</title><style>body{font-family:sans-serif;"
            "max-width:1200px;margin:20px auto}img{width:19%;border:1px solid #ccc;margin:1px}section{border-bottom:"
            "1px solid #eee;padding:8px 0}pre{background:#f4f4f4;padding:8px;white-space:pre-wrap}</style>"
            f"<h1>{title}</h1><p>Answers are in questions.json, not shown here.</p><p>System prompt:</p>"
            f"<pre>{html.escape(system)}</pre>{cards}")


def write(batch, fmt, system, qs, inputs, render, note):
    out = HERE / batch
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    for q, content in zip(qs, inputs):
        (out / "inputs" / f"{q['qid']}.json").write_text(
            json.dumps({"system": system, "content": content}, indent=1, ensure_ascii=False))
    (out / "questions.json").write_text(json.dumps({"prompt_version": batch, "format": fmt, "system_prompt": system,
                                                    "note": note, "toys": TOYS, "questions": qs},
                                                   indent=1, ensure_ascii=False))
    (out / "viewer.html").write_text(page(batch, system, qs, render))
    print(len(qs), "questions ->", out)


def main():
    six = json.loads((HERE / "prompt_v10" / "questions.json").read_text())["questions"]
    orig = {(q["toy"], q["correct"]): q for q in six if not q["swapped"]}       # (toy, letter) -> upright-first pair
    pairs = {(q["toy"], q["correct"], q["swapped"]): q for q in six}
    assert all((t, L) in orig for t in TOYS for L in "ABCDEF")
    img = lambda f: {"type": "image", "file": f"../images/{f}"}

    # ---- four-image choice ----------------------------------------------------------------------------------------
    rng = random.Random(0)
    items = [(t, L) for t in TOYS for L in "ABCDEF"]
    rng.shuffle(items)
    items = sorted(items[:N])
    slots = list("ABCD" * (N // 4))
    rng.shuffle(slots)
    qs, inputs = [], []
    for (toy, L), slot in zip(items, slots):
        others = [x for x in "ABCDEF" if AXIS_OF[x] != AXIS_OF[L]]
        rng.shuffle(others)
        cand = [L, INVERSE[L]] + others[:2]
        rest = [x for x in "ABCDEF" if x not in cand]
        src = rng.choice(rest)                       # Image 0: start frame of a video that is not a candidate
        order = [c for c in cand if c != L]
        rng.shuffle(order)
        order.insert("ABCD".index(slot), L)
        kind = {L: "correct", INVERSE[L]: "opposite direction"}
        q = {"qid": f"{toy}_{L}_mc4", "toy": toy, "category": toy.split("_")[0], "rotation": L,
             "axis": AXIS_OF[L], "image0": orig[(toy, src)]["image1"], "image0_from": orig[(toy, src)]["video"],
             "candidates": {s: orig[(toy, c)]["image2"] for s, c in zip("ABCD", order)},
             "candidate_rotations": dict(zip("ABCD", order)),
             "candidate_kinds": {s: kind.get(c, "other axis") for s, c in zip("ABCD", order)}, "correct": slot}
        text = (f"Image 0 shows a toy, photographed by a fixed camera. Then the toy is given {ROT[L]}.\n"
                "Which of the four images A, B, C, D shows the toy after this rotation?\nImage 0:")
        content = [{"type": "text", "text": text}, img(q["image0"])]
        for s in "ABCD":
            content += [{"type": "text", "text": f"Image {s}:"}, img(q["candidates"][s])]
        content.append({"type": "text", "text": "Answer with one letter (A, B, C or D) only."})
        qs.append(q)
        inputs.append(content)
    write("format_mc4", "mc4", SYSTEM_MC4, qs, inputs,
          lambda q: f"<p>rotation: {html.escape(ROT[q['rotation']])}</p><img src='../images/{q['image0']}'> "
                    + " ".join(f"<img src='../images/{q['candidates'][s]}'>" for s in "ABCD"),
          "Image 0 upright; four candidate end frames: stated rotation, opposite direction, two other axes.")

    # ---- true / false ---------------------------------------------------------------------------------------------
    rng = random.Random(1)
    items = [(t, L, sw) for t in TOYS for L in "ABCDEF" for sw in (False, True)]
    rng.shuffle(items)
    kinds = ["true"] * 20 + ["opposite direction"] * 10 + ["other axis"] * 10
    # half of each kind upright-first, half swapped
    want = {(k, sw): n // 2 for k, n in (("true", 20), ("opposite direction", 10), ("other axis", 10)) for sw in (False, True)}
    qs, inputs, used = [], [], set()
    for k in ("true", "opposite direction", "other axis"):
        for sw in (False, True):
            pool = [it for it in items if it[2] == sw and it not in used]
            for toy, L, _ in pool[: want[(k, sw)]]:
                used.add((toy, L, sw))
                p = pairs[(toy, L, sw)]
                if k == "true":
                    stated = L
                elif k == "opposite direction":
                    stated = INVERSE[L]
                else:
                    stated = rng.choice([x for x in "ABCDEF" if AXIS_OF[x] != AXIS_OF[L]])
                q = {"qid": f"{p['qid']}_tf", "toy": toy, "category": toy.split("_")[0], "pair_qid": p["qid"],
                     "swapped": sw, "image1": p["image1"], "image2": p["image2"], "true_rotation": L,
                     "stated_rotation": stated, "axis": AXIS_OF[L], "kind": k,
                     "correct": "True" if k == "true" else "False"}
                text = ("Image 1 and Image 2 show the same toy, photographed by a fixed camera.\n"
                        f"Claim: the toy in Image 2 is the toy in Image 1 after {ROT[stated]}.\n"
                        "Is the claim true?\nImage 1:")
                qs.append(q)
                inputs.append([{"type": "text", "text": text}, img(q["image1"]), {"type": "text", "text": "Image 2:"},
                               img(q["image2"]), {"type": "text", "text": "Answer with one word: True or False."}])
    order = sorted(range(len(qs)), key=lambda i: qs[i]["qid"])
    qs, inputs = [qs[i] for i in order], [inputs[i] for i in order]
    assert len(qs) == N and len({q["qid"] for q in qs}) == N
    write("format_tf", "tf", SYSTEM_TF, qs, inputs,
          lambda q: f"<p>claim: {html.escape(ROT[q['stated_rotation']])}</p><img src='../images/{q['image1']}'> "
                    f"<img src='../images/{q['image2']}'>",
          "20 true, 10 false with the opposite direction, 10 false with another axis; half upright-first, half swapped.")


if __name__ == "__main__":
    main()
