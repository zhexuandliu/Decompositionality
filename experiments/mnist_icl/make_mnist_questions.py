"""MNIST version of the Toybox rigid-motion questions: R, T, RT, M, RM, TM (10 each by default).

Usage:  python make_mnist_questions.py --mnist <dir with t10k-*-ubyte.gz> [--out batch1] [--n 10] [--seed 0]

* Each image: a 28x28 MNIST test digit (white on black) placed on a 48x48 black canvas, then enlarged to 384x384.
* Exact operations on the digit's 28x28 patch:
  * rotations about the patch centre (90/180/270 degrees);
  * left-right (or top-bottom) mirror of the patch;
  * shifts of the patch on the canvas, with the uncovered area filled with the black background.
* Same question format and instruction as the Toybox batch: 3 example pairs (3 different digits), a query (a 4th
  digit) and 4 candidates. Each question is written twice:
  * `inputs.json`: no system prompt;
  * `inputs_system.json`: the same plus a system prompt (SYSTEM_PROMPT below).
* Composite tasks use 2x2 candidate sets, so each component value appears in exactly two candidates; the answer
  cannot be found by picking the candidate that shares the most features with the others. The two variants
  alternate within each task:
  * RT: {r, -r} x {move t, no move} and {r, no rotation} x {move t, opposite move};
  * RM: {r, -r} x {mirror, none} and {r, no rotation} x {mirror left-right, mirror top-bottom};
  * TM: {mirror, none} x {move t, opposite move} and {mirror left-right, mirror top-bottom} x {move t, no move}.
* Digits 0, 1, 8 (near-symmetric) and 6, 9 (a 180-degree turn looks like the other digit) are not used. Questions
  whose four candidates are not clearly different are redrawn.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "toybox_rotation_pilot"))
from build_question import PROMPT, composite  # noqa: E402  (same instruction and sheet layout as Toybox)

SYSTEM_PROMPT = ("You are a careful visual reasoning assistant. Each task shows several example pairs of images, a "
                 "query image and four candidate images. Study the examples closely, work out exactly what changed "
                 "between each \"Before\" and \"After\" image, and choose the candidate that results from applying "
                 "the same change to the query image.")
CANVAS, PATCH, SHIFT, OUT = 48, 28, 12, 384
DIRS = {"left": (-SHIFT, 0), "right": (SHIFT, 0), "up": (0, -SHIFT), "down": (0, SHIFT)}
OPP = {"left": "right", "right": "left", "up": "down", "down": "up"}
DIGITS = [2, 3, 4, 5, 7]


def load_mnist(d: Path):
    x = np.frombuffer(gzip.open(d / "t10k-images-idx3-ubyte.gz").read(), np.uint8, offset=16).reshape(-1, 28, 28)
    y = np.frombuffer(gzip.open(d / "t10k-labels-idx1-ubyte.gz").read(), np.uint8, offset=8)
    return x, y


def render(patch, rot=0, mirror=None, move=None):
    """rot: degrees counter-clockwise (multiple of 90) applied first, then the mirror, then the move."""
    p = np.rot90(patch, k=(rot // 90) % 4)
    if mirror == "h":
        p = p[:, ::-1]
    elif mirror == "v":
        p = p[::-1, :]
    dx, dy = DIRS[move] if move else (0, 0)
    canvas = np.zeros((CANVAS, CANVAS), np.uint8)
    x0, y0 = (CANVAS - PATCH) // 2 + dx, (CANVAS - PATCH) // 2 + dy
    xs, ys = max(x0, 0), max(y0, 0)
    xe, ye = min(x0 + PATCH, CANVAS), min(y0 + PATCH, CANVAS)
    canvas[ys:ye, xs:xe] = np.maximum(canvas[ys:ye, xs:xe], p[ys - y0:ye - y0, xs - x0:xe - x0])
    return canvas


def to_image(a):
    return Image.fromarray(a).convert("RGB").resize((OUT, OUT), Image.BILINEAR)


def spec(rot=0, mirror=None, move=None):
    return {"rot": rot, "mirror": mirror, "move": move}


def rules_and_candidates(task, i, rng):
    """Returns (rule spec, list of (kind, spec, correct))."""
    if task == "R":
        r = [90, -90, 180, 90, -90, 180, 90, -90, 180, 90][i % 10]
        return spec(rot=r), [(f"rotate {k}", spec(rot=k), k == r % 360) for k in (0, 90, 180, 270)]
    if task == "T":
        t = list(DIRS)[i % 4]
        return spec(move=t), [(f"move {d}", spec(move=d), d == t) for d in DIRS]
    if task == "M":
        return spec(mirror="h"), [("mirror left-right", spec(mirror="h"), True), ("mirror top-bottom", spec(mirror="v"), False),
                                  ("rotate 180", spec(rot=180), False), ("unchanged", spec(), False)]
    r = [90, -90][i % 2]
    t = list(DIRS)[(i // 2) % 4]
    variant = i % 2 == 0
    if task == "RT":
        rule = spec(rot=r, move=t)
        if variant:
            c = [("rotate + move", spec(rot=r, move=t), True), ("rotate only (move dropped)", spec(rot=r), False),
                 ("other rotation + move", spec(rot=-r, move=t), False), ("other rotation only", spec(rot=-r), False)]
        else:
            c = [("rotate + move", spec(rot=r, move=t), True), ("rotate + opposite move", spec(rot=r, move=OPP[t]), False),
                 ("move only (rotation dropped)", spec(move=t), False), ("opposite move only", spec(move=OPP[t]), False)]
        return rule, c
    if task == "RM":
        rule = spec(rot=r, mirror="h")
        if variant:
            c = [("rotate then mirror", spec(rot=r, mirror="h"), True), ("rotate only (mirror dropped)", spec(rot=r), False),
                 ("other rotation then mirror (= mirror first: wrong order)", spec(rot=-r, mirror="h"), False),
                 ("other rotation only", spec(rot=-r), False)]
        else:
            c = [("rotate then mirror", spec(rot=r, mirror="h"), True), ("rotate then top-bottom mirror", spec(rot=r, mirror="v"), False),
                 ("mirror only (rotation dropped)", spec(mirror="h"), False), ("top-bottom mirror only", spec(mirror="v"), False)]
        return rule, c
    if task == "TM":
        rule = spec(mirror="h", move=t)
        if variant:
            c = [("mirror + move", spec(mirror="h", move=t), True), ("mirror + opposite move", spec(mirror="h", move=OPP[t]), False),
                 ("move only (mirror dropped)", spec(move=t), False), ("opposite move only", spec(move=OPP[t]), False)]
        else:
            c = [("mirror + move", spec(mirror="h", move=t), True), ("mirror only (move dropped)", spec(mirror="h"), False),
                 ("top-bottom mirror + move", spec(mirror="v", move=t), False), ("top-bottom mirror only", spec(mirror="v"), False)]
        return rule, c
    raise ValueError(task)


def distinct(imgs, thresh=0.12):
    """All pairs of 48x48 images differ in at least `thresh` of the ink."""
    for a in range(len(imgs)):
        for b in range(a + 1, len(imgs)):
            ink = max((imgs[a] > 64).sum(), 1)
            if ((imgs[a] > 64) != (imgs[b] > 64)).sum() / ink < thresh:
                return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mnist", required=True, type=Path)
    ap.add_argument("--out", default=HERE / "batch1", type=Path)
    ap.add_argument("--n", default=10, type=int)
    ap.add_argument("--seed", default=0, type=int)
    a = ap.parse_args()
    X, Y = load_mnist(a.mnist)
    pool = {d: list(np.where(Y == d)[0]) for d in DIGITS}
    rng = random.Random(a.seed)
    answers = {"prompt": PROMPT, "system_prompt": SYSTEM_PROMPT,
               "images": {"canvas": CANVAS, "patch": PATCH, "shift_px": SHIFT, "output_px": OUT,
                          "note": "MNIST test digits, white on black; exact rotations/mirrors of the 28x28 patch about its "
                                  "centre, shifts of the patch on the 48x48 canvas (background-filled)"},
               "questions": {}}
    used = set()
    for task in ["R", "T", "RT", "M", "RM", "TM"]:
        letters = (list("ABCD") * a.n)[:a.n]
        rng.shuffle(letters)
        for i in range(a.n):
            qid = f"{task}{i:02d}"
            rule, cands = rules_and_candidates(task, i, rng)
            for _ in range(500):
                digits = rng.sample(DIGITS, 4)
                idx = [rng.choice(pool[d]) for d in digits]
                if any(j in used for j in idx):
                    continue
                demo = [(int(j), render(X[j]), render(X[j], **rule)) for j in idx[:3]]
                q = int(idx[3])
                cand_imgs = [render(X[q], **s) for _, s, _ in cands]
                if not distinct(cand_imgs) or not all(distinct([b, af]) for _, b, af in demo):
                    continue
                break
            else:
                raise RuntimeError(f"could not build {qid}")
            used.update(idx)
            # candidate order: correct at the balanced letter, the others shuffled
            others = [k for k, c in enumerate(cands) if not c[2]]
            rng.shuffle(others)
            order = others[:]
            order.insert("ABCD".index(letters[i]), next(k for k, c in enumerate(cands) if c[2]))
            d = a.out / qid / "images"
            d.mkdir(parents=True, exist_ok=True)
            files, rows = [], []
            for k, (j, b, af) in enumerate(demo, 1):
                for tag, im in (("before", b), ("after", af)):
                    to_image(im).save(d / f"demo{k}_{tag}.png")
                    files.append({"label": f"Example {k} - {tag.capitalize()}", "file": f"images/demo{k}_{tag}.png"})
                rows.append([(f"Example {k}: Before", to_image(b)), (f"Example {k}: After", to_image(af))])
            to_image(render(X[q])).save(d / "query.png")
            files.append({"label": "Query", "file": "images/query.png"})
            rows.append([("Query", to_image(render(X[q])))])
            cand_meta, crow = [], []
            for letter, k in zip("ABCD", order):
                kind, s, ok = cands[k]
                to_image(cand_imgs[k]).save(d / f"candidate_{letter}.png")
                files.append({"label": f"Candidate {letter}", "file": f"images/candidate_{letter}.png"})
                crow.append((f"Candidate {letter}", to_image(cand_imgs[k])))
                cand_meta.append({"letter": letter, "kind": kind, **s, "correct": ok})
            rows.append(crow)
            sheet = composite(rows, OUT)
            sheet.resize((sheet.width // 2, sheet.height // 2), Image.LANCZOS).save(a.out / qid / "composite.jpg", quality=85)
            (a.out / qid / "inputs.json").write_text(json.dumps({"prompt": PROMPT, "images_in_order": files}, indent=2))
            (a.out / qid / "inputs_system.json").write_text(json.dumps(
                {"system": SYSTEM_PROMPT, "prompt": PROMPT, "images_in_order": files}, indent=2))
            answers["questions"][qid] = {
                "task": {"R": "rotation", "T": "translation", "RT": "rotation+translation", "M": "mirror",
                         "RM": "rotation+mirror", "TM": "translation+mirror"}[task],
                "rule": rule, "demos": [{"mnist_index": j, "digit": int(Y[j])} for j, _, _ in demo],
                "query": {"mnist_index": q, "digit": int(Y[q])}, "candidates": cand_meta, "answer": letters[i]}
    (a.out / "answers.json").write_text(json.dumps(answers, indent=2))
    print(len(answers["questions"]), "questions ->", a.out)


if __name__ == "__main__":
    main()
