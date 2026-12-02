"""Single operations with the rule given in words, True/False: 10 digits x 4 instructions x {True, False} = 80 questions.

Usage:  python make_single_questions.py --mnist <dir with t10k-*-ubyte.gz> [--out single1]
        python make_single_questions.py --mnist <dir> --question-first --out single1_qfirst

Each question: a fixed preamble, one instruction (I, T, R or M), Image 1 (Before), Image 2 (After), then
"True or False?". The instructions play the roles of the grid model's identity / A / B / C:

  I  identity       "Leave the digit exactly as it is now."
  T  move right     "Move the digit right by a quarter width."
  R  rotate 90 cw   "Rotate the digit 90 degrees clockwise."
  M  mirror l-r     "Mirror the digit horizontally (left to right)."

Every Before digit is asked with all four instructions, once with the true After and once with a false one, so the
Before-image hidden states exist under I, T, R and M for the same image. In a decoder-only model the Before tokens
come after the instruction and before the After image, so they depend only on (instruction, Before), not on the
After image or the label.

False Afters (cycled over the 10 digits, with different offsets per instruction):
  I: T(B), R(B) or M(B)
  T: unchanged, move left, or move up/down
  R: unchanged, 90 counter-clockwise, or 180
  M: unchanged, mirror top-bottom, or rotate 180
"Unchanged" is then the After of 10 true (I) and 10 false questions.

Design details for analysis:
* The four instruction sentences have the same token count under the Qwen3-VL and Gemma 3 tokenizers, so the Before
  image starts at the same token position in every question (Mistral Small 3.2 splits "90" and has R one token
  longer; check other tokenizers).
* Images are 448x448: with 28-px vision tokens (14-px patches merged 2x2) a 16x16 token grid on which every
  operation is an exact token permutation (rotation centre on a token corner; the move is 4 tokens).
* Digits 4, 7 (4 each) and 2 (2): 0, 1, 8 are near-symmetric; 3 looks like itself mirrored top-bottom; 6 and 9 swap
  under 180; 5 (like an S) looks like itself turned 180, so its clockwise and counter-clockwise turns look alike.
  Each chosen sample differs clearly from all 8 of its rotations and mirrors, is not flat or tiny, and was checked
  by eye (MNIST_INDICES).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mnist_icl"))
from make_mnist_questions import load_mnist, render  # noqa: E402  (same rendering as the ICL batch)

OUT = 448
# The 10 Before digits (MNIST test indices), chosen by eye among samples passing the checks below: clear, typical
# shapes; 2s with a loop (a Z-shaped 2 looks like itself turned 180, so its two mirrors look alike).
MNIST_INDICES = [3025, 3936, 7364, 3017, 5412, 892, 6867, 4487, 9922, 8190]   # digits 4 7 2 4 7 2 4 7 4 7
MIN_D4_DIFF = 0.7          # ink XOR / ink between any two of the 8 rotations/mirrors of the chosen sample
MIN_HEIGHT, MIN_WIDTH = 16, 10   # ink bounding box (px of the 28x28 patch): no flat or tiny digits
PREAMBLE = ("You will be given a transformation and two images of a handwritten digit on a black background. "
            "Rotations and mirrors are about the digit's own centre; a move shifts the digit by a quarter of the image "
            "width.")
SYSTEM_PROMPT = ("You are a careful visual reasoning assistant. Each task gives a transformation in words and two images "
                 "of a handwritten digit. Compare the two images closely and decide whether the second image is exactly "
                 "the first image after the stated transformation. Answer with exactly one word: True or False.")
ASK = "Is Image 2 exactly Image 1 after this transformation?"
ANSWER_FORMAT = "Answer with exactly one word: True or False."
QUESTION = f"{ASK} {ANSWER_FORMAT}"
INSTR = {"I": "Leave the digit exactly as it is now.",
         "T": "Move the digit right by a quarter width.",
         "R": "Rotate the digit 90 degrees clockwise.",
         "M": "Mirror the digit horizontally (left to right)."}
# After images by name -> render() arguments (rot: degrees counter-clockwise)
AFTERS = {"unchanged": {}, "move_right": {"move": "right"}, "move_left": {"move": "left"}, "move_up": {"move": "up"},
          "move_down": {"move": "down"}, "rot_cw": {"rot": 270}, "rot_ccw": {"rot": 90}, "rot_180": {"rot": 180},
          "mirror_lr": {"mirror": "h"}, "mirror_tb": {"mirror": "v"}}
TRUE_AFTER = {"I": "unchanged", "T": "move_right", "R": "rot_cw", "M": "mirror_lr"}


def false_after(op, i):
    if op == "I":
        return ["move_right", "rot_cw", "mirror_lr"][i % 3]
    if op == "T":
        return ["unchanged", "move_left", ["move_up", "move_down"][(i // 3) % 2]][i % 3]
    if op == "R":
        return ["unchanged", "rot_ccw", "rot_180"][(i + 1) % 3]
    if op == "M":
        return ["unchanged", "mirror_tb", "rot_180"][(i + 2) % 3]
    raise ValueError(op)


def d4_min_diff(patch):
    ims = []
    for k in range(4):
        r = np.rot90(patch, k)
        ims += [r > 64, r[:, ::-1] > 64]
    ink = max(ims[0].sum(), 1)
    return min((ims[a] != ims[b]).sum() / ink for a in range(8) for b in range(a + 1, 8))


def to_image(a):
    return Image.fromarray(a).convert("RGB").resize((OUT, OUT), Image.BILINEAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mnist", required=True, type=Path)
    ap.add_argument("--out", default=HERE / "single1", type=Path)
    ap.add_argument("--question-first", action="store_true",
                    help="ask the question before the images (only the answer format stays after them); "
                         "conventionally written to single1_qfirst")
    a = ap.parse_args()
    X, Y = load_mnist(a.mnist)
    (a.out / "system_prompt.txt").parent.mkdir(parents=True, exist_ok=True)
    (a.out / "system_prompt.txt").write_text(SYSTEM_PROMPT + "\n")    # sent only with eval_tf.py --system
    answers = {"preamble": PREAMBLE, "question": QUESTION, "question_first": a.question_first, "system_prompt": SYSTEM_PROMPT, "instructions": INSTR, "image_px": OUT,
               "afters": AFTERS, "digits": {}, "questions": {}}
    for i, j in enumerate(MNIST_INDICES):
        digit = int(Y[j])
        ys, xs = np.nonzero(X[j] > 64)
        assert digit in (2, 4, 7) and ys.ptp() + 1 >= MIN_HEIGHT and xs.ptp() + 1 >= MIN_WIDTH, j
        assert d4_min_diff(X[j]) >= MIN_D4_DIFF, j
        did = f"D{i:02d}"
        d = a.out / did / "images"
        d.mkdir(parents=True, exist_ok=True)
        to_image(render(X[j])).save(d / "before.png")
        used = set()
        for op in INSTR:
            for label, after in ((True, TRUE_AFTER[op]), (False, false_after(op, i))):
                if after not in used:
                    to_image(render(X[j], **AFTERS[after])).save(d / f"after_{after}.png")
                    used.add(after)
                ask = f"\n{ASK}" if a.question_first else ""
                content = [{"type": "text", "text": f"{PREAMBLE}\nTransformation: {INSTR[op]}{ask}\nImage 1:"},
                           {"type": "image", "file": "images/before.png"},
                           {"type": "text", "text": "Image 2:"},
                           {"type": "image", "file": f"images/after_{after}.png"},
                           {"type": "text", "text": ANSWER_FORMAT if a.question_first else QUESTION}]
                tf = "true" if label else "false"
                (a.out / did / f"inputs_{op}_{tf}.json").write_text(json.dumps({"content": content}, indent=2))
                answers["questions"][f"{did}_{op}_{tf}"] = {"digit_id": did, "instruction": op, "after": after,
                                                             "answer": label}
        answers["digits"][did] = {"mnist_index": j, "digit": digit, "d4_min_diff": round(d4_min_diff(X[j]), 3)}
    (a.out / "answers.json").write_text(json.dumps(answers, indent=2))
    write_viewer(a.out, answers)
    print(len(answers["questions"]), "questions ->", a.out)


def write_viewer(out: Path, ans):
    rows = []
    for did, info in ans["digits"].items():
        cells = [f"<td><b>{did}</b><br>digit {info['digit']}<br><img src='{did}/images/before.png'><br>Before</td>"]
        for op in ans["instructions"]:
            for tf in ("true", "false"):
                q = ans["questions"][f"{did}_{op}_{tf}"]
                cells.append(f"<td><img src='{did}/images/after_{q['after']}.png'><br>{op} · "
                             f"<span class='{tf}'>{tf}</span><br><small>{q['after']}</small></td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    head = "".join(f"<th colspan=2>{op}: {t}</th>" for op, t in ans["instructions"].items())
    (out / "viewer.html").write_text(
        "<!DOCTYPE html><meta charset='utf-8'><title>MNIST single operations, True/False</title><style>"
        "body{font-family:sans-serif}img{width:96px;border:1px solid #888}td,th{padding:4px;font-size:12px;"
        "text-align:center;vertical-align:top}.true{color:#080;font-weight:bold}.false{color:#b00;font-weight:bold}"
        "</style><h2>Single operations, True/False: 10 digits x 4 instructions x 2</h2>"
        f"<p>{ans['preamble']}</p><table><tr><th>Before</th>{head}</tr>" + "".join(rows) + "</table>")


if __name__ == "__main__":
    main()
