# MNIST in-context rigid-motion questions (batch 1: 60 questions, two prompt versions)

The Toybox question format (`../toybox_rotation_pilot`) with handwritten digits instead of photos: exact
transformations, no hands, no background, and no orientation error.

* **Images.** An MNIST test digit (white on black, 28×28) on a 48×48 black canvas, enlarged to 384×384.
* **Transformations.** All exact, applied to the digit's 28×28 patch:
  * rotation by 90°, 180° or 270° about the patch centre;
  * left-right or top-bottom mirror;
  * a 12-pixel shift on the canvas (25% of the canvas), with the uncovered area filled with black.
* **Digits.** Only 2, 3, 4, 5 and 7 are used. 0, 1 and 8 are near-symmetric, and a 180° turn makes 6 and 9 look like
  each other. The three examples and the query use four different digits.
* **Tasks.** R, T, RT, M, RM, TM, 10 questions each. The correct letter is balanced across A–D.
* **Composite tasks (RT, RM, TM).** The four candidates are a 2×2 set: each component value appears in exactly two
  candidates, so the answer cannot be picked as "the candidate that shares the most with the others" without
  reading the examples. The two variants alternate within a task; the exact candidate kinds are listed in
  `batch1/answers.json`.
* **Two prompt versions per question.**
  * `inputs.json`: exactly the Toybox prompt, with no system prompt.
  * `inputs_system.json`: the same plus a system prompt that describes the task format and asks for care, but names
    no transformation (see `SYSTEM_PROMPT` in `make_mnist_questions.py`).
* **Viewer.** `batch1/viewer.html` shows all 60 questions, with answers hidden.

```bash
python make_mnist_questions.py --mnist <dir with t10k-images-idx3-ubyte.gz, t10k-labels-idx1-ubyte.gz> --out batch1
python ../toybox_rotation_pilot/eval_batch.py --batch batch1 --model <model>             # no system prompt
python ../toybox_rotation_pilot/eval_batch.py --batch batch1 --model <model> --system    # with system prompt
```

MNIST test set: <https://storage.googleapis.com/cvdf-datasets/mnist/> (t10k files).
