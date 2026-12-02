# MNIST rigid motions, rule given in words: True/False

Purpose: find a small open-weight vision model that does this task well (ideally in one forward pass), so its
hidden states can be analysed as in the grid model (identity baseline, Δ_o(p) = h_o(p) − h_0(p) on the Before
image's tokens, a low-dimensional position code, operations as small matrices).

## `single1`: single operations (80 questions)

One user message per question; only the instruction sentence and the After image change:

```
You will be given a transformation and two images of a handwritten digit on a black background. Rotations and
mirrors are about the digit's own centre; a move shifts the digit by a quarter of the image width.
Transformation: <instruction>
Image 1:
[before.png]
Image 2:
[after_<kind>.png]
Is Image 2 exactly Image 1 after this transformation? Answer with exactly one word: True or False.
```

| | role in the grid model | instruction |
|---|---|---|
| I | identity | Leave the digit exactly as it is now. |
| T | A (shift) | Move the digit right by a quarter width. |
| R | B (rotate 90° clockwise) | Rotate the digit 90 degrees clockwise. |
| M | C (mirror left-right) | Mirror the digit horizontally (left to right). |

**10 digits × 4 instructions × {True, False}.** Every Before digit is asked with all four instructions, so its
hidden states exist under I, T, R and M. The instruction comes before the images, so in a decoder-only model the
Before tokens see the instruction but not the After image or the label.

| instruction | True After | False After (cycled over the digits) |
|---|---|---|
| I | unchanged | moved right / turned clockwise / mirrored left-right |
| T | moved right | unchanged / moved left / moved up or down |
| R | turned clockwise | unchanged / turned counter-clockwise / turned 180° |
| M | mirrored left-right | unchanged / mirrored top-bottom / turned 180° |

40 True, 40 False. The unchanged After is the answer to 10 True and 10 False questions.

**Controls for analysis.**
* The four instruction sentences have the same token count under the Qwen3-VL and Gemma 3 tokenizers, so the
  Before image starts at the same token position in every question. Mistral Small 3.2 splits "90", so R is one
  token longer there. Check any other tokenizer.
* Images are 448×448. With 28-px vision tokens (14-px patches merged 2×2, as in Qwen-VL) that is a 16×16 token grid
  on which every operation is an exact token permutation: the rotation and mirror centre is a token corner and the
  move is 4 tokens. Check the patch size of other vision encoders.

**Digits.** Same rendering as `../mnist_icl` (28×28 MNIST test digit on a 48×48 black canvas, exact operations).
Only 4, 7 and 2: 0, 1, 8 are near-symmetric; 3 looks like itself mirrored top-bottom; 6 and 9 swap under 180°; 5 and
Z-shaped 2s look like themselves turned 180°, so their clockwise and counter-clockwise 90° turns look alike. The 10 samples were chosen by
eye (`MNIST_INDICES` in the script) among samples that differ clearly from all their rotations and mirrors and are
not flat or tiny.

## Files and commands

* `single1/D??/images/before.png`, `after_<kind>.png`; `single1/D??/inputs_<I|T|R|M>_<true|false>.json` (the exact
  message); `single1/answers.json` (read only when scoring); `single1/viewer.html` (all 80 questions).
* `single1/system_prompt.txt`: an optional system prompt (describes the task, names no transformation), sent only
  with `eval_tf.py --system`.
* `single1/model_outputs/`: responses and scores. Notebook 58 runs Qwen 3.8 27B, Muse Glimmer 30B and Gemma 4 31B
  with default settings; notebook 59 runs Qwen 3.8 27B with reasoning off, without and with the system prompt.
* `single1_qfirst/`: the same 80 questions with the question before the images ("… Transformation: <rule>
  / Is Image 2 exactly Image 1 after this transformation? / Image 1 / Image 2 / Answer with exactly one word: True or
  False."); same images. Notebook 60 compares it with `single1` (Qwen 3.8 27B, reasoning off). Notebook 61 runs it with Qwen 3.8 27B, Gemma 4 31B and
  Nemotron 3.5 Super VL (reasoning on and off), Muse Glimmer 30B and Mistral Medium 3.5 (default settings).

```bash
python make_single_questions.py --mnist <dir with t10k-images-idx3-ubyte.gz, t10k-labels-idx1-ubyte.gz>
python make_single_questions.py --mnist <same dir> --question-first --out single1_qfirst
OPENROUTER_API_KEY=... python eval_tf.py --batch single1 --model qwen/qwen3.8-27b                  # provider defaults
OPENROUTER_API_KEY=... python eval_tf.py --batch single1 --model qwen/qwen3.8-27b --reasoning off [--system]  # reasoning off, temperature 0
```
