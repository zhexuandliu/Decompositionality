# Toybox 3D rotations: name the 90° rotation (behavioural screen) — work in progress

Status: 360 questions built (30 toys × 6 rotations × 2 orders), axis/sign mapping confirmed. Not yet run on any
model: `notebooks/63_toybox3d_eval.ipynb` (OpenRouter) is ready. Hand-mask control not built yet (see below).

## Data layout found

* **Source.** Toybox (Wang et al., 2018) on Zenodo, one ~37 GB `tar.gz` per super-category:
  * vehicles: record 1290757;
  * animals: record 1289936.
* **Byte ranges.** Zenodo serves byte ranges but limits one connection to about 1 MB/s. A `.tar.gz` still has to be
  decompressed from the start, so `download.py` fetches consecutive 16 MB ranges over parallel connections (8
  connections: about 4.5 MB/s from a home connection) and decompresses them in order.
* **Member layout.** Members are `<super>/<cat>_<id>_pivothead/<cat>_<id>_pivothead_<action>.mp4`. The actions include:
  * `rxplus`, `rxminus`, `ryplus`, `ryminus`, `rzplus`, `rzminus`;
  * `hodgepodge`, and others. `members_<archive>.tsv`, written by the downloader, lists every member it read.
* **Order.** Members are in no particular order: the six videos of one object are spread across the archive.
* **Video format.** 1920×1080, about 30 fps, 18–23 s, about 30 MB each.
* **What the pilot has.** The pilot streamed only part of each archive. It kept 114 videos, in a scratch folder outside
  the repository:
  * 103 `ry` videos, 3 `rx` and 8 `rz`;
  * no object has all six.

## Axis convention (checked on the frames; confirmed)

| video | motion seen in the frames | letter |
|---|---|---|
| `rz+` / `rz-` | turntable about the vertical axis: the toy's front / back turns to the camera | B / A |
| `rx+` / `rx-` | tip about the horizontal axis: the top / the underside turns to the camera | C / D |
| `ry+` / `ry-` | in the picture plane, clockwise / counter-clockwise | E / F |

* **The Toybox names differ from the original spec.** `ry` is the picture-plane rotation and `rz` is the turntable,
  not the other way round.
* **The sign means "which end comes to the camera", not a fixed direction.** In the turntable videos the sign says
  which end of the toy comes to the camera. Every toy starts facing left except car_28, which faces right, so
  car_28's `rz+` shows A and its `rz-` shows B.
* **Labels come from the frames.** Every question is labelled with the letter its frames show, which
  `check_pairs.py` derives from the recorded poses.
* **One toy has mislabelled videos.** horse_23's two `ry` videos are turntable turns, so the toy is excluded.

## How the questions were built

1. `download.py` / notebook 62 kept the six rotation videos of 44 toys: cars, trucks, cats, ducks, giraffes and horses,
   none with rotational symmetry. They are stored on Drive at `decompositionality_results/toybox3d/videos/` and copied
   locally.
2. `sheets.py` made contact sheets of the first 7 s of each video, one frame every 0.25 s. Frames are picked by eye,
   one pair per video:
   * the start frame comes just before the first turn;
   * the end frame is about 90° later.
   * The picks record the poses: where the front points, which side faces the camera, and the in-plane sense.
3. `check_pairs.py` derived the letter of each pair from those poses and built `check/mapping.html` and
   `check/all_pairs.html`. The thumbnails in `check/img` are for checking only.
4. Toys kept: 30 of 44.
   * Excluded: every toy with a low-confidence pick (hands hiding the toy, the toy leaving the frame), and horse_23.
   * The `pick_confidence` and `pick_notes` of each question are in `questions.json`.
5. `make_questions.py` wrote one question per pair in each order. Swapping the images turns A↔B, C↔D and E↔F, so every
   letter is correct 60 times.
   * **Images.** Each image is the full recorded frame resized to 1024×576. Object-centred crops as in the pilot were
     tried, but the pilot's colour-based toy locator often picks sleeves, bracelets or parts of the toy in these frames:
     84 of 180 pairs were badly centred. No answer option involves translation, so the full frame is used.
   * **Prompt.** The prompt is the one in the spec, unchanged. There is no system prompt.

## Prompt v2 (`prompt_v2/`)

The same 360 questions, with the same images and answers, but a clearer prompt:
1. The three axes and the six 90° rotations come first.
2. Then: "Look at the two images below and choose the rotation that turns Image 1 into Image 2."
3. Then the two images.
4. Then: "Answer with exactly one letter (A, B, C, D, E or F) and nothing else."

The exact text is in `make_questions.py` (`PROMPT_V2_HEAD`, `PROMPT_V2_TAIL`) and in `prompt_v2/viewer.html`.
To build it, run `python make_questions.py --videos <dir> --prompt v2`. To run it, add `eval_3d.py --batch prompt_v2`
(see notebook 65).

The prompt was changed because of the results with v1 on the 40-question subset (notebook 64), for Qwen 3.8 27B:

| setting | accuracy | invalid replies |
|---|---|---|
| reasoning off | 0.225 | 18 of 40 |
| reasoning on | 0.525 | 12 of 40 |

With reasoning on, the errors were all direction errors within the right axis, mostly on the picture-plane questions.

## Prompts v3 and v4 (`prompt_v3/`, `prompt_v4/`)

The goal is better answers with reasoning off.
* **v3:** a system prompt (expert in 3D spatial reasoning; reply with a single letter) and shorter options.
* **v4:** v3 plus hints on how to tell the six apart:
  * picture plane: the same side still faces the camera;
  * turntable: the toy stays upright and a different side faces the camera;
  * tip: you now see the top or the underside.

The texts are in `make_questions.py`. Both are run in notebook 66.

The prompt v2 results of notebook 65 are in `prompt_v2/results/`, for Qwen 3.8 27B on the 40-question subset:

| setting | accuracy | invalid replies | notes |
|---|---|---|---|
| reasoning on | 0.925 | 0 | |
| reasoning off | 0.300 | 0 | mostly "A" |

With reasoning off, the letter scores were returned for 27 of the 40 questions. After removing each letter's mean
score, accuracy is 0.556, the axis is right 0.889 of the time, and the direction 0.593.

## Prompts v5 and v6 (`prompt_v5/`, `prompt_v6/`)

Results of notebook 66 (reasoning off, 40 questions): v3 0.425, v4 0.425. The model gets the axis but answers a fixed
direction per axis (A for turntable, F for picture plane, C for tip); swap consistency 0.05-0.10. v4 letter scores
without the letter bias: accuracy 0.68, axis 0.96, direction 0.68 (25 questions).

* **v5:** v4 + "Work in two steps: first decide the axis (picture plane, turntable or tip), then decide the direction
  within that axis." Still a one-letter answer.
* **v6:** the same user text, but the answer is `<axis>, <letter>` (for example `tip, D`), so the axis word is
  generated before the letter. `eval_3d.py` parses both forms, reads the letter scores at the letter, and reports the
  stated-axis accuracy. Run in notebook 67.

## Prompt v7 (`prompt_v7/`)

Results of notebook 67, reasoning off, 40 questions:

| prompt | accuracy | swap consistency | other |
|---|---|---|---|
| v5 | 0.525 | 0.20 | letter scores without the letter bias: accuracy 0.67, axis 0.92, direction 0.71 |
| v6 | 0.425 | | 12 invalid replies: the model started explaining |

The hints of v4 and v5 describe the change from the upright start pose, so they do not apply to the swapped
questions, where Image 1 is the rotated pose. Without hints, v2 already scores 0.40 on the original order and 0.20 on
the swapped order.

v7 states every option as "what faced X in Image 1 faces Y in Image 2", which holds in both orders. Its axis hints are
symmetric. The report now gives accuracy by image order. Notebook 69 runs v5 and v7.

## Prompt v8 (`prompt_v8/`): Image 1 always upright

There are no swapped questions: Image 1 is always the start pose, with the toy upright. That makes 180 questions,
each letter 30 times. The options are described from that pose:
* turntable: still upright, the part on the right / left now faces the camera;
* tip: the top / the underside now faces the camera;
* picture plane: the top now points right / left.

`make_questions.py --prompt v8` builds it. `subset_orig42.json` has 42 of these questions: 7 per letter, 30 toys,
including the 20 original-order questions of `subset40.json`. Notebook 70 runs them.

The report shows the split by image order only when swapped questions are present, and swap consistency only when
swapped pairs are present.

## Prompt v9 (`prompt_v9/`): 7 clear vehicles

**v8 results** (notebook 70, 42 questions from 30 toys), accuracy 0.571:

| rotation | accuracy |
|---|---|
| picture plane | 0.71 |
| tip | 0.64 |
| turntable | 0.36 |

On the turntable questions, B was answered A 6 times out of 7. The toys that failed mostly drew a turntable B
question. A few images are poor: small toys, hands covering the toy, the toy cut off.

**v9** keeps only the 7 toys whose six pairs are all clear, checked by eye: car_07, car_12, car_15, car_22, truck_10,
truck_14 and truck_23. Each starts upright with its front on the left, which gives 42 questions, 7 per letter
(`subset_easy42.json`; the same qids exist in `prompt_v8/`).

The options are written for these vehicles:
* turntable: the back (A) / front (B) now faces the camera;
* tip: roof / underside;
* picture plane: the front points up and the roof right (E), or the front down and the roof left (F).

These descriptions were checked against the recorded poses of all 42 pairs. Notebook 71 runs v8 and v9 on these 42
questions.

## Prompt v10 (`prompt_v10/`, `prompt_v10_img2only/`): both orders, movement-only options

**v9 results** (notebook 71, reasoning off, 42 questions): 0.810, against 0.595 for v8 on the same questions. By
rotation: turntable 0.93, tip 0.93, picture plane 0.57 (F answered E 5 times out of 7).

**The shortcut.** In v8 and v9 Image 1 is always the upright start pose. The answer can then be read off Image 2
alone, and the v9 options describe what Image 2 looks like.

**What v10 changes.**
* It uses the same 7 vehicles, in both image orders: 84 questions.
* The system prompt is detailed. It defines the three axes and says to ignore the hands and the toy's position.
* The options say only how the toy moves, for example "what faced the camera swings to the left" or "clockwise".

**Control.** `prompt_v10_img2only/` holds the same 84 questions with Image 1 replaced by a grey image
(`images/blank_grey.jpg`).

**Notebook 72** runs Qwen 3.8 27B and GPT-6.2 Astra without thinking. For OpenAI models, `eval_3d.py` turns thinking
off with reasoning effort "none". The report gives the mean number of reasoning tokens.

## Easier formats (`format_mc4/`, `format_tf/`): the rotation is given

Results of notebook 72, prompt v10, reasoning off, 84 questions.

Qwen 3.8 27B:

| setting | accuracy | axis right | swap consistency |
|---|---|---|---|
| both images | 0.464 | 0.83 | 0.07 |
| grey Image 1 | 0.262 | about 0.4 | |

* **The axis comes from comparing the two images.** With a grey Image 1 the axis is close to chance.
* **The direction is guessed.** There is one default answer per axis: A, D and F.

GPT-6.2 Astra was not run: OpenRouter rejects calls with thinking turned off ("Reasoning is mandatory"). GPT-6
Astra and GPT-6.2 Sol work the same way, and their least thinking is effort "low". GPT-6 Luna accepts "none".
`eval_3d.py --reasoning low` sends effort "low".

`make_formats.py` builds two formats on the 7 vehicles, 40 questions each. The rotation is stated in words, as in
v10.

* **mc4 (pick the image).**
  * Image 0 shows the toy upright; the question states a rotation and asks which of Images A–D is the result.
  * The candidates are the correct result, the same axis turned the opposite way, and two other axes.
  * Image 0 is the start frame of a video none of the candidates come from.
  * Each position is correct 10 times.
* **tf (true / false).**
  * Two images and a stated rotation.
  * 20 claims are true. Of the 20 false ones, 10 give the opposite direction and 10 another axis.
  * Half of each have Image 1 upright, half swapped.

The questions carry `"format"` in `questions.json`. `eval_3d.py` parses the answers (A–D, or True / False), reads the
token scores for those labels, and writes a format-specific report:
* mc4: which kind of candidate was chosen;
* tf: accuracy by kind and image order, the rate of "True", and the AUC of P(True).

Notebook 73 runs both.

## Files

| file | what |
|---|---|
| `questions.json` | per question: toy, category, video, frame indices, axis, sign, swapped, correct letter, pick notes. Never sent to a model |
| `inputs/<qid>.json`, `images/` | the exact message parts and images |
| `viewer.html` | every question with the prompt; answers hidden |
| `eval_3d.py` | one OpenRouter call per question (resumable); `--report` writes `results/<model>.csv` and `report.md` |
| `download.py`, `sheets.py`, `check_pairs.py`, `make_questions.py`, `trace.py` | pipeline (trace.py: per-video box traces, tried for automatic frame picking and not used) |
| `../../notebooks/62_toybox3d_download.ipynb`, `63_toybox3d_eval.ipynb` | Colab: download; evaluation |

## Not done yet

* **Hand-mask control.** It needs a reliable box around the toy in every frame. The pilot's locator is not reliable
  here. Two options:
  * a segmentation model in Colab;
  * boxes drawn by hand.
* **Local Qwen3.8-27B with logits, and hidden states.** Not requested for now. The OpenRouter runs save the top-10
  letter logprobs when the provider returns them.
