"""Generate notebooks/73_toybox3d_formats_mc4_tf.ipynb: the two easier formats (pick the image among four; true or
false), 40 questions each on the 7 clear vehicles, Qwen 3.8 27B without thinking (other models optional)."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_toybox3d_eval_notebook import PULL3  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "73_toybox3d_formats_mc4_tf.ipynb"

INTRO = """# Toybox 3D rotations — easier formats: pick the image (4 choices) and true / false

The six-way question is hard without thinking: Qwen finds the axis but guesses the direction. Here the rotation is
**given**, and the model only checks it. Both formats use the 7 clear vehicles, with 40 questions each
(`experiments/toybox_rotation_3d/make_formats.py`):

* **`format_mc4/` — pick the image.**
  * The question shows Image 0 (the toy upright), states a rotation ("a 90° turn about the vertical axis (like a
    turntable), in which what faced the camera swings to the left"), and asks which of Images A–D shows the toy
    after it.
  * The candidates are the correct result, the same axis turned the opposite way, and two rotations about other
    axes.
  * Image 0 comes from a different video than every candidate, so hands and position give nothing away.
  * Each position is correct 10 times. Chance is 0.25.
* **`format_tf/` — true or false.**
  * The question shows Image 1 and Image 2 and states a rotation, then asks whether the claim is true.
  * 20 claims are true. Of the 20 false ones, 10 give the opposite direction and 10 another axis.
  * Half have Image 1 upright, half swapped. Chance is 0.5.

The reports show:
* **mc4:** which candidate kind was chosen;
* **tf:** accuracy for true claims, opposite-direction claims and other-axis claims, and how often the model says
  True.

**Model.** Qwen 3.8 27B, reasoning off. To add GPT, add to `RUNS` in cell 4:
* `("openai/gpt-6-luna", "off")` — no thinking, cheap;
* `("openai/gpt-6.2-astra", "low")` — Astra cannot turn thinking off; "low" is its least.

Cell 5 is a pilot (2 questions per run) with the projected cost; Qwen alone costs about $0.02. Cell 6 runs the rest;
cell 7 gives the reports and a zip.

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

SETUP = r'''# --- 4. Runs ------------------------------------------------------------------------------------------------------------
import json
if IN_COLAB and not os.environ.get("OPENROUTER_API_KEY"):
    from google.colab import userdata
    os.environ["OPENROUTER_API_KEY"] = userdata.get("OPENROUTER_API_KEY")      # never printed
EVAL = str(T3 / "eval_3d.py")
RUNS = [("qwen/qwen3.8-27b", "off")]
# RUNS.append(("openai/gpt-6-luna", "off"))       # GPT without thinking (cheap)
# RUNS.append(("openai/gpt-6.2-astra", "low"))    # Astra: thinking cannot be turned off; "low" is the least
BATCHES = ["format_mc4", "format_tf"]
N = 40
BUDGET = 3.0                # US$

def results(model, rs, batch):
    p = T3 / batch / "results" / f"responses_{model.replace('/', '_')}_{rs}.jsonl"
    return [json.loads(l) for l in p.open()] if p.exists() else []

def call(model, rs, batch, limit=None):
    cmd = [sys.executable, EVAL, "--model", model, "--reasoning", rs, "--workers", "8", "--batch", batch]
    r = subprocess.run(cmd + (["--limit", str(limit)] if limit else []), capture_output=True, text=True)
    print(f"== {model} ({rs}) / {batch}: {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ''}")
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:])

for b in BATCHES:
    q = json.loads((T3 / b / "questions.json").read_text())["questions"][0]
    m = json.loads((T3 / b / "inputs" / f"{q['qid']}.json").read_text())
    print(f"########## {b}\nSYSTEM:\n{m['system']}\n\nUSER:")
    for c in m["content"]:
        print(c["text"] if c["type"] == "text" else f"[image {c['file']}]")
    print()
'''

PILOT = r'''# --- 5. Pilot: 2 questions per run, projected cost -------------------------------------------------------------------
total = 0.0
for model, rs in RUNS:
    for b in BATCHES:
        call(model, rs, b, limit=2)
        ok = [r for r in results(model, rs, b) if r.get("error") is None]
        errs = [r.get("error") for r in results(model, rs, b) if r.get("error")]
        per_q = sum((r.get("usage") or {}).get("cost") or 0 for r in ok) / max(len(ok), 1)
        rt = [((r.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for r in ok]
        print(f"   replies {[r.get('raw_response') for r in ok][:4]}  reasoning tokens {rt}  ~${per_q:.4f}/question"
              + (f"  ERRORS: {errs[:1]}" if errs else ""))
        total += per_q * N
print(f"\nProjected cost of all calls: ${total:.2f} (budget ${BUDGET:.2f})")
'''

FULL = r'''# --- 6. All questions (resumable) ---------------------------------------------------------------------------------------
assert total <= BUDGET, f"projected ${total:.2f} is over the budget; raise BUDGET to go on"
for model, rs in RUNS:
    for b in BATCHES:
        call(model, rs, b)
'''

REPORT = r'''# --- 7. Reports and download ---------------------------------------------------------------------------------------------
for b in BATCHES:
    r = subprocess.run([sys.executable, EVAL, "--report", "--batch", b], capture_output=True, text=True)
    print(r.stdout[:9000]); print(r.stderr[-1500:])
if IN_COLAB:
    import shutil
    from google.colab import files
    out = "/content/toybox3d_formats"
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    for b in BATCHES:
        shutil.copytree(T3 / b / "results", f"{out}/{b}")
        shutil.copy(T3 / b / "report.md", f"{out}/{b}/report.md")
    shutil.make_archive(out, "zip", out)
    files.download(out + ".zip")
'''


def build() -> Path:
    p = ROOT / "notebooks" / NAME
    if p.exists() and any(c.get("outputs") for c in nbf.read(p, as_version=4).cells if c.cell_type == "code"):
        raise SystemExit(f"{p.name} contains saved outputs; refusing to overwrite it")
    nb = nbf.v4.new_notebook()
    nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python",
                                                              "name": "python3"}, "language_info": {"name": "python"}}
    nb.cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(BOOTSTRAP), nbf.v4.new_code_cell(PULL3),
                nbf.v4.new_code_cell(SETUP), nbf.v4.new_code_cell(PILOT), nbf.v4.new_code_cell(FULL),
                nbf.v4.new_code_cell(REPORT)]
    nbf.validate(nb)
    nbf.write(nb, p)
    return p


if __name__ == "__main__":
    print(build())
