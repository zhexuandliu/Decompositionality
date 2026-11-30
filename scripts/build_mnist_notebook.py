"""Generate notebooks/57_mnist_icl_batch1.ipynb: MNIST rigid-motion questions, several models, with and without a
system prompt."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_toybox_batch_notebook import PULL  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "57_mnist_icl_batch1.ipynb"

INTRO = """# MNIST rigid-motion questions — several models, with and without a system prompt

The Toybox question format with handwritten digits: exact rotations, mirrors and shifts on a plain black background.

* **Tasks.** R, T, RT, M, RM, TM, 10 each (60 questions).
* **Composite candidates.** 2×2 sets, so the answer cannot be found without reading the examples.
* **Prompt versions.** Each question is sent twice: exactly the Toybox prompt (no system prompt), and the same with a
  system prompt that describes the task but names no transformation.
* **Location.** The questions are in the repository (`experiments/mnist_icl/batch1/`; `viewer.html` shows them).
  Answers are in `batch1/answers.json` and are only read when scoring.

**Steps.**
1. Cell 5 runs a pilot (1 question per model and prompt version) and prints the projected cost of the full run.
2. Cell 6 runs everything (resumable).
3. Cell 7 prints accuracy by task, model and prompt, and downloads the results.

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

PULL_MNIST = PULL.replace('assert (PILOT / "batch1" / "answers.json").exists(), "batch files missing: pull failed?"\nprint("batch folder:", PILOT / "batch1")',
                          'assert (PILOT / "batch1" / "answers.json").exists()\nMNIST = REPO_DIR / "experiments" / "mnist_icl"\nBATCH = MNIST / "batch1"\nassert (BATCH / "answers.json").exists(), "MNIST batch missing: pull failed?"\nprint("batch folder:", BATCH)')

SHOW = r'''# --- 4. Example questions (composites are for viewing only; the model receives the 11 images separately) -----------
from IPython.display import Image as _Img, display
import json
for qid in ["R00", "T00", "RT00", "M00", "RM00", "TM00"]:
    print(qid); display(_Img(filename=str(BATCH / qid / "composite.jpg"), width=600))
print("SYSTEM PROMPT:", json.loads((BATCH / "R00" / "inputs_system.json").read_text())["system"])
print("INSTRUCTION:", json.loads((BATCH / "R00" / "inputs.json").read_text())["prompt"])
'''

CALL = r'''# --- 5. Pilot: 1 question per model and prompt version, then the projected cost --------------------------------------
if IN_COLAB and not os.environ.get("OPENROUTER_API_KEY"):
    from google.colab import userdata
    os.environ["OPENROUTER_API_KEY"] = userdata.get("OPENROUTER_API_KEY")      # never printed
# model -> output-token cap (None = provider default). Long-reasoning models get a large cap to avoid truncation.
MODELS = {
    "openai/gpt-6-luna": None,
    "meta/muse-glimmer-30b": 48000,
    "google/gemma-4-31b-it": None,
    # "meta-llama/llama-4-maverick": None,   # dropped: no valid answers in the first run
    "qwen/qwen3-vl-235b-a22b-instruct": None,
    "qwen/qwen3.6-27b": 48000,            # newer Qwen; may reason at length, so a large output cap
    # "openai/gpt-6.2-astra": 48000,      # about $5 for both prompt versions; uncomment to include
}
PROMPTS = {"no_system": [], "system": ["--system"]}
EVAL = str(REPO_DIR / "experiments" / "toybox_rotation_pilot" / "eval_batch.py")
def run(model, prompt, limit=None):
    cmd = [sys.executable, EVAL, "--batch", str(BATCH), "--model", model, "--workers", "8"] + PROMPTS[prompt]
    cmd += ["--max-tokens", str(MODELS[model])] if MODELS[model] else []
    cmd += ["--limit", str(limit)] if limit else []
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f"===== {model} / {prompt}"); print(r.stdout[-1500:]); print(r.stderr[-1500:])
def resp_file(model, prompt):
    return BATCH / f"responses_{model.replace('/', '_')}{'_system' if prompt == 'system' else ''}.jsonl"
for m in MODELS:
    for p in PROMPTS:
        run(m, p, limit=1)
total = 0.0
for m in MODELS:
    for p in PROMPTS:
        f = resp_file(m, p)
        recs = [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
        ok = [r for r in recs if r.get("error") is None and r.get("usage")]
        if not ok:
            print(f"{m} / {p}: no successful call", [r.get("error") for r in recs][-1:]); continue
        c = sum((r["usage"].get("cost") or 0) for r in ok) / len(ok); total += 60 * c
        print(f"{m:38s} {p:9s} answer={ok[-1]['raw_response']!r:6} completion={ok[-1]['usage']['completion_tokens']:6d}"
              f"  cost/question=${c:.4f}  projected 60: ${60 * c:.2f}")
print(f"\\nprojected total for all models and both prompts: ${total:.2f}")
'''

FULL = r'''# --- 6. Full run (resumable: finished questions are skipped) -----------------------------------------------------
for m in MODELS:
    for p in PROMPTS:
        run(m, p)
'''

REPORT = r'''# --- 7. Results and download -------------------------------------------------------------------------------------
import pandas as pd, shutil, glob
sys.path.insert(0, str(REPO_DIR / "experiments" / "toybox_rotation_pilot"))
from eval_batch import score
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
frames = []
for m in MODELS:
    for p in PROMPTS:
        f = resp_file(m, p)
        if not f.exists():
            print(f"{m} / {p}: not run"); continue
        recs = [json.loads(l) for l in f.read_text().splitlines()]
        errs = [r.get("error") for r in recs if r.get("error")]
        try:
            d = score(BATCH, f, "inputs_system.json" if p == "system" else "inputs.json")
        except KeyError:                    # older eval_batch.py: no valid answers at all
            d = pd.DataFrame()
        print(f"{m} / {p}: {len(d)} scored answers, {len(errs)} failed calls" + (f" — e.g. {str(errs[-1])[:200]}" if errs else ""))
        if len(d):
            d["model"], d["prompt"] = m, p
            frames.append(d)
df = pd.concat(frames, ignore_index=True)
df["task"] = df.qid.str.rstrip("0123456789")
order = ["R", "T", "RT", "M", "RM", "TM"]
print("Accuracy (10 questions per cell):")
display(df.pivot_table(index="task", columns=["model", "prompt"], values="correct").reindex(order).round(1))
print("\\nOverall:"); display(df.pivot_table(index="model", columns="prompt", values="correct").round(2))
print("\\nWhat was chosen when wrong:")
display(df[~df.correct].groupby(["model", "prompt", "task", "chosen_kind"]).size().rename("n").reset_index())
print("\\nInvalid answers:", df.groupby(["model", "prompt"]).choice.apply(lambda s: int(s.isna().sum())).to_dict())
print("cost ($):", df.groupby("model").cost.sum().round(3).to_dict())
if IN_COLAB:
    from google.colab import files
    out = "/content/mnist_batch1_results"
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    for f in list(BATCH.glob("responses_*.jsonl")) + list(BATCH.glob("scores_*.csv")):
        shutil.copy(f, out)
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
    nb.cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(BOOTSTRAP), nbf.v4.new_code_cell(PULL_MNIST),
                nbf.v4.new_code_cell(SHOW), nbf.v4.new_code_cell(CALL), nbf.v4.new_code_cell(FULL),
                nbf.v4.new_code_cell(REPORT)]
    nbf.validate(nb)
    nbf.write(nb, p)
    return p


if __name__ == "__main__":
    print(build())
