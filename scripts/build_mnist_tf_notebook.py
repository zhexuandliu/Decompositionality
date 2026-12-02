"""Generate notebooks/58_mnist_tf_single_open_models.ipynb: single operations with the rule given in words
(True/False), small open-weight vision models, reasoning off."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_toybox_batch_notebook import PULL  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "58_mnist_tf_single_open_models.ipynb"

INTRO = """# MNIST single operations, rule given in words (True/False) — small open-weight models

Goal: find a recent small open-weight vision model (about 30B) that does this task well, so that its hidden states
can be analysed as in the grid model. This run uses each model's default settings (reasoning as the provider sets
it); `REASONING = "off"` in cell 5 re-runs with reasoning disabled.

* **Question.** A fixed preamble, one instruction, Image 1 (Before), Image 2 (After): *"Is Image 2 exactly Image 1
  after this transformation? True or False."*
* **Instructions** (the roles of identity / A / B / C): I = leave unchanged, T = move right by a quarter width,
  R = rotate 90 degrees clockwise, M = mirror left-right. All four have the same token length (Qwen, Gemma).
* **80 questions.** 10 digits (4, 7 and 2) × 4 instructions × {True, False}. Every digit is asked with every
  instruction. False Afters: for I a changed digit; for T, R, M the unchanged digit or a near miss (other direction,
  other axis, 180°).
* **Settings.** Provider defaults (no reasoning or temperature override), 48,000-token output cap; top-5 logprobs
  when available (P(True)).
* **Location.** `experiments/mnist_tf/single1/` (`viewer.html` shows all 80); answers are only read when scoring.

**Steps.** Cell 5: pilot (2 questions per model) and projected cost. Cell 6: full run (resumable). Cell 7: results
and download.

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

PULL_TF = PULL.replace(
    'PILOT = REPO_DIR / "experiments" / "toybox_rotation_pilot"\n'
    'assert (PILOT / "batch1" / "answers.json").exists(), "batch files missing: pull failed?"\n'
    'print("batch folder:", PILOT / "batch1")',
    'TF = REPO_DIR / "experiments" / "mnist_tf"\nBATCH = TF / "single1"\n'
    'assert (BATCH / "answers.json").exists(), "True/False batch missing: pull failed?"\nprint("batch folder:", BATCH)')
assert PULL_TF != PULL, "PULL template changed; update the replacement"

SHOW = r'''# --- 4. One digit with its 8 questions, and the exact message of one question ---------------------------------------
from IPython.display import Image as _Img, display
import json
ANS = json.loads((BATCH / "answers.json").read_text())
display(_Img(filename=str(BATCH / "D00" / "images" / "before.png"), width=140))
for op, text in ANS["instructions"].items():
    for tf in ("true", "false"):
        q = ANS["questions"][f"D00_{op}_{tf}"]
        print(f"{op} {tf:5s} After = {q['after']:10s} | {text}")
print("\nMESSAGE (D00_R_false):")
for c in json.loads((BATCH / "D00" / "inputs_R_false.json").read_text())["content"]:
    print(c["text"] if c["type"] == "text" else f"[image {c['file']}]")
'''

CALL = r'''# --- 5. Pilot: 2 questions per model, then the projected cost of all 80 ---------------------------------------------
if IN_COLAB and not os.environ.get("OPENROUTER_API_KEY"):
    from google.colab import userdata
    os.environ["OPENROUTER_API_KEY"] = userdata.get("OPENROUTER_API_KEY")      # never printed
# Recent dense open-weight vision models on OpenRouter (list checked 2026-12-01).
MODELS = [
    # dense, 27-31B
    "qwen/qwen3.8-27b",                  # 2026-08
    "meta/muse-glimmer-30b",             # 2026-08
    "google/gemma-4-31b-it",             # 2026-04
]
REASONING = "default"      # provider defaults; "off" = reasoning disabled, temperature 0 (separate files)
EVAL = str(TF / "eval_tf.py")
OUT = BATCH / "model_outputs"
def run(model, limit=None):
    cmd = [sys.executable, EVAL, "--batch", str(BATCH), "--model", model, "--workers", "8", "--reasoning", REASONING]
    cmd += ["--limit", str(limit)] if limit else []
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f"===== {model}"); print(r.stdout[-1000:]); print(r.stderr[-1000:])
def resp_file(model):
    return OUT / f"responses_{model.replace('/', '_')}{'_off' if REASONING == 'off' else ''}.jsonl"
for m in MODELS:
    run(m, limit=2)
total = 0.0
for m in MODELS:
    f = resp_file(m)
    recs = [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
    ok = [r for r in recs if r.get("error") is None and r.get("usage")]
    if not ok:
        print(f"{m}: no successful call", [str(r.get("error"))[:200] for r in recs][-1:]); continue
    c = sum((r["usage"].get("cost") or 0) for r in ok) / len(ok); total += 80 * c
    rt = (ok[-1]["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens")
    flag = "   <-- REASONING NOT DISABLED" if (rt and REASONING == "off") else ""
    print(f"{m:42s} answer={str(ok[-1]['raw_response'])[:12]!r:14} reasoning_tokens={rt} "
          f"logprobs={bool(ok[-1].get('logprobs'))}  cost/question=${c:.5f}  projected 80: ${80 * c:.3f}{flag}")
print(f"\nprojected total: ${total:.2f}")
'''

FULL = r'''# --- 6. Full run (resumable: finished questions are skipped) -----------------------------------------------------
for m in MODELS:
    run(m)
'''

REPORT = r'''# --- 7. Results and download -------------------------------------------------------------------------------------
import pandas as pd, shutil
sys.path.insert(0, str(TF))
from eval_tf import score
pd.set_option("display.width", 220)
frames = []
for m in MODELS:
    f = resp_file(m)
    if not f.exists():
        print(f"{m}: not run"); continue
    recs = [json.loads(l) for l in f.read_text().splitlines()]
    errs = [r.get("error") for r in recs if r.get("error")]
    d = score(BATCH, f)
    print(f"{m}: {len(d)} scored, {len(errs)} failed calls" + (f" — e.g. {str(errs[-1])[:200]}" if errs else ""))
    if len(d):
        d["model"] = m
        frames.append(d)
df = pd.concat(frames, ignore_index=True)
g = df.groupby("model")
summ = pd.DataFrame({"n": g.size(), "accuracy": g.correct.mean(), "said_true": g.pred.apply(lambda s: (s == True).mean()),
                     "invalid": g.pred.apply(lambda s: int(s.isna().sum())),
                     "digits_all8": df.groupby(["model", "digit_id"]).correct.all().groupby("model").mean(),
                     "mean_reasoning_tokens": g.reasoning_tokens.mean(), "has_p_true": g.p_true.apply(lambda s: s.notna().mean()),
                     "cost": g.cost.sum()})
try:
    from sklearn.metrics import roc_auc_score
    summ["auroc_p_true"] = df.dropna(subset=["p_true"]).groupby("model").apply(
        lambda d: roc_auc_score(d.answer, d.p_true) if d.answer.nunique() == 2 else float("nan"))
except ImportError:
    pass
print("Overall (chance: accuracy 0.5). digits_all8 = share of the 10 digits with all 8 questions right:")
display(summ.sort_values("accuracy", ascending=False).round(3))
print("\nAccuracy by instruction (20 questions per cell):")
display(df.pivot_table(index="instruction", columns="model", values="correct").reindex(list("ITRM")).round(2))
print("\nAccuracy by instruction and label (10 per cell; a 'yes' bias shows as True high, False low):")
display(df.pivot_table(index=["instruction", "answer"], columns="model", values="correct").reindex(list("ITRM"), level=0).round(1))
print("\nFalse questions: accuracy by the false After shown:")
display(df[~df.answer].pivot_table(index=["instruction", "after"], columns="model", values="correct").round(2))
if IN_COLAB:
    from google.colab import files
    out = "/content/mnist_tf_single1_results"
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    for f in list(OUT.glob("responses_*.jsonl")) + list(OUT.glob("scores_*.csv")):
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
    nb.cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(BOOTSTRAP), nbf.v4.new_code_cell(PULL_TF),
                nbf.v4.new_code_cell(SHOW), nbf.v4.new_code_cell(CALL), nbf.v4.new_code_cell(FULL),
                nbf.v4.new_code_cell(REPORT)]
    nbf.validate(nb)
    nbf.write(nb, p)
    return p


if __name__ == "__main__":
    print(build())
