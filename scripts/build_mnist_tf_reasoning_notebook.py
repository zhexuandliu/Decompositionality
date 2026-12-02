"""Generate notebooks/61_mnist_tf_qfirst_reasoning_on_off.ipynb: the question-first True/False batch (single1_qfirst);
Qwen 3.8 27B, Gemma 4 31B and Nemotron 3.5 Super VL with reasoning on and off; Muse Glimmer 30B and Mistral Medium 3.5
with default settings."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_mnist_tf_notebook import PULL_TF  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "61_mnist_tf_qfirst_reasoning_on_off.ipynb"

INTRO = """# MNIST single operations (True/False, question before the images) — reasoning on and off

Batch `experiments/mnist_tf/single1_qfirst/`: the 80 single-operation questions (I, T, R, M × 10 digits × True/False)
with the question before the two images. No system prompt.

| model | runs |
|---|---|
| Qwen 3.8 27B | reasoning **on** (explicitly enabled) and **off** |
| Gemma 4 31B | reasoning **on** (explicitly enabled; with default settings it did not reason in notebook 58) and **off** |
| Muse Glimmer 30B | provider **default** settings |
| Nemotron 3.5 Super VL (MoE, 120B total / 12B active) | reasoning **on** and **off** |
| Mistral Medium 3.5 (dense 128B) | provider **default** settings |

Reasoning off also sets temperature 0; reasoning on and default leave the temperature to the provider. Output cap
48,000 tokens with reasoning, 1,024 without. Top-5 logprobs when available (P(True)).

**Steps.** Cell 5: pilot (2 questions per run): checks that "off" produces no reasoning tokens and "on" does, and
prints the projected cost. Cell 6: full run (resumable). Cell 7: results and download.

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

SHOW = r'''# --- 4. One question as sent --------------------------------------------------------------------------------------------
import json
BATCH = TF / "single1_qfirst"
assert (BATCH / "answers.json").exists(), f"{BATCH} missing: pull failed?"
print("D00_R_true:")
for c in json.loads((BATCH / "D00" / "inputs_R_true.json").read_text())["content"]:
    print(c["text"] if c["type"] == "text" else f"[image {c['file']}]")
'''

CALL = r'''# --- 5. Pilot: 2 questions per run, reasoning check and projected cost -------------------------------------------------
if IN_COLAB and not os.environ.get("OPENROUTER_API_KEY"):
    from google.colab import userdata
    os.environ["OPENROUTER_API_KEY"] = userdata.get("OPENROUTER_API_KEY")      # never printed
RUNS = [("qwen/qwen3.8-27b", "on"), ("qwen/qwen3.8-27b", "off"),
        ("google/gemma-4-31b-it", "on"), ("google/gemma-4-31b-it", "off"),
        ("meta/muse-glimmer-30b", "default"),
        # larger (~120B), for comparison
        ("nvidia/nemotron-3.5-super-vl", "on"), ("nvidia/nemotron-3.5-super-vl", "off"),
        ("mistralai/mistral-medium-3-5", "default")]
EVAL = str(TF / "eval_tf.py")
OUT = BATCH / "model_outputs"
def label(model, reasoning):
    return f"{model.split('/')[1]} / reasoning {reasoning}"
def run(model, reasoning, limit=None):
    cmd = [sys.executable, EVAL, "--batch", str(BATCH), "--model", model, "--workers", "8", "--reasoning", reasoning]
    cmd += ["--limit", str(limit)] if limit else []
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f"===== {label(model, reasoning)}"); print(r.stdout[-1200:]); print(r.stderr[-1200:])
def resp_file(model, reasoning):
    return OUT / f"responses_{model.replace('/', '_')}{ {'default': '', 'on': '_on', 'off': '_off'}[reasoning] }.jsonl"
for m, rs in RUNS:
    run(m, rs, limit=2)
total = 0.0
for m, rs in RUNS:
    f = resp_file(m, rs)
    recs = [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
    ok = [r for r in recs if r.get("error") is None and r.get("usage")]
    if not ok:
        print(f"{label(m, rs)}: no successful call", [str(r.get("error"))[:300] for r in recs][-1:]); continue
    rt = [(r["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for r in ok]
    c = sum((r["usage"].get("cost") or 0) for r in ok) / len(ok); total += 80 * c
    flag = ("   <-- REASONING NOT DISABLED" if rs == "off" and any(rt) else
            "   <-- NO REASONING TOKENS: reasoning may not have been enabled" if rs == "on" and not any(rt) else "")
    print(f"{label(m, rs):38s} answers={[str(r['raw_response'])[-8:] for r in ok]} reasoning_tokens={rt} "
          f"projected 80: ${80 * c:.3f}{flag}")
print(f"\nprojected total: ${total:.2f}")
'''

FULL = r'''# --- 6. Full run (resumable: finished questions are skipped) -----------------------------------------------------
for m, rs in RUNS:
    run(m, rs)
'''

REPORT = r'''# --- 7. Results and download -------------------------------------------------------------------------------------
import pandas as pd, shutil
sys.path.insert(0, str(TF))
from eval_tf import score
pd.set_option("display.width", 240)
frames = []
for m, rs in RUNS:
    f = resp_file(m, rs)
    if not f.exists():
        print(f"{label(m, rs)}: not run"); continue
    recs = [json.loads(l) for l in f.read_text().splitlines()]
    errs = [r.get("error") for r in recs if r.get("error")]
    d = score(BATCH, f)
    print(f"{label(m, rs)}: {len(d)} scored, {len(errs)} failed calls" + (f" — e.g. {str(errs[-1])[:200]}" if errs else ""))
    if len(d):
        d["run"] = label(m, rs)
        frames.append(d)
df = pd.concat(frames, ignore_index=True)
order = [label(m, rs) for m, rs in RUNS if label(m, rs) in set(df.run)]
g = df.groupby("run")
summ = pd.DataFrame({"n": g.size(), "accuracy": g.correct.mean(), "said_true": g.pred.apply(lambda s: (s == True).mean()),
                     "invalid": g.pred.apply(lambda s: int(s.isna().sum())),
                     "digits_all8": df.groupby(["run", "digit_id"]).correct.all().groupby("run").mean(),
                     "mean_reasoning_tokens": g.reasoning_tokens.mean(), "has_p_true": g.p_true.apply(lambda s: s.notna().mean()),
                     "cost": g.cost.sum()}).reindex(order)
print("Overall (chance: accuracy 0.5). digits_all8 = share of the 10 digits with all 8 questions right:")
display(summ.round(3))
print("\nAccuracy by instruction (20 per cell):")
display(df.pivot_table(index="instruction", columns="run", values="correct").reindex(list("ITRM"))[order].round(2))
print("\nAccuracy by instruction and label (10 per cell; a 'yes' bias shows as True high, False low):")
display(df.pivot_table(index=["instruction", "answer"], columns="run", values="correct").reindex(list("ITRM"), level=0)[order].round(1))
print("\nFalse questions: accuracy by the false After shown:")
display(df[~df.answer].pivot_table(index=["instruction", "after"], columns="run", values="correct")[order].round(2))
try:
    from sklearn.metrics import roc_auc_score
    auc = lambda d: roc_auc_score(d.answer, d.p_true) if d.answer.nunique() == 2 and len(d) >= 10 else float("nan")
    print("\nP(True) AUROC by instruction (runs with logprobs; 0.5 = no signal):")
    display(df.dropna(subset=["p_true"]).groupby(["instruction", "run"]).apply(auc).unstack().reindex(list("ITRM")).round(2))
except ImportError:
    pass
if IN_COLAB:
    from google.colab import files
    out = "/content/mnist_tf_qfirst_reasoning"
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    for m, rs in RUNS:
        f = resp_file(m, rs)
        if f.exists():
            shutil.copy(f, out)
    for f in OUT.glob("scores_*.csv"):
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
