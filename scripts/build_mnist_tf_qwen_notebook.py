"""Generate notebooks/59_mnist_tf_single_qwen38_nothink.ipynb: Qwen 3.8 27B on the True/False single-operation batch,
reasoning off, without and with a system prompt."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_mnist_tf_notebook import PULL_TF, SHOW  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "59_mnist_tf_single_qwen38_nothink.ipynb"

INTRO = """# MNIST single operations (True/False) — Qwen 3.8 27B, reasoning off, without and with a system prompt

With default settings (notebook 58), Qwen 3.8 27B answered 78 of the 80 questions correctly. Here it must answer
**without reasoning**, as an analysis of its hidden states would need, and the same 80 questions are asked twice:

* **no system prompt**: exactly the questions of notebook 58;
* **system prompt**: the same, preceded by `single1/system_prompt.txt` (describes the task; names no transformation).

Settings: reasoning disabled, temperature 0, top-5 logprobs when available (P(True)). Batch:
`experiments/mnist_tf/single1/`.

**Steps.** Cell 5: pilot (2 questions per version; checks that no reasoning tokens are produced). Cell 6: full run
(resumable). Cell 7: results and download.

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

CALL = r'''# --- 5. Pilot: 2 questions per version; reasoning must be off -------------------------------------------------------
if IN_COLAB and not os.environ.get("OPENROUTER_API_KEY"):
    from google.colab import userdata
    os.environ["OPENROUTER_API_KEY"] = userdata.get("OPENROUTER_API_KEY")      # never printed
MODEL = "qwen/qwen3.8-27b"
VERSIONS = {"no system prompt": [], "system prompt": ["--system"]}
print("SYSTEM PROMPT:", (BATCH / "system_prompt.txt").read_text())
EVAL = str(TF / "eval_tf.py")
OUT = BATCH / "model_outputs"
def run(version, limit=None):
    cmd = [sys.executable, EVAL, "--batch", str(BATCH), "--model", MODEL, "--workers", "8", "--reasoning", "off"]
    cmd += VERSIONS[version] + (["--limit", str(limit)] if limit else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f"===== {version}"); print(r.stdout[-1500:]); print(r.stderr[-1500:])
def resp_file(version):
    return OUT / f"responses_{MODEL.replace('/', '_')}_off{'_system' if VERSIONS[version] else ''}.jsonl"
for v in VERSIONS:
    run(v, limit=2)
for v in VERSIONS:
    f = resp_file(v)
    recs = [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
    ok = [r for r in recs if r.get("error") is None and r.get("usage")]
    if not ok:
        print(f"{v}: no successful call", [str(r.get("error"))[:300] for r in recs][-1:]); continue
    rt = [(r["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") for r in ok]
    print(f"{v:17s} answers={[r['raw_response'] for r in ok]} reasoning_tokens={rt} "
          f"logprobs={[bool(r.get('logprobs')) for r in ok]}"
          + ("   <-- REASONING NOT DISABLED" if any(rt) else ""))
'''

FULL = r'''# --- 6. Full run (resumable: finished questions are skipped) -----------------------------------------------------
for v in VERSIONS:
    run(v)
'''

REPORT = r'''# --- 7. Results and download -------------------------------------------------------------------------------------
import pandas as pd, shutil
sys.path.insert(0, str(TF))
from eval_tf import score
pd.set_option("display.width", 220)
SYSTEM = (BATCH / "system_prompt.txt").read_text().strip()
frames = []
for v in VERSIONS:
    f = resp_file(v)
    if not f.exists():
        print(f"{v}: not run"); continue
    recs = [json.loads(l) for l in f.read_text().splitlines()]
    errs = [r.get("error") for r in recs if r.get("error")]
    d = score(BATCH, f, SYSTEM if VERSIONS[v] else None)
    print(f"{v}: {len(d)} scored, {len(errs)} failed calls" + (f" — e.g. {str(errs[-1])[:200]}" if errs else ""))
    if len(d):
        d["version"] = v
        frames.append(d)
df = pd.concat(frames, ignore_index=True)
g = df.groupby("version")
summ = pd.DataFrame({"n": g.size(), "accuracy": g.correct.mean(), "said_true": g.pred.apply(lambda s: (s == True).mean()),
                     "invalid": g.pred.apply(lambda s: int(s.isna().sum())),
                     "digits_all8": df.groupby(["version", "digit_id"]).correct.all().groupby("version").mean(),
                     "max_reasoning_tokens": g.reasoning_tokens.max(), "has_p_true": g.p_true.apply(lambda s: s.notna().mean()),
                     "cost": g.cost.sum()})
try:
    from sklearn.metrics import roc_auc_score
    summ["auroc_p_true"] = df.dropna(subset=["p_true"]).groupby("version").apply(
        lambda d: roc_auc_score(d.answer, d.p_true) if d.answer.nunique() == 2 else float("nan"))
except ImportError:
    pass
print("Overall (chance: accuracy 0.5). digits_all8 = share of the 10 digits with all 8 questions right.")
print("With default settings (notebook 58) Qwen 3.8 27B had 78/80.")
display(summ.round(3))
print("\nAccuracy by instruction and label (10 per cell):")
display(df.pivot_table(index=["instruction", "answer"], columns="version", values="correct").reindex(list("ITRM"), level=0).round(1))
print("\nFalse questions: accuracy by the false After shown:")
display(df[~df.answer].pivot_table(index=["instruction", "after"], columns="version", values="correct").round(2))
print("\nWrong answers:")
display(df[~df.correct][["version", "qid", "instruction", "after", "answer", "pred", "p_true", "raw"]])
if IN_COLAB:
    from google.colab import files
    out = "/content/mnist_tf_single1_qwen38_nothink"
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    for f in list(OUT.glob("responses_*_off*.jsonl")) + list(OUT.glob("scores_*_off*.csv")):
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
