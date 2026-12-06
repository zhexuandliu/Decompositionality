"""Generate notebooks/72_toybox3d_v10_qwen_astra.ipynb: prompt v10 (detailed system prompt; options say only how the
toy moves) on the 7 clear vehicles in both orders (84 questions), plus the grey-Image-1 control, for Qwen 3.8 27B and
GPT-6.2 Astra, both without thinking."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_toybox3d_eval_notebook import PULL3  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "72_toybox3d_v10_qwen_astra.ipynb"

INTRO = """# Toybox 3D rotations — prompt v10: Qwen 3.8 27B and GPT-6.2 Astra, no thinking

**Why v10.** In v8/v9 Image 1 was always the upright start pose, and the options described what Image 2 looks like
("its back now faces the camera"). The answer could then be read off Image 2 alone. v10 changes three things:
* **Both image orders.** 7 clear vehicles × 6 rotations × 2 orders = 84 questions (`prompt_v10/`).
* **Options say only how the toy moves.** Examples: "what faced the camera swings to the left", "what faced up tips
  toward the camera", "clockwise". They do not say what Image 2 looks like.
* **A detailed system prompt.** It defines the three axes, says to ignore the hands and the toy's position, and asks
  for one letter.

**Control** (`prompt_v10_img2only/`): the same 84 questions with Image 1 replaced by a plain grey image. If accuracy
there is close to the real one, the model is not using Image 1.

**Models**, both without thinking (temperature 0, 64-token cap):
* `qwen/qwen3.8-27b`: reasoning disabled;
* `openai/gpt-6.2-astra`: reasoning effort "none".

The report shows the mean reasoning tokens, which should be 0. To use another Astra, change `ASTRA` in cell 4.

**Cost.** Astra is about $8 per 1M input tokens. The 168 calls cost about $2–3; Qwen costs about $0.03.
* Cell 5: 2 questions per run, and the projected cost.
* Cell 6: the rest, which only runs if the projection is under `BUDGET`.
* Cell 7: reports and the zip.

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

SETUP = r'''# --- 4. Runs ------------------------------------------------------------------------------------------------------------
import json
if IN_COLAB and not os.environ.get("OPENROUTER_API_KEY"):
    from google.colab import userdata
    os.environ["OPENROUTER_API_KEY"] = userdata.get("OPENROUTER_API_KEY")      # never printed
EVAL = str(T3 / "eval_3d.py")
QWEN, ASTRA = "qwen/qwen3.8-27b", "openai/gpt-6.2-astra"
MODELS = [QWEN, ASTRA]
BATCHES = ["prompt_v10", "prompt_v10_img2only"]
N = 84                      # questions per batch
BUDGET = 6.0                # US$ for everything in this notebook

def results(model, batch):
    p = T3 / batch / "results" / f"responses_{model.replace('/', '_')}_off.jsonl"
    return [json.loads(l) for l in p.open()] if p.exists() else []

def call(model, batch, limit=None):
    cmd = [sys.executable, EVAL, "--model", model, "--reasoning", "off", "--workers", "8", "--batch", batch]
    r = subprocess.run(cmd + (["--limit", str(limit)] if limit else []), capture_output=True, text=True)
    print(f"== {model} / {batch}: {r.stdout.strip().splitlines()[0] if r.stdout.strip() else ''}")
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:])

m = json.loads((T3 / "prompt_v10" / "inputs" / "car_07_rzplus_swap.json").read_text())
print("SYSTEM:\n" + m["system"] + "\n\nUSER:")
for c in m["content"]:
    print(c["text"] if c["type"] == "text" else f"[image {c['file']}]")
'''

PILOT = r'''# --- 5. Pilot: 2 questions per run, projected cost -------------------------------------------------------------------
total = 0.0
for model in MODELS:
    for b in BATCHES:
        call(model, b, limit=2)
        rs = [r for r in results(model, b) if r.get("error") is None]
        per_q = sum((r.get("usage") or {}).get("cost") or 0 for r in rs) / max(len(rs), 1)
        rt = [((r.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for r in rs]
        print(f"   replies {[r.get('raw_response') for r in rs][:4]}  reasoning tokens {rt}  ~${per_q:.4f}/question")
        total += per_q * N
print(f"\nProjected cost of all {len(MODELS) * len(BATCHES) * N} calls: ${total:.2f} (budget ${BUDGET:.2f})")
'''

FULL = r'''# --- 6. All questions (resumable: answered ones are skipped) -------------------------------------------------------------
assert total <= BUDGET, f"projected ${total:.2f} is over the budget; raise BUDGET to go on"
for model in MODELS:
    for b in BATCHES:
        call(model, b)
'''

REPORT = r'''# --- 7. Reports and download ---------------------------------------------------------------------------------------------
for b in BATCHES:
    r = subprocess.run([sys.executable, EVAL, "--report", "--batch", b], capture_output=True, text=True)
    print(r.stdout[:9000]); print(r.stderr[-1500:])
if IN_COLAB:
    import shutil
    from google.colab import files
    out = "/content/toybox3d_v10"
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
