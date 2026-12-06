"""Generate notebooks/66_toybox3d_qwen_prompts_v3_v4.ipynb: Qwen 3.8 27B with reasoning OFF on the 40-question
subset, prompt v3 (system prompt + concise options) and v4 (v3 + hints). Prompt v2 (reasoning off: 0.300) is the
baseline from notebook 65."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_toybox3d_eval_notebook import PULL3  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "66_toybox3d_qwen_prompts_v3_v4.ipynb"

INTRO = """# Toybox 3D rotations — Qwen 3.8 27B, reasoning off: prompts v3 and v4

Goal: a prompt with which Qwen 3.8 27B answers well **without reasoning**. Same 40 questions as notebooks 64–65
(`subset40.json`), same images and answers; reasoning off, temperature 0.

| prompt | what changes | reasoning off (40 q.) |
|---|---|---|
| v1 (spec) | | 0.225 (18 invalid replies) |
| v2 | the six rotations listed before the images | 0.300 (mostly "A"); letter scores after removing the letter bias: 0.56, axis 0.89 |
| **v3** | + system prompt; shorter options | this notebook |
| **v4** | v3 + hints on how to tell the six apart | this notebook |

Cell 4 prints the v4 messages; cell 5 runs both (about $0.01 in total) and prints each report, including the
letter-score accuracies; cell 6 downloads one zip.

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

SHOW = r'''# --- 4. One question as sent (prompt v4) --------------------------------------------------------------------------------
import json
m = json.loads((T3 / "prompt_v4" / "inputs" / "car_07_rzplus_orig.json").read_text())
print("SYSTEM:", m["system"], "\n")
for c in m["content"]:
    print(c["text"] if c["type"] == "text" else f"[image {c['file']}]")
'''

RUN = r'''# --- 5. Run v3 and v4 (reasoning off, 40 questions each; resumable) ------------------------------------------------------
if IN_COLAB and not os.environ.get("OPENROUTER_API_KEY"):
    from google.colab import userdata
    os.environ["OPENROUTER_API_KEY"] = userdata.get("OPENROUTER_API_KEY")      # never printed
EVAL = str(T3 / "eval_3d.py")
BATCHES = ["prompt_v3", "prompt_v4"]
MODEL, REASONING = "qwen/qwen3.8-27b", "off"
for b in BATCHES:
    r = subprocess.run([sys.executable, EVAL, "--model", MODEL, "--reasoning", REASONING, "--workers", "8",
                        "--subset", "subset40.json", "--batch", b], capture_output=True, text=True)
    print(f"===== {b}"); print(r.stdout[-600:]); print(r.stderr[-1500:])
for b in BATCHES:
    r = subprocess.run([sys.executable, EVAL, "--report", "--batch", b], capture_output=True, text=True)
    print(r.stdout[:2500]); print(r.stderr[-1500:])
'''

DOWNLOAD = r'''# --- 6. Download (reports + raw responses + scores, one zip) -----------------------------------------------------------
if IN_COLAB:
    import shutil
    from google.colab import files
    out = "/content/toybox3d_v3_v4"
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
                nbf.v4.new_code_cell(SHOW), nbf.v4.new_code_cell(RUN), nbf.v4.new_code_cell(DOWNLOAD)]
    nbf.validate(nb)
    nbf.write(nb, p)
    return p


if __name__ == "__main__":
    print(build())
