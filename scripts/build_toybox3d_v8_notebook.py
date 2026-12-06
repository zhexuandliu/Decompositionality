"""Generate notebooks/70_toybox3d_qwen_v8.ipynb: Qwen 3.8 27B, reasoning OFF, prompt v8 (original order only: Image 1
is always the upright start pose), 42 questions (subset_orig42.json, 7 per letter)."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_toybox3d_eval_notebook import PULL3  # noqa: E402
from build_toybox3d_prompts_notebook import DOWNLOAD, RUN  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "70_toybox3d_qwen_v8.ipynb"

INTRO = """# Toybox 3D rotations — Qwen 3.8 27B, reasoning off: prompt v8 (Image 1 always upright)

**What changes.** Image 1 is always the toy's start pose: upright, usually seen from the side. There are no
swapped questions: 180 questions in all (30 toys × 6 rotations), each letter 30 times. The six options are
described from that pose:
* turntable: still upright, the part on the right / left now faces the camera;
* tip: the top / the underside now faces the camera;
* picture plane: the top now points right / left.

With prompt v2 the model already scored 0.40 when Image 1 was upright and 0.20 when it was the rotated pose.

**Questions.** `subset_orig42.json`, 42 questions, 7 per letter, 30 toys. It includes the 20 original-order
questions of the earlier 40-question subset. Reasoning off, temperature 0, about $0.01.

Cell 4 prints the messages; cell 5 runs and prints the report; cell 6 downloads one zip.

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

SHOW = r'''# --- 4. One question as sent (prompt v8) --------------------------------------------------------------------------------
import json
m = json.loads((T3 / "prompt_v8" / "inputs" / "car_07_rzplus_orig.json").read_text())
print("SYSTEM:", m["system"], "\n")
for c in m["content"]:
    print(c["text"] if c["type"] == "text" else f"[image {c['file']}]")
'''

RUN8 = (RUN.replace('BATCHES = ["prompt_v3", "prompt_v4"]', 'BATCHES = ["prompt_v8"]')
        .replace('"subset40.json"', '"subset_orig42.json"').replace("Run v3 and v4 (reasoning off, 40 questions each",
                                                                 "Run v8 (reasoning off, 42 questions")
        .replace("r.stdout[:2500]", "r.stdout[:4000]"))
DOWNLOAD8 = DOWNLOAD.replace("toybox3d_v3_v4", "toybox3d_v8")
assert "subset_orig42" in RUN8 and '["prompt_v8"]' in RUN8 and "toybox3d_v8" in DOWNLOAD8


def build() -> Path:
    p = ROOT / "notebooks" / NAME
    if p.exists() and any(c.get("outputs") for c in nbf.read(p, as_version=4).cells if c.cell_type == "code"):
        raise SystemExit(f"{p.name} contains saved outputs; refusing to overwrite it")
    nb = nbf.v4.new_notebook()
    nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python",
                                                              "name": "python3"}, "language_info": {"name": "python"}}
    nb.cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(BOOTSTRAP), nbf.v4.new_code_cell(PULL3),
                nbf.v4.new_code_cell(SHOW), nbf.v4.new_code_cell(RUN8), nbf.v4.new_code_cell(DOWNLOAD8)]
    nbf.validate(nb)
    nbf.write(nb, p)
    return p


if __name__ == "__main__":
    print(build())
