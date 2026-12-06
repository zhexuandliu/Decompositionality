"""Generate notebooks/71_toybox3d_qwen_v8_v9_easy.ipynb: Qwen 3.8 27B, reasoning OFF, the 42 questions of the 7
clearest vehicles (subset_easy42.json), prompt v8 and v9 (turntable described as back / front facing the camera)."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_toybox3d_eval_notebook import PULL3  # noqa: E402
from build_toybox3d_prompts_notebook import DOWNLOAD, RUN  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "71_toybox3d_qwen_v8_v9_easy.ipynb"

INTRO = """# Toybox 3D rotations — Qwen 3.8 27B, reasoning off: 7 clear vehicles, prompts v8 and v9

**Questions.** `subset_easy42.json`: the 7 toys whose six frame pairs are all clear (checked by eye). They are
car_07, car_12, car_15, car_22, truck_10, truck_14 and truck_23, and every one starts upright with its front on the
left. That gives 7 toys × 6 rotations = 42 questions, 7 per letter, with Image 1 always the upright start pose.

**Prompts.**
* **v8** is as in notebook 70, where it scored 0.571 on 42 questions from 30 toys (turntable 0.36: almost always A).
* **v9** describes the same six rotations for these vehicles:
  * turntable: the **back** (A) / **front** (B) now faces the camera;
  * tip: roof / underside;
  * picture plane: the front points up and the roof right (E), or the front down and the roof left (F).

Running both on the same 42 questions separates the effect of the easier toys (v8 here vs. notebook 70) from the
effect of the wording (v9 vs. v8). Reasoning off, temperature 0, about $0.01.

Cell 4 prints the v9 messages; cell 5 runs both and prints the reports; cell 6 downloads one zip.

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

SHOW = r'''# --- 4. One question as sent (prompt v9) --------------------------------------------------------------------------------
import json
m = json.loads((T3 / "prompt_v9" / "inputs" / "car_07_rzplus_orig.json").read_text())
print("SYSTEM:", m["system"], "\n")
for c in m["content"]:
    print(c["text"] if c["type"] == "text" else f"[image {c['file']}]")
'''

RUN9 = (RUN.replace('BATCHES = ["prompt_v3", "prompt_v4"]', 'BATCHES = ["prompt_v8", "prompt_v9"]')
        .replace('"subset40.json"', '"subset_easy42.json"')
        .replace("Run v3 and v4 (reasoning off, 40 questions each", "Run v8 and v9 (reasoning off, 42 questions each")
        .replace("r.stdout[:2500]", "r.stdout[:4000]"))
DOWNLOAD9 = DOWNLOAD.replace("toybox3d_v3_v4", "toybox3d_v8_v9_easy")
assert "subset_easy42" in RUN9 and '"prompt_v9"' in RUN9 and "v8_v9_easy" in DOWNLOAD9


def build() -> Path:
    p = ROOT / "notebooks" / NAME
    if p.exists() and any(c.get("outputs") for c in nbf.read(p, as_version=4).cells if c.cell_type == "code"):
        raise SystemExit(f"{p.name} contains saved outputs; refusing to overwrite it")
    nb = nbf.v4.new_notebook()
    nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python",
                                                              "name": "python3"}, "language_info": {"name": "python"}}
    nb.cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(BOOTSTRAP), nbf.v4.new_code_cell(PULL3),
                nbf.v4.new_code_cell(SHOW), nbf.v4.new_code_cell(RUN9), nbf.v4.new_code_cell(DOWNLOAD9)]
    nbf.validate(nb)
    nbf.write(nb, p)
    return p


if __name__ == "__main__":
    print(build())
