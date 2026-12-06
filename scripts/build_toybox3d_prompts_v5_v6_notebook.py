"""Generate notebooks/67_toybox3d_qwen_prompts_v5_v6.ipynb: as notebook 66 (Qwen 3.8 27B, reasoning OFF, 40
questions) with prompt v5 (v4 + "first decide the axis, then the direction") and v6 (as v5, answer "<axis>, <letter>")."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_toybox3d_eval_notebook import PULL3  # noqa: E402
from build_toybox3d_prompts_notebook import DOWNLOAD, RUN  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "67_toybox3d_qwen_prompts_v5_v6.ipynb"

INTRO = """# Toybox 3D rotations — Qwen 3.8 27B, reasoning off: prompts v5 and v6

Same 40 questions (`subset40.json`), reasoning off, temperature 0. No reasoning-on runs.

| prompt | what changes | reasoning off (40 q.) |
|---|---|---|
| v2 | six rotations listed before the images | 0.300 |
| v3 | + system prompt, shorter options | 0.425 |
| v4 | v3 + hints | 0.425 (letter scores without the letter bias: 0.68, axis 0.96, direction 0.68) |
| **v5** | v4 + "Work in two steps: first decide the axis, then the direction within that axis." | this notebook |
| **v6** | as v5, but the answer is `<axis>, <letter>` (e.g. `tip, D`): the axis word is written first, then the letter | this notebook |

In v6 the letter scores are read at the letter (after the axis word), and the report adds how often the stated
axis is right and how often the direction is right when it is.

Cell 4 prints the v6 messages; cell 5 runs both (about $0.01 in total); cell 6 downloads one zip.

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

SHOW = r'''# --- 4. One question as sent (prompt v6) --------------------------------------------------------------------------------
import json
m = json.loads((T3 / "prompt_v6" / "inputs" / "car_07_rzplus_orig.json").read_text())
print("SYSTEM:", m["system"], "\n")
for c in m["content"]:
    print(c["text"] if c["type"] == "text" else f"[image {c['file']}]")
'''

RUN56 = RUN.replace('BATCHES = ["prompt_v3", "prompt_v4"]', 'BATCHES = ["prompt_v5", "prompt_v6"]').replace(
    "Run v3 and v4", "Run v5 and v6")
DOWNLOAD56 = DOWNLOAD.replace("toybox3d_v3_v4", "toybox3d_v5_v6")
assert RUN56 != RUN and DOWNLOAD56 != DOWNLOAD


def build() -> Path:
    p = ROOT / "notebooks" / NAME
    if p.exists() and any(c.get("outputs") for c in nbf.read(p, as_version=4).cells if c.cell_type == "code"):
        raise SystemExit(f"{p.name} contains saved outputs; refusing to overwrite it")
    nb = nbf.v4.new_notebook()
    nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python",
                                                              "name": "python3"}, "language_info": {"name": "python"}}
    nb.cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(BOOTSTRAP), nbf.v4.new_code_cell(PULL3),
                nbf.v4.new_code_cell(SHOW), nbf.v4.new_code_cell(RUN56), nbf.v4.new_code_cell(DOWNLOAD56)]
    nbf.validate(nb)
    nbf.write(nb, p)
    return p


if __name__ == "__main__":
    print(build())
