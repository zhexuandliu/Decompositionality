"""Generate notebooks/69_toybox3d_qwen_v5_v7.ipynb: Qwen 3.8 27B, reasoning OFF, 40 questions, prompt v5 (again, for
the original/swapped split) and v7 (options say where parts in Image 1 end up in Image 2; valid in both orders)."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_toybox3d_eval_notebook import PULL3  # noqa: E402
from build_toybox3d_prompts_notebook import DOWNLOAD, RUN  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "69_toybox3d_qwen_v5_v7.ipynb"

INTRO = """# Toybox 3D rotations — Qwen 3.8 27B, reasoning off: prompt v7 (vs v5)

Same 40 questions (`subset40.json`), reasoning off, temperature 0. No reasoning-on runs.

**Why v7.** The v4/v5 hints describe the change from the upright start pose ("if you now see its underside, it is
D"). In the 20 swapped questions Image 1 is the rotated pose and Image 2 the upright one, so the hints do not apply
there. v7 states every option as "what faced X in Image 1 faces Y in Image 2", which holds in both orders, and its
axis hints are symmetric. A–F mean the same rotations, so the answers are unchanged.

v5 is run again so that both have the new report line: accuracy for the original order (Image 1 = start pose) and
the swapped order. With v2 it was 0.40 vs 0.20.

| prompt | reasoning off (40 q.) |
|---|---|
| v2 | 0.300 |
| v4 | 0.425 |
| v5 | 0.525 |
| **v7** | this notebook |

Cell 4 prints the v7 messages; cell 5 runs v5 and v7 (about $0.01) and prints both reports; cell 6 downloads one zip.

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

SHOW = r'''# --- 4. One question as sent (prompt v7) --------------------------------------------------------------------------------
import json
m = json.loads((T3 / "prompt_v7" / "inputs" / "car_07_rzplus_orig.json").read_text())
print("SYSTEM:", m["system"], "\n")
for c in m["content"]:
    print(c["text"] if c["type"] == "text" else f"[image {c['file']}]")
'''

RUN7 = (RUN.replace('BATCHES = ["prompt_v3", "prompt_v4"]', 'BATCHES = ["prompt_v5", "prompt_v7"]')
        .replace("Run v3 and v4", "Run v5 and v7").replace("r.stdout[:2500]", "r.stdout[:4000]"))
DOWNLOAD7 = DOWNLOAD.replace("toybox3d_v3_v4", "toybox3d_v5_v7")
assert '"prompt_v7"' in RUN7 and "v5_v7" in DOWNLOAD7


def build() -> Path:
    p = ROOT / "notebooks" / NAME
    if p.exists() and any(c.get("outputs") for c in nbf.read(p, as_version=4).cells if c.cell_type == "code"):
        raise SystemExit(f"{p.name} contains saved outputs; refusing to overwrite it")
    nb = nbf.v4.new_notebook()
    nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python",
                                                              "name": "python3"}, "language_info": {"name": "python"}}
    nb.cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(BOOTSTRAP), nbf.v4.new_code_cell(PULL3),
                nbf.v4.new_code_cell(SHOW), nbf.v4.new_code_cell(RUN7), nbf.v4.new_code_cell(DOWNLOAD7)]
    nbf.validate(nb)
    nbf.write(nb, p)
    return p


if __name__ == "__main__":
    print(build())
