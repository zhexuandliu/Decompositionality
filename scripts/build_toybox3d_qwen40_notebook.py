"""Generate notebooks/64_toybox3d_qwen_40.ipynb: Qwen 3.8 27B (reasoning off and on) on the 40-question subset
of the Toybox 3D-rotation questions (experiments/toybox_rotation_3d/subset40.json)."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_toybox3d_eval_notebook import CALL, FULL, PULL3, REPORT, SHOW  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "64_toybox3d_qwen_40.ipynb"

INTRO = """# Toybox 3D rotations — Qwen 3.8 27B on 40 questions (pilot)

40 of the 360 questions (`experiments/toybox_rotation_3d/subset40.json`): 20 frame pairs from 20 different toys
(7 turntable, 7 tip, 6 picture-plane), each pair in both orders. Two full recorded frames per question (1024×576),
the prompt from the spec, no system prompt.

Runs: Qwen 3.8 27B with reasoning **off** (temperature 0) and **on**. Cell 5 sends 2 questions per run and prints
the projected cost of all 40 (expected well under $1); cell 6 runs the rest (resumable); cell 7 writes `report.md`
and downloads the results. The same result files are reused if the full 360 are run later (notebook 63).

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

CALL40 = (CALL.replace('''RUNS = [("qwen/qwen3.8-27b", "off"), ("qwen/qwen3.8-27b", "on"),
        ("google/gemma-4-31b-it", "off"), ("google/gemma-4-31b-it", "on"),
        ("meta/muse-glimmer-30b", "default"), ("openai/gpt-6-luna", "default")]''',
                       '''RUNS = [("qwen/qwen3.8-27b", "off"), ("qwen/qwen3.8-27b", "on")]
SUBSET = "subset40.json"            # the 40 questions; N = their number
N = len(json.loads((T3 / SUBSET).read_text())["qids"])''')
          .replace('"--workers", "8"]', '"--workers", "8", "--subset", SUBSET]')
          .replace("BUDGET = 10.0  ", "BUDGET = 2.0   ")
          .replace("projected cost of all 360", "projected cost of all N")
          .replace("PROJ[(m, rs)] = 360 * c", "PROJ[(m, rs)] = N * c")
          .replace("projected 360: ${360 * c:.2f}", "projected {N}: ${N * c:.2f}"))
assert CALL40.count("SUBSET") >= 3 and "360" not in CALL40, "CALL template changed; update the replacements"


def build() -> Path:
    p = ROOT / "notebooks" / NAME
    if p.exists() and any(c.get("outputs") for c in nbf.read(p, as_version=4).cells if c.cell_type == "code"):
        raise SystemExit(f"{p.name} contains saved outputs; refusing to overwrite it")
    nb = nbf.v4.new_notebook()
    nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python",
                                                              "name": "python3"}, "language_info": {"name": "python"}}
    nb.cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(BOOTSTRAP), nbf.v4.new_code_cell(PULL3),
                nbf.v4.new_code_cell(SHOW), nbf.v4.new_code_cell(CALL40), nbf.v4.new_code_cell(FULL),
                nbf.v4.new_code_cell(REPORT)]
    nbf.validate(nb)
    nbf.write(nb, p)
    return p


if __name__ == "__main__":
    print(build())
