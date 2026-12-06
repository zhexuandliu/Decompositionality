"""Generate notebooks/65_toybox3d_qwen_40_prompt_v2.ipynb: as notebook 64 (Qwen 3.8 27B, reasoning off and on,
the 40-question subset) but with prompt v2 (experiments/toybox_rotation_3d/prompt_v2/: the six rotations are
listed before the images)."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_toybox3d_eval_notebook import PULL3, REPORT  # noqa: E402
from build_toybox3d_qwen40_notebook import CALL40, FULL  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "65_toybox3d_qwen_40_prompt_v2.ipynb"

INTRO = """# Toybox 3D rotations — Qwen 3.8 27B on 40 questions, prompt v2

Same 40 questions as notebook 64 (`subset40.json`: 20 pairs, 20 toys, both orders), same images and answers, but
**prompt v2** (`experiments/toybox_rotation_3d/prompt_v2/`): the three axes and the six 90° rotations are listed
first, then "Look at the two images below and choose the rotation that turns Image 1 into Image 2.", then the two
images, then "Answer with exactly one letter (A, B, C, D, E or F) and nothing else."

With prompt v1 (notebook 64): reasoning off 0.225 (18/40 invalid replies), reasoning on 0.525 (12/40 invalid).

Runs: Qwen 3.8 27B, reasoning **off** (temperature 0) and **on**. Cell 5: 2 questions per run and the projected
cost (expected under $1); cell 6: the rest; cell 7: `report.md` and download.

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

SHOW = r'''# --- 4. One question as sent (prompt v2) --------------------------------------------------------------------------------
import json
from IPython.display import Image as _Img, display
BATCH = "prompt_v2"
for c in json.loads((T3 / BATCH / "inputs" / "car_07_rzplus_orig.json").read_text())["content"]:
    if c["type"] == "text":
        print(c["text"])
    else:
        display(_Img(filename=str((T3 / BATCH / c["file"]).resolve()), width=480))
'''

CALL = (CALL40.replace('RES = T3 / "results"', 'RES = T3 / BATCH / "results"')
        .replace('"--subset", SUBSET]', '"--subset", SUBSET, "--batch", BATCH]'))
REP = (REPORT.replace('[sys.executable, EVAL, "--report"]', '[sys.executable, EVAL, "--report", "--batch", BATCH]')
       .replace('T3 / "report.md"', 'T3 / BATCH / "report.md"')
       .replace("toybox3d_results", "toybox3d_v2_results").replace("toybox3d_report", "toybox3d_v2_report"))
REP = REP.replace('''    shutil.make_archive("/content/toybox3d_v2_results", "zip", RES)
    shutil.copy(T3 / BATCH / "report.md", "/content/toybox3d_v2_report.md")
    files.download("/content/toybox3d_v2_results.zip"); files.download("/content/toybox3d_v2_report.md")''',
                  '''    shutil.copy(T3 / BATCH / "report.md", RES / "report.md")          # one download: report + raw responses + scores
    shutil.make_archive("/content/toybox3d_v2_results", "zip", RES)
    files.download("/content/toybox3d_v2_results.zip")''')
assert "RES / \"report.md\"" in REP, "REPORT template changed"
assert CALL.count("BATCH") == 2 and REP.count("BATCH") == 2, "templates changed; update the replacements"


def build() -> Path:
    p = ROOT / "notebooks" / NAME
    if p.exists() and any(c.get("outputs") for c in nbf.read(p, as_version=4).cells if c.cell_type == "code"):
        raise SystemExit(f"{p.name} contains saved outputs; refusing to overwrite it")
    nb = nbf.v4.new_notebook()
    nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python",
                                                              "name": "python3"}, "language_info": {"name": "python"}}
    nb.cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(BOOTSTRAP), nbf.v4.new_code_cell(PULL3),
                nbf.v4.new_code_cell(SHOW), nbf.v4.new_code_cell(CALL), nbf.v4.new_code_cell(FULL),
                nbf.v4.new_code_cell(REP)]
    nbf.validate(nb)
    nbf.write(nb, p)
    return p


if __name__ == "__main__":
    print(build())
