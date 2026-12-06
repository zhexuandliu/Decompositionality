"""Generate notebooks/68_toybox3d_qwen_v5_full.ipynb: Qwen 3.8 27B, reasoning OFF, prompt v5, all 360 questions."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_toybox3d_eval_notebook import PULL3  # noqa: E402
from build_toybox3d_prompts_notebook import DOWNLOAD, RUN  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "68_toybox3d_qwen_v5_full.ipynb"

INTRO = """# Toybox 3D rotations — Qwen 3.8 27B, reasoning off, prompt v5, all 360 questions

Prompt v5 (system prompt, short options, hints, "first decide the axis, then the direction") was the best of v1–v6
on the 40-question subset with reasoning off: 0.525, swap consistency 0.20; letter scores without the letter bias:
accuracy 0.67, axis 0.92, direction 0.71 (24 questions).

This notebook runs all 360 questions (30 toys × 6 rotations × 2 orders), reasoning off, temperature 0, to estimate
axis and direction accuracy reliably. If the run stops, run cell 4 again: answered questions are skipped.
Expected cost: about $0.05.

Cell 4 runs and prints the report; cell 5 downloads one zip.

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

RUN_FULL = (RUN.replace('BATCHES = ["prompt_v3", "prompt_v4"]', 'BATCHES = ["prompt_v5"]')
            .replace(',\n                        "--subset", "subset40.json", "--batch", b]', ',\n                        "--batch", b]')
            .replace("Run v3 and v4 (reasoning off, 40 questions each; resumable)", "Run v5 (reasoning off, all 360; resumable)")
            .replace("r.stdout[:2500]", "r.stdout[:6000]")
            .replace("# --- 5.", "# --- 4."))
DOWNLOAD_FULL = DOWNLOAD.replace("toybox3d_v3_v4", "toybox3d_v5_full").replace("# --- 6.", "# --- 5.")
assert "subset40" not in RUN_FULL and '["prompt_v5"]' in RUN_FULL, "RUN template changed; update the replacements"


def build() -> Path:
    p = ROOT / "notebooks" / NAME
    if p.exists() and any(c.get("outputs") for c in nbf.read(p, as_version=4).cells if c.cell_type == "code"):
        raise SystemExit(f"{p.name} contains saved outputs; refusing to overwrite it")
    nb = nbf.v4.new_notebook()
    nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python",
                                                              "name": "python3"}, "language_info": {"name": "python"}}
    nb.cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(BOOTSTRAP), nbf.v4.new_code_cell(PULL3),
                nbf.v4.new_code_cell(RUN_FULL), nbf.v4.new_code_cell(DOWNLOAD_FULL)]
    nbf.validate(nb)
    nbf.write(nb, p)
    return p


if __name__ == "__main__":
    print(build())
