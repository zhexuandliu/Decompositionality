"""Generate notebooks/63_toybox3d_eval.ipynb: OpenRouter models on the 360 Toybox 3D-rotation questions."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import BOOTSTRAP  # noqa: E402
from build_toybox_batch_notebook import PULL  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "63_toybox3d_eval.ipynb"

INTRO = """# Toybox 3D rotations — which of six 90° rotations happened? (OpenRouter models)

360 questions in `experiments/toybox_rotation_3d/`: 30 toys × 6 rotations (turntable A/B, tip C/D, picture plane
E/F) × 2 orders (Image 1/Image 2 swapped, which swaps A↔B, C↔D, E↔F). Two full recorded Toybox frames per question
(1024×576), the same prompt for every question, no system prompt. See `viewer.html` (answers hidden).

Runs: cell 5 sends 2 questions per run and prints the projected cost of all 360; cell 6 runs the rest (resumable;
total cap set in `BUDGET`); cell 7 writes `report.md` and downloads the results.

Needs the Colab secrets `GITHUB_TOKEN` and `OPENROUTER_API_KEY` (never printed).
"""

PULL3 = PULL.replace(
    'PILOT = REPO_DIR / "experiments" / "toybox_rotation_pilot"\n'
    'assert (PILOT / "batch1" / "answers.json").exists(), "batch files missing: pull failed?"\n'
    'print("batch folder:", PILOT / "batch1")',
    'T3 = REPO_DIR / "experiments" / "toybox_rotation_3d"\n'
    'assert (T3 / "questions.json").exists(), "question files missing: pull failed?"\nprint("folder:", T3)')
assert PULL3 != PULL, "PULL template changed; update the replacement"

SHOW = r'''# --- 4. One question as sent ---------------------------------------------------------------------------------------------
import json
from IPython.display import Image as _Img, display
for c in json.loads((T3 / "inputs" / "car_07_rzplus_orig.json").read_text())["content"]:
    if c["type"] == "text":
        print(c["text"])
    else:
        display(_Img(filename=str(T3 / c["file"]), width=480))
'''

CALL = r'''# --- 5. Pilot: 2 questions per run, projected cost of all 360 ---------------------------------------------------------
if IN_COLAB and not os.environ.get("OPENROUTER_API_KEY"):
    from google.colab import userdata
    os.environ["OPENROUTER_API_KEY"] = userdata.get("OPENROUTER_API_KEY")      # never printed
import json
RUNS = [("qwen/qwen3.8-27b", "off"), ("qwen/qwen3.8-27b", "on"),
        ("google/gemma-4-31b-it", "off"), ("google/gemma-4-31b-it", "on"),
        ("meta/muse-glimmer-30b", "default"), ("openai/gpt-6-luna", "default")]
BUDGET = 10.0                       # dollars, all runs together; cell 6 stops before a run that would exceed it
EVAL = str(T3 / "eval_3d.py")
RES = T3 / "results"
def label(m, rs): return f"{m.split('/')[1]} / reasoning {rs}"
def resp_file(m, rs): return RES / f"responses_{m.replace('/', '_')}{ {'default': '', 'on': '_on', 'off': '_off'}[rs] }.jsonl"
def run(m, rs, limit=None):
    cmd = [sys.executable, EVAL, "--model", m, "--reasoning", rs, "--workers", "8"] + (["--limit", str(limit)] if limit else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f"===== {label(m, rs)}"); print(r.stdout[-800:]); print(r.stderr[-800:])
def spent(m, rs):
    f = resp_file(m, rs)
    recs = [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
    return [r for r in recs if r.get("error") is None and r.get("usage")]
for m, rs in RUNS:
    run(m, rs, limit=2)
PROJ = {}
for m, rs in RUNS:
    ok = spent(m, rs)
    if not ok:
        print(f"{label(m, rs)}: no successful call"); continue
    c = sum((r["usage"].get("cost") or 0) for r in ok) / len(ok)
    rt = [(r["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for r in ok]
    PROJ[(m, rs)] = 360 * c
    print(f"{label(m, rs):40s} answers={[str(r['raw_response'])[-6:] for r in ok]} reasoning_tokens={rt} projected 360: ${360 * c:.2f}")
print(f"\nprojected total: ${sum(PROJ.values()):.2f} (budget ${BUDGET:.0f})")
'''

FULL = r'''# --- 6. Full runs, in order, while the projected total stays within BUDGET --------------------------------------------
total = 0.0
for m, rs in RUNS:
    if (m, rs) not in PROJ:
        continue
    if total + PROJ[(m, rs)] > BUDGET:
        print(f"skipping {label(m, rs)}: projected ${PROJ[(m, rs)]:.2f} would exceed the budget"); continue
    total += PROJ[(m, rs)]
    run(m, rs)
'''

REPORT = r'''# --- 7. Report and download -----------------------------------------------------------------------------------------------
r = subprocess.run([sys.executable, EVAL, "--report"], capture_output=True, text=True)
print(r.stdout[-20000:]); print(r.stderr[-2000:])
if IN_COLAB:
    import shutil
    from google.colab import files
    shutil.make_archive("/content/toybox3d_results", "zip", RES)
    shutil.copy(T3 / "report.md", "/content/toybox3d_report.md")
    files.download("/content/toybox3d_results.zip"); files.download("/content/toybox3d_report.md")
'''


def build() -> Path:
    p = ROOT / "notebooks" / NAME
    if p.exists() and any(c.get("outputs") for c in nbf.read(p, as_version=4).cells if c.cell_type == "code"):
        raise SystemExit(f"{p.name} contains saved outputs; refusing to overwrite it")
    nb = nbf.v4.new_notebook()
    nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python",
                                                              "name": "python3"}, "language_info": {"name": "python"}}
    nb.cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(BOOTSTRAP), nbf.v4.new_code_cell(PULL3),
                nbf.v4.new_code_cell(SHOW), nbf.v4.new_code_cell(CALL), nbf.v4.new_code_cell(FULL),
                nbf.v4.new_code_cell(REPORT)]
    nbf.validate(nb)
    nbf.write(nb, p)
    return p


if __name__ == "__main__":
    print(build())
