"""Generate notebooks/62_toybox3d_download.ipynb: stream the Toybox archives in Colab and keep the rx/ry/rz
rotation videos on Google Drive. Self-contained (the downloader is written into the notebook), so it runs before
anything is pushed."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NAME = "62_toybox3d_download.ipynb"
SRC = (ROOT / "experiments" / "toybox_rotation_3d" / "download.py").read_text()

INTRO = """# Toybox 3D rotations — download the rotation videos to Google Drive

Keeps all six rotation videos (`rxplus`, `rxminus`, `ryplus`, `ryminus`, `rzplus`, `rzminus`) of every car, truck,
cat, duck, giraffe and horse met in the **vehicles** (37 GB) and **animals** (37 GB) archives on Zenodo. Each
archive stops once 15 of its objects have all six videos (so at least 30 toys), or at its end.

* A .tar.gz must be read from the start, and members are in random order, so most of each archive is read. Zenodo
  limits one connection to about 1 MB/s, so each archive is fetched as consecutive 16 MB byte ranges over 16 parallel
  connections and decompressed in order. The two archives are read at the same time.
* Videos go to `MyDrive/decompositionality_results/toybox3d/videos/` (about 30 MB each; expect 10–20 GB on Drive).
  The Mac sees them through Google Drive sync.
* A progress line per archive is printed every minute. If the session disconnects, run cell 3 again: saved videos
  are kept, but each archive is re-read from the start.
* CPU runtime is enough (no GPU needed). Keep the tab open, or use background execution (Colab Pro).
"""

MOUNT = r'''# --- 1. Mount Google Drive -------------------------------------------------------------------------------------------
from google.colab import drive
drive.mount("/content/drive")
OUT = "/content/drive/MyDrive/decompositionality_results/toybox3d/videos"
import os, shutil
os.makedirs(OUT, exist_ok=True)
print("videos already there:", len([f for f in os.listdir(OUT) if f.endswith(".mp4")]))
print("Colab disk free: %.0f GB" % (shutil.disk_usage("/content").free / 1e9))
'''

WRITE = "%%writefile /content/download.py\n" + SRC

RUN = r'''# --- 3. Download (hours; progress every minute) -----------------------------------------------------------------------
!python -u /content/download.py --out "$OUT" --target 15 --workers 16 --archives vehicles,animals --categories car,truck,cat,duck,giraffe,horse
'''

SUMMARY = r'''# --- 4. Summary ---------------------------------------------------------------------------------------------------------
import json
m = json.load(open(f"{OUT}/manifest.json"))
print(len(m["complete_objects"]), "objects with all six rotation videos:")
print(m["complete_objects"])
for k, v in m["archives"].items():
    print(k, {x: v[x] for x in ("bytes_read", "members_seen", "videos_saved", "seconds")})
'''


def build() -> Path:
    p = ROOT / "notebooks" / NAME
    if p.exists() and any(c.get("outputs") for c in nbf.read(p, as_version=4).cells if c.cell_type == "code"):
        raise SystemExit(f"{p.name} contains saved outputs; refusing to overwrite it")
    nb = nbf.v4.new_notebook()
    nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python",
                                                              "name": "python3"}, "language_info": {"name": "python"}}
    nb.cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(MOUNT), nbf.v4.new_code_cell(WRITE),
                nbf.v4.new_code_cell(RUN), nbf.v4.new_code_cell(SUMMARY)]
    nbf.validate(nb)
    nbf.write(nb, p)
    return p


if __name__ == "__main__":
    print(build())
