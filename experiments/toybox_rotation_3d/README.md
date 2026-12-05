# Toybox 3D rotations: name the 90° rotation (behavioural screen) — work in progress

Status: downloading the videos (notebook 62). No questions have been generated yet. The next step is the
axis/sign contact sheet, which must be checked before any question is built.

## Data layout found

* **Source.** Toybox (Wang et al., 2018) on Zenodo, one ~37 GB `tar.gz` per super-category:
  * vehicles: record 1290757;
  * animals: record 1289936.
* **Byte ranges.** Zenodo serves byte ranges but limits one connection to about 1 MB/s. A `.tar.gz` still has to be
  decompressed from the start, so `download.py` fetches consecutive 16 MB ranges over parallel connections (8
  connections: about 4.5 MB/s from a home connection) and decompresses them in order.
* **Member layout.** Members are `<super>/<cat>_<id>_pivothead/<cat>_<id>_pivothead_<action>.mp4`. The actions include:
  * `rxplus`, `rxminus`, `ryplus`, `ryminus`, `rzplus`, `rzminus`;
  * `hodgepodge`, and others. `members_<archive>.tsv`, written by the downloader, lists every member it read.
* **Order.** Members are in no particular order: the six videos of one object are spread across the archive.
* **Video format.** 1920×1080, about 30 fps, 18–23 s, about 30 MB each.
* **What the pilot has.** The pilot streamed only part of each archive. It kept 114 videos, in a scratch folder outside
  the repository:
  * 103 `ry` videos, 3 `rx` and 8 `rz`;
  * no object has all six.

## Axis convention (from the frames, to be confirmed on the contact sheet)

The Toybox names do **not** follow the axis order that the task spec assumed:

| video | motion seen in the frames | prompt options |
|---|---|---|
| `ry` | in the picture plane (as in the pilot, where `ryminus` = counter-clockwise) | E / F |
| `rz` | about the vertical axis, like a turntable (`truck_08_rzminus`: side, front, other side, back) | A / B |
| `rx` | about the horizontal axis, tumbling (`truck_08_rxplus`: side, top, side, underside) | C / D |

* The toy turns about twice per video: roughly 90° every 2–2.5 s, by hand.
* In `rx`, the hands hold the toy at both ends.

## Files

| file | what |
|---|---|
| `download.py` | streams the archives and keeps the six rotation videos of the chosen categories; it stops when N objects per archive are complete |
| `../../notebooks/62_toybox3d_download.ipynb` | runs `download.py` in Colab and writes to `MyDrive/decompositionality_results/toybox3d/videos/` (built by `scripts/build_toybox3d_download_notebook.py`) |
