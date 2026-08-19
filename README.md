# Real Estate 3DGS Pipeline Automation

An automated, one-command pipeline that turns a raw walkthrough video into a trained 3D Gaussian
Splatting scene — built on top of the [official 3DGS reference implementation](https://github.com/graphdeco-inria/gaussian-splatting)
(Kerbl et al., 2023). See [real_estate_3dgs_pipeline_project_plan.md](real_estate_3dgs_pipeline_project_plan.md)
for the full day-by-day plan and progress log, [FINDINGS.md](FINDINGS.md) for a quick-reference log of
every technical issue hit and how it was fixed, and [INTERVIEW_PREP.md](INTERVIEW_PREP.md) for how to
talk about this project and likely interview questions.

> **Note on this repo:** `gaussian-splatting/` started as a clone of the upstream repo (plus its
> CUDA-extension submodules) but is tracked here as plain files, not a Git submodule — this project's
> own modifications (`convert.py`, `run_pipeline.py`, `web_viewer/`, etc.) live directly alongside the
> base code rather than in a separate fork. Large generated/downloaded content (datasets, trained
> models, the viewer binary, source videos) is gitignored — see **Setting up from a fresh clone**
> below for what to regenerate or download.

## What this project demonstrates

- **Getting a research codebase running on hardware it wasn't built for.** The official repo targets
  Python 3.7 / PyTorch 1.12 / CUDA 11.6 — none of which support an RTX 5090 (Blackwell). Diagnosed and
  fixed 5 distinct build failures to get it compiling on a modern stack (Windows + CUDA 12.8 + torch
  2.11), including one confirmed-but-unpatched upstream PyTorch bug found by reading its GitHub issue
  tracker, not guesswork.
- **Root-causing with evidence, not guessing.** When COLMAP kept failing on real handheld video despite
  healthy feature matching, the fix came from directly querying COLMAP's own SQLite match database
  (not log-reading or trial and error) to find that the *default* triangulation-angle threshold was
  the actual bottleneck — then validating the fix on two independent real videos.
- **A real automation pipeline, not a script that ran once.** `run_pipeline.py` takes a video and
  produces a trained scene + QC report end to end: adaptive frame-rate extraction (scaled to the
  video's own measured motion), automatic COLMAP retries with early-exit, auto-scaled training
  iterations, a combined quality score, and automatic recovery when a retry does worse than a
  previous attempt.
- **Honest engineering, including when hypotheses were wrong.** Suspected editing cuts were breaking
  registration on a multi-room video — checked directly with scene-detection and found the theory
  didn't hold, then found the real explanation instead. A data-driven pivot from "capture 40-150+
  overlapping stills" (in the original plan) to video input, after testing a real professional photo
  set and watching it fail for exactly the reason the pipeline's own docs predicted.

## Key results

| Scene | Registration | Quality score | Test PSNR |
|---|---|---|---|
| iPhone 4K capture (handbag scan, best result) | 178/178 (100%) | 71.0/100 — PASS | 33.00 |
| Edited office walkthrough | 78/78 (100%) | 76.2/100 — PASS | 28.85 |
| Tabletop object scan | 390/393 (99.2%) | — | 32.92 (30k iter) |
| Single-room walkthrough | 256/289 (88.6%) | — | 30.67 (30k iter) |
| Kitchen scan (reflective surfaces + dense texture, after fixing VRAM thrashing) | 366/366 | — | 27.57 (30k iter, 1K res) |
| Whole-property video (multi-room, 1 continuous take) | 259-295/996 (26-30%) | 44.3/100 — NEEDS REVIEW | 21.73 |
| Slow-motion object scan (low parallax) | 11/155 (7.1%) | 44.1/100 — NEEDS REVIEW | 26.56 |

The spread itself is a finding: registration quality tracks *capture methodology* (continuous walking
motion, avoiding low-parallax panning-in-place) far more than video length, resolution, or pipeline
tuning — see FINDINGS.md for the full evidence trail. The kitchen scan is its own story: reflective
appliances + a highly detailed poster pushed Gaussian growth past available VRAM, causing training to
silently thrash for 20+ hours instead of crashing — root-caused via GPU *power draw* (not just
utilization %), fixed with a lower training resolution + relaxed densification, and now caught
automatically by a real-time thrashing guard built into `run_pipeline.py`.

## Environment

All training/GPU work runs from a dedicated Anaconda env, **not** a fresh venv:

- **Env:** `real_estate_seg` at `C:\External Programs\anaconda\envs\real_estate_seg\`
- torch 2.11.0+cu128, CUDA Toolkit 12.8 (conda-scoped inside the env), Python 3.10.20
- GPU: RTX 5090 (compute capability 12.0 / Blackwell / sm_120)
- COLMAP 4.1.1 (CUDA build) installed at `C:\External Programs\COLMAP\bin`, on user PATH

To activate: `conda activate real_estate_seg`

See the plan doc's Day 0/Day 1 log for the full list of build fixes required to get the CUDA
extensions compiling on this stack (Windows + MSVC 2019 + CUDA 12.8 + torch 2.11).

## Setting up from a fresh clone

Because of what's gitignored (see **Project structure** above), a fresh clone needs a few things
regenerated or downloaded before it's runnable — none of this is optional, the repo is intentionally
just the code/docs, not the multi-GB generated artifacts:

1. **Environment** — set up `real_estate_seg` per the section above (or reproduce it: `pip install
   torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128`,
   plus `conda install -c nvidia -c conda-forge cuda-toolkit=12.8` for the CUDA compiler). Then build
   the three CUDA extensions from `gaussian-splatting/submodules/` — see FINDINGS.md's "Environment &
   build" section for the exact fixes needed on Windows (they're not optional either — the stock build
   fails without them on a modern PyTorch/CUDA stack).
2. **COLMAP** — download a binary release from [colmap.github.io](https://colmap.github.io) (this
   project used 4.1.1, CUDA build) and put it wherever you like; pass its path via
   `run_pipeline.bat`'s `--colmap` flag if it's not at the default
   `C:\External Programs\COLMAP\bin\colmap.exe`.
3. **Real-time viewer (optional, only needed for `view_model.bat`)** — download
   [the prebuilt Windows viewers](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/binaries/viewers.zip)
   from the base repo's README, extract to `gaussian-splatting/viewers/`. If it fails to launch, see
   FINDINGS.md's "Real-time viewer (SIBR)" section — it needs the VC++ Redistributable and
   `cudart64_12.dll` copied into `viewers/bin/` next to the exe.
4. **Data and trained models** — these don't exist until you run the pipeline yourself:
   `gaussian-splatting/run_pipeline.bat --video path\to\your\video.mp4 --name my_scene`

## Project structure

```
picTo3d/
├── README.md                                       (this file)
├── FINDINGS.md                                       every technical issue hit + how it was fixed
├── INTERVIEW_PREP.md                                  how to talk about this project
├── real_estate_3dgs_pipeline_project_plan.md        full day-by-day plan + progress log
├── real_estate_3dgs_pipeline_project_plan.pdf        original plan
├── .gitignore                                         excludes datasets/models/videos/viewer binary
└── gaussian-splatting/                               graphdeco-inria/gaussian-splatting (cloned, +our changes)
    ├── run_pipeline.py / run_pipeline.bat             one-command pipeline (see below)
    ├── convert.py                                      COLMAP wrapper (tuned defaults, our fixes)
    ├── data/                    [gitignored]           datasets (COLMAP format: images/ + sparse/)
    ├── output/                  [gitignored]           trained models
    ├── viewers/bin/SIBR_gaussianViewer_app.exe [gitignored]  real-time 3D viewer (downloaded, see below)
    ├── web_viewer/               [gitignored]           generated browser-based viewer (see below)
    └── view_model.bat                                 desktop viewer launcher (see below)
```

## Training a scene

```
cd gaussian-splatting
python train.py -s data\<scene> -m output\<run_name> --iterations 7000 --save_iterations 7000 --test_iterations 7000 --disable_viewer --eval
```

`-s` points at a COLMAP-format dataset (`images/` + `sparse/`), `-m` is where the trained model gets
saved. `--eval` holds out a test split and reports PSNR at the test iterations. Drop `--eval` for a
full-quality run using every frame.

## Turning a walkthrough video into a trained scene (one command)

```
cd gaussian-splatting
run_pipeline.bat --video path\to\walkthrough.mp4 --name living_room
```

Runs the whole thing — auto-scaled frame extraction rate (measured from the video's own motion, not a
flat default), blur/quality check, COLMAP (tuned settings baked in, plus up to 2 automatic retries with
progressively relaxed thresholds if registration lands under 90%, with an early-exit if a retry doesn't
change anything), auto-scaled training iterations (15k/30k/45k based on how many frames actually
registered) **with a real-time VRAM-thrashing guard** (some scenes — reflective surfaces, dense fine
texture — push Gaussian growth past available VRAM and silently stall for hours instead of crashing;
the pipeline now detects sustained abnormal iteration pace and auto-retries at a lower resolution +
relaxed densification instead of hanging indefinitely), and a QC report
(`output\living_room_<iters>\qc_report.txt`) covering frames extracted, blur stats, every COLMAP/
training attempt, test PSNR, and total time. Optional flags: `--fps` and `--iterations` override the
corresponding auto-scaling.

Note: neither the retry mechanism nor denser extraction can manufacture parallax that isn't in the
footage (tested — see FINDINGS.md). If registration stays stuck across retries, that's a real signal
the video needs more continuous walking motion at some point in the shoot, not a pipeline bug.

**The video needs actual walking motion through the space, not just standing and panning** — the QC
report will warn if registration comes in under 90%, which is the usual symptom. See
[FINDINGS.md](FINDINGS.md) for why that matters.

**Manual step-by-step** (if you want to run/debug stages individually):
```
ffmpeg -i <video>.mp4 -vf fps=5 -q:v 2 data\<scene>\input\frame_%04d.jpg
python convert.py -s data\<scene> --colmap_executable "C:\External Programs\COLMAP\bin\colmap.exe"
python train.py -s data\<scene> -m output\<run_name> --iterations 30000 --save_iterations 30000 --test_iterations 30000 --disable_viewer --eval
```

## Viewing a trained scene in 3D

A static render is just a 2D snapshot — to actually see the trained scene in 3D (orbit/pan/zoom), use
the real-time viewer.

**Easiest — double-click / drag-and-drop:**
Drag a model folder from `gaussian-splatting\output\` (e.g. `output\baseline_truck_7k`) onto
`gaussian-splatting\view_model.bat`. Double-click the `.bat` with no arguments to list available
trained models.

**Command line:**
```
cd gaussian-splatting
viewers\bin\SIBR_gaussianViewer_app.exe -m output\baseline_truck_7k
```

**Controls once the viewer window is open:**
- Default navigator is FPS-style: `W A S D Q E` to move, `I K J L U O` to rotate (mouse does **not**
  look around by default)
- Switch to **Trackball** mode from the floating menu in the viewer window for mouse-drag orbiting
  around the object instead
- `Scaling Modifier` in the floating menu controls the size of displayed Gaussians; there's also a
  toggle to show the initial SfM point cloud instead of the trained Gaussians

Both DLL dependencies the prebuilt viewer needs (VC++ Redistributable, `cudart64_12.dll` copied into
`viewers\bin\`) are already resolved on this machine — the viewer should just launch.

**Browser-based viewer (shareable, no install):** for a result you can actually send someone — a
link they open in a browser and orbit with the mouse, no desktop app or WASD/IJKL controls — see
`gaussian-splatting/web_viewer/`. It's a self-contained HTML file (WebGL renderer + a pruned/packed
copy of the trained Gaussians embedded directly in the page, ~11-15MB depending on scene). Note:
these are gitignored (large, tied to one specific scan) and there's currently no persisted conversion
script in the repo to regenerate one from a new trained model — that step was done ad hoc this
session. Worth formalizing into a real script if this becomes a regular part of the workflow.

## Input format

Primary input is a **walkthrough video** (see above) — a much easier capture instruction than
photogrammetry-style overlapping stills, and what the pipeline is now built around (see the plan doc's
2026-08-06 pivot note for why). Still photos are also supported if you have a properly-overlapping set,
but the pipeline (and COLMAP/3DGS underneath it) only reads standard 8-bit image formats either way —
not camera RAW or floating-point HDR files directly.
