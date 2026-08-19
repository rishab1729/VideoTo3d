# Real Estate 3DGS Pipeline Automation

**Project Plan — Option A: Automated Input Pipeline for 3D Gaussian Splatting (Real Estate Interiors)**
*(with validation checkpoints added per phase)*

> **2026-08-06 pivot:** switched primary input from still photos to **walkthrough video**. Real-world
> testing (below) showed the "capture 40-150+ overlapping stills" requirement is unrealistic — real
> estate photographers shoot a handful of establishing shots per room, not photogrammetry-style
> overlapping sequences, and a real 20-photo professional set failed for exactly that reason. Video
> naturally has high frame-to-frame overlap and is a far easier capture instruction to give someone
> ("walk slowly through each room recording video"). Two different test videos both trained
> successfully end-to-end. HDR-bracket normalization is dropped from scope as a result — it was only
> relevant to still-photo capture; video doesn't produce HDR brackets. See the Day 1 log below for the
> evidence this decision is based on.

| | |
|---|---|
| **Base repository** | [graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) (official 3DGS reference implementation) |
| **Goal** | Turn a raw real estate walkthrough video into a clean, optimization-ready 3D Gaussian scene — automatically, with zero manual parameter tuning |
| **Estimated time** | 3–5 focused working days |
| **Follows this project** | Option B (web-viewable export) → Option C (Gaussian Grouping virtual staging) |

---

## Progress Log

| Phase | Status | Notes |
|---|---|---|
| Day 0 — Environment check | ✅ Done (2026-08-05) | See Section 4 findings below. Hardware/PyTorch stack exceeds requirements. COLMAP 4.1.1 (CUDA) installed and on PATH |
| Day 1 — Baseline run | ✅ Done | Demo dataset: PASS (30k PSNR 25.44). Real photos (20 stills): FAIL, capture methodology gap → **pivoted to video input**. Two real videos: PASS — 256/289 (30k PSNR 30.67) and 390/393 (30k PSNR 32.92) |
| Day 2 — Video ingestion automation | ✅ Done | `run_pipeline.py`/`.bat` built: video → frames → COLMAP → train → QC report, one command. Validated end-to-end: 256/289 registered, PSNR 28.99, 4.8 min total |
| Day 3 — Pose estimation tuning | 🔄 Core finding already done | `init_min_tri_angle`/`init_min_num_inliers` relaxation + largest-model auto-select already discovered, applied to `convert.py`, and validated on 2 videos during Day 1. Remaining: test across more room types, formalize into config |
| Day 4 — Auto-config refinements | ✅ Mostly done | #1, #2, #3, #4, #6 built and tested. #5 still deferred. Found + fixed a real bug (retry loop kept last attempt, not best) via a real 996-frame RealEstate10k test — see Day 5 log |
| Day 5 — Validation + documentation | 🔄 Started early | First real multi-room video tested (RealEstate10k sample) — poor result (26-29.6% registration, PSNR 21.73), but genuinely informative: found a real retry-logic bug, disproved an editing-cuts hypothesis, and surfaced that whole-property video may need per-room splitting |

---

## 1. Why This Matters (The Pitch)

The vanilla 3DGS repo assumes a technical user: manual COLMAP runs, hand-tuned parameters, and no
handling for the quirks of real estate content — repetitive textures (identical tiles, plain walls),
low-parallax walkthrough footage, and camera pose estimation failures in feature-sparse rooms. A real
estate photographer or agency cannot use it as-is, and can't realistically be asked to shoot 40-150+
carefully overlapping still photos per room either.

**My contribution:** a wrapper pipeline that takes a raw walkthrough video and outputs a clean, trained
3D scene — no manual parameter tuning, no COLMAP debugging, no ML background required on the client's
end, and no unrealistic capture requirements. This is the reusable foundation every later stage (web
viewer, virtual staging) depends on.

> **Elevator pitch for interviews/clients:** "I took the reference 3DGS implementation and adapted it
> into a one-command pipeline that turns a phone walkthrough video into a 3D scene — solving camera
> pose estimation failures in feature-sparse rooms and low-parallax footage, problems that happen
> constantly with real handheld video but that the base repo doesn't handle out of the box. This became
> the base layer for an automated virtual staging system."

---

## 2. Scope

**In scope**
- Accept a walkthrough video as input (phone or camera, one file per room or per property)
- Automatically extract frames at a suitable rate for photogrammetry overlap
- Automate camera pose estimation (COLMAP) with settings tuned for indoor, feature-sparse, and
  low-parallax (panning-heavy) walkthrough footage
- Auto-select the correct reconstruction when COLMAP produces multiple disconnected models
- Auto-tune 3DGS training parameters based on scene size and frame count
- One command / one script from raw video → trained `.ply` scene
- Quality-check step that flags bad reconstructions (sparse point cloud, failed pose estimation)
- Clear logs and a short report per run (frames used, poses solved, training time, output quality score)

**Out of scope (later stages)**
- Web-based viewer / embeddable tour link → Option B
- Object segmentation, furniture removal, virtual staging → Option C
- Mobile app or client-facing UI

---

## 3. Pipeline Architecture (with validation checkpoints)

| Stage | What happens | Why it's needed for real estate | ✅ Validation Checkpoint |
|---|---|---|---|
| **1. Ingest** | Load raw video file(s), validate resolution/duration/codec | Real estate shoots are inconsistent — mixed phone/camera, varying video length per room | Print a manifest (duration, resolution, fps, codec). **Pass** = video opens cleanly, metadata matches what you expect for that room |
| **2. Frame extraction** | Extract frames via `ffmpeg` at a rate tuned for photogrammetry overlap (validated: 5fps for a walking-pace phone walkthrough) | Native video framerate (24-60fps) is far too redundant for SfM; too sparse an extraction rate loses the overlap video capture is supposed to provide | Compare feature-match pair counts at a couple of candidate extraction rates on the same clip. **Pass** = chosen rate yields high registration % (see Stage 4) without an unmanageable frame count |
| **3. Pose estimation** | Run COLMAP SfM with parameters tuned for low-texture, low-parallax (panning-heavy) indoor walkthrough footage | Plain walls/ceilings/floors give COLMAP too few features by default, **and** handheld walkthrough video often pans in place more than it translates — both starve the default settings. Also auto-select the largest reconstruction when COLMAP splits into multiple disconnected models (confirmed to happen in practice) | Check COLMAP's output stats: % frames with solved poses, sparse point count. **Pass** = >90% poses solved (validated: 88.6% and 99.2% achieved across two real test videos with tuned settings vs. ~1% at COLMAP defaults). **Fail sign** = large chunk of frames with no pose |
| **4. Auto-config** | Pick 3DGS training hyperparameters based on point cloud density and scene size | One config doesn't fit a small bedroom and an open-plan living room equally well | Log the chosen hyperparameters (iteration count, densification thresholds, resolution) per run. **Pass** = a manual sanity check confirms the values scale sensibly (e.g. a bedroom doesn't get the same iteration budget as a great room) |
| **5. Train** | Run 3DGS training to convergence, checkpoint periodically | Standard step from the base repo — now fed clean, correctly-posed data | Watch the loss curve and rendered preview images at checkpoints. **Pass** = loss trending down, no NaNs/exploding loss, checkpoint preview renders visibly resemble the room. **Fail sign** = flat/diverging loss, blurry or garbled preview |
| **6. QC report** | Score reconstruction (point count, coverage, reprojection error) and flag failures | Client needs to know before staging whether a scene reconstructed well or needs reshooting | Run the QC step against one known-good video and one deliberately bad one (e.g. panning-in-place only, no walking). **Pass** = report correctly flags the bad one and passes the good one — verify the flags match what you'd conclude by eye |

**Stack:** Python orchestration script · `ffmpeg` (frame extraction) · COLMAP (pose estimation) ·
original 3DGS training code (graphdeco-inria) · a small YAML config per room type (bedroom / living
room / kitchen presets).

---

## 4. Hard Requirements

These are non-negotiable — if any of these aren't met, the pipeline will fail or silently produce a
bad reconstruction. **Check these before Day 1 (treat as a "Day 0" checkpoint).**

### 4.1 Hardware

| Requirement | Minimum | Notes |
|---|---|---|
| GPU | CUDA-ready, Compute Capability 7.0+ (e.g. RTX 20-series or newer) | The official repo will not run at all below this — check your GPU's compute capability first |
| VRAM | 24 GB recommended for full paper-quality training; 8–12 GB workable with reduced settings | Lower VRAM = fewer Gaussians / smaller image resolution during training, or you'll hit CUDA out-of-memory errors |
| System RAM | 32 GB+ recommended | COLMAP feature matching on hundreds of extracted frames is RAM-hungry |
| Disk space | 10–20 GB free per room scene | Raw video + extracted frames + COLMAP database + point cloud + checkpoints add up fast |

### 4.2 Software

- OS: Ubuntu 22.04 (recommended) or Windows 10/11 — the official repo is tested on both
- CUDA Toolkit matching your GPU driver (typically CUDA 11.8 or 12.1) installed before anything else
- Conda or a Python virtual environment — dependency conflicts are common without one
- Python 3.9 (used in the official install instructions)
- PyTorch built against the matching CUDA version
- A C++ compiler — on Windows this means Visual Studio Build Tools; on Ubuntu, gcc/g++ (needed to
  compile the CUDA rasterizer submodules on install)
- COLMAP installed separately (for the pose estimation / SfM step) — either the binary release or
  built from source

### 4.3 Input video requirements (non-negotiable for a usable reconstruction)

- **Physically walk through the space — don't just stand and pan.** This is the single biggest lesson
  from real testing (see Day 1 log): a video that's mostly camera *rotation* with little *translation*
  gives COLMAP tons of matched features but not enough parallax to triangulate 3D structure. A slow
  walking loop through each room, not standing in one spot turning around, is what actually works.
- Sharp focus, minimal motion blur — output quality is capped by source sharpness no matter how much
  training/tuning happens downstream (validated: a 720p clip with real motion blur trained a visibly
  softer model than would a sharp high-res source, regardless of iteration count)
- No moving objects during the walkthrough (people, pets, curtains blowing) — breaks feature matching
  consistency between nearby frames
- Reasonable resolution (720p is workable — both test videos were 1280×720 — but higher resolution
  gives sharper trained output)
- Avoid lingering only on blank walls/ceilings — plain, texture-less surfaces are the #1 cause of
  failed pose estimation and need extra angle coverage or texture references (e.g. keep some
  furniture/doorway in frame)
- Consistent lighting across the walkthrough — big exposure swings between different parts of a room
  still confuse feature matching, same as with stills

> **Practical implication:** if your video is mostly panning-in-place, the pipeline's tuned COLMAP
> settings help a lot (validated: 1% → 88.6%/99.2% registration by relaxing `init_min_tri_angle`) but
> can't fully substitute for actual walking motion — there's a real floor below which no amount of
> parameter tuning recovers missing parallax.

> **Day 0 checkpoint:** before writing any code, confirm GPU compute capability, CUDA/PyTorch install,
> and COLMAP install each work independently (e.g. `nvidia-smi`, a `torch.cuda.is_available()` check,
> `colmap -h`). **Pass** = all three succeed with no errors.

### Day 0 results (2026-08-05)

The AI/GPU work for this project reuses an existing dedicated Anaconda env rather than a fresh venv:

- **Environment:** `real_estate_seg` (Anaconda/Miniconda) at `C:\External Programs\anaconda\envs\real_estate_seg\`
- Kept separate from the plugin's own `bridge_env` venv, which handles GUI/PySide6 only and deliberately has no torch dependency

| Check | Result |
|---|---|
| GPU | ✅ NVIDIA GeForce RTX 5090 — Compute Capability **12.0** (min required: 7.0), 32 GB VRAM (min recommended: 24 GB), driver 591.86 |
| CUDA Toolkit / cuDNN | ✅ CUDA 12.8, cuDNN 9.19.0 |
| PyTorch | ✅ torch 2.11.0+cu128, torchvision 0.26.0+cu128, `torch.cuda.is_available() == True` |
| Python version | ⚠️ 3.10.20 in `real_estate_seg` — official repo instructions target 3.9; watch for issues when the CUDA rasterizer submodules compile on Day 1 |
| C++ compiler | ✅ Visual Studio 2019 Build Tools installed with the C++ (VC.Tools.x86.x64) workload — not on PATH in a plain shell, needs the Developer Command Prompt / `vcvarsall.bat` |
| COLMAP | ✅ Installed — v4.1.1 (CUDA build) at `C:\External Programs\COLMAP\bin\colmap.exe`, added to user PATH |
| Other packages already in `real_estate_seg` | `transformers>=4.40.0`, `accelerate`, `opencv-contrib-python`, `matplotlib`, `seaborn`, `scikit-learn`, `safetensors` |

**Conclusion:** hardware and the PyTorch/CUDA stack already exceed the plan's requirements — no
provisioning needed there. The only gap was COLMAP (a separate C++ binary, not a pip package) —
now installed: **COLMAP 4.1.1, CUDA build, at `C:\External Programs\COLMAP\bin\colmap.exe`, added
to the user PATH**. Open a new terminal for `colmap -h` to resolve on PATH directly.

**Day 0 is now fully green.** Next up: Day 1 — baseline run.

**To reuse `real_estate_seg` in this project:** `conda activate real_estate_seg`, or reproduce it
elsewhere with `pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128`

---

## 5. Day-by-Day Implementation Plan (with validation checkpoints)

### Day 1 — Baseline run

**Tasks:** Clone `graphdeco-inria/gaussian-splatting`. Run the stock pipeline end-to-end on one sample
room using their own demo dataset, then on one of your own real estate photo sets, untouched. Note
every manual step and every failure.

**✅ Validation checkpoint:**
- Stock demo dataset completes end-to-end without crashing, and you can open the resulting `.ply` in
  a viewer (e.g. the SIBR viewer from the repo, or any Gaussian splat viewer)
- Your own real photo set is run through the same stock pipeline — even if it fails, you have a
  written list of exactly where and why (which stage, what error)
- **Pass** = one successful stock run + a written list of pain points specific to your photos

**Day 1 log (2026-08-05):**
- Cloned `graphdeco-inria/gaussian-splatting` with submodules (`diff-gaussian-rasterization`,
  `simple-knn`, `fused-ssim`, `SIBR_viewers`) into `e:\ya\pro\picTo3d\gaussian-splatting`
- **Finding:** the repo's own `environment.yml` pins Python 3.7.13 / PyTorch 1.12.1 / CUDA 11.6 —
  obsolete and incompatible with an RTX 5090 (Blackwell, sm_120 needs CUDA 12.8+). Intentionally
  diverging from stock and building against `real_estate_seg` (Python 3.10, torch 2.11.0+cu128) instead
- **Finding:** `nvcc` (full CUDA Toolkit) wasn't present — `real_estate_seg` only had PyTorch's bundled
  CUDA *runtime*, not the compiler needed to build the `diff-gaussian-rasterization`/`simple-knn` CUDA
  extensions from source
- **Resolved:** installed `cuda-toolkit=12.8` (matches `torch.version.cuda` exactly, avoiding PyTorch's
  build-time CUDA-version-mismatch check) via `conda install -n real_estate_seg -c nvidia -c conda-forge
  cuda-toolkit=12.8` — scoped entirely inside the env, no system-wide changes. Verified:
  `nvcc release 12.8, V12.8.93`
- **CUDA Toolkit installed:** `cuda-toolkit=12.8` via `conda install -n real_estate_seg -c nvidia -c conda-forge cuda-toolkit=12.8` (needed conda-forge in addition to nvidia channel, for the `vs2015_runtime` dependency). Verified `nvcc release 12.8, V12.8.93` inside the env, fully conda-scoped
- **Build tooling finding:** chaining `vcvarsall.bat` through nested `cmd /c "..."` calls from PowerShell mangles quoting around paths containing `(x86)` (spurious "Access is denied" from nvcc trying to spawn `cl.exe`). Fixed by writing a standalone `.bat` script (`vcvarsall x64` → set `CUDA_HOME`/`PATH`/`DISTUTILS_USE_SDK=1` → `pip install --no-build-isolation`) and executing that directly instead of nesting shells
- **Build finding — PyTorch/MSVC bug:** `diff-gaussian-rasterization` failed with `error C2872: 'std': ambiguous symbol` in `torch/csrc/dynamo/compiled_autograd.h`. This is a known upstream PyTorch bug on Windows for torch >2.8.0 ([pytorch#173232](https://github.com/pytorch/pytorch/issues/173232), [pytorch#166123](https://github.com/pytorch/pytorch/issues/166123)). PyTorch has its own guard for it (`#if defined(_WIN32) && (defined(USE_CUDA)...)`, [pytorch#144707](https://github.com/pytorch/pytorch/pull/144707)) but it only activates when `USE_CUDA` is defined — true when PyTorch builds itself, **not** for third-party extensions. **Fix:** added `-DUSE_CUDA` to `extra_compile_args` (both `nvcc` and `cxx`) in each submodule's `setup.py`
- **Build finding — linker:** `LNK1181: cannot open input file 'cudart.lib'`. The conda-packaged CUDA Toolkit lays out libs flat at `Library\lib\*.lib`, not the `lib\x64\` layout torch's auto-detection expects on Windows. **Fix:** added explicit `library_dirs=[os.path.join(os.environ["CUDA_HOME"], "lib")]` to each submodule's `CUDAExtension(...)` call
- **Build finding — Windows SDK collision:** `fused-ssim` failed compiling `CUDACachingAllocator.h` — `rpcndr.h` (Windows SDK, MIDL legacy) unconditionally does `#define small char`, corrupting torch's own `StreamSegmentSize` constructor parameter named `small` into `bool char` (invalid). Confirmed via `rpcndr.h:190`. **Fix:** renamed that one parameter locally in the installed torch header (`small` → `is_small_arg`, behavior-neutral)
- **Result:** all three CUDA extensions (`diff-gaussian-rasterization`, `simple-knn`, `fused-ssim`) build and `import` cleanly in `real_estate_seg`
- Installed remaining missing Python dep: `plyfile` (`tqdm`, `opencv` via `opencv-contrib-python`, `joblib` were already present in `real_estate_seg`)
- Downloaded official demo dataset (T&T + DB, COLMAP-preprocessed, 650MB) to `gaussian-splatting/data/`
- **Smoke test:** ran `train.py` on the `truck` scene, 200 iterations, `--disable_viewer`. **Exit code 0.** Loss went 0.258 → 0.167 over 200 iters at ~55 it/s. Produced a valid `point_cloud/iteration_200/point_cloud.ply`
- **Day 1 checkpoint (stock demo dataset half): PASS** — pipeline runs end-to-end without crashing, produces a valid `.ply`
- **7,000-iteration baseline run (truck scene, `--eval` train/test split):** completed in ~1m54s
  (251 cameras, 136,029 initial points). **Test PSNR 23.98, Train PSNR 24.91** — in line with the
  paper's reported numbers for this iteration count. Valid `point_cloud.ply` saved at
  `output/baseline_truck_7k/point_cloud/iteration_7000/`
- **Day 1 checkpoint (stock demo dataset half): PASS, with real quality numbers**
- Clarified input format requirement: **use the HDR-enfused images** (already tone-mapped, one file
  per camera position), exported as high-quality JPEG/PNG/TIFF — not RAW files directly, since neither
  COLMAP nor the 3DGS training code can read camera RAW or floating-point HDR formats. This is exactly
  the input Stage 2 (HDR normalize) is designed to consume — it equalizes exposure *across* shots in a
  set, not *within* a bracket (the enfuse step already did that)

### Day 1 — own real estate photos (2026-08-06)

Ran the **untouched** stock pipeline (`convert.py` → COLMAP → would-be `train.py`) against a real
20-photo enfused set (`310-Bear_*`, 6192×4128, copied into `gaussian-splatting/data/real_estate_bear/input/`).

- **Build/compat finding:** `convert.py` (written for an older COLMAP) calls
  `--SiftExtraction.use_gpu` / `--SiftMatching.use_gpu`. COLMAP 4.1.1 renamed these to
  `--FeatureExtraction.use_gpu` / `--FeatureMatching.use_gpu` (generalized since COLMAP now supports
  non-SIFT feature types). **Fixed** by updating the two flag names in `convert.py`.
- **Pose estimation result: FAIL.** Feature extraction found healthy feature counts on every image
  (4,777–13,112 SIFT features each) — texture was not the problem. But the mapper could not chain the
  images together: it tried many candidate initial pairs (#4&3, #9&10, #14&15, #20&14, #19&17, #1&5,
  #2&5...) and discarded each one ("bad initial pair" / "insufficient size" / "no good initial pair
  found"). **Final: only 4 of 20 images registered (20%), 269 sparse points** — far below the
  Stage 4 checkpoint's >90% pass bar.
- **Root cause: insufficient overlap between shots, not insufficient texture.** The `Bear_A`...`Bear_U`
  naming and the failure pattern both point to this being a handful of distinct vantage-point/room
  shots (typical real estate listing photography) rather than a continuous 60-80%-overlap walkthrough
  loop — exactly the Section 4.3 input requirement this dataset doesn't meet (also only 20 photos,
  below the 40-60 minimum for even a small room).
- **Conclusion:** this is a capture-methodology gap, not a pipeline bug. Confirms the plan's Section 4.3
  warning that existing real estate photo sets may need a reshoot (slow overlapping loop around each
  room, not a handful of establishing shots) before the automation work in Days 2-4 can do anything
  useful — no amount of HDR normalization/undistortion/matcher tuning fixes a lack of shared
  field-of-view between frames
- **Day 1 checkpoint (own photos half): documented FAIL with root cause identified** — per the plan,
  this is a legitimate Day 1 outcome ("even if it fails, you have a written list of exactly where and
  why")

### Day 1 follow-up — video-sourced frames (2026-08-06)

Since the photographer's stills weren't shot with photogrammetry overlap in mind, tested an
alternative real-world-realistic input mode: extracting frames from a walkthrough **video**
(`DemoVideo.mp4`, 1280×720, 30fps, ~58s) via `ffmpeg`, since consecutive video frames naturally
overlap. This also mirrors a legitimate future pipeline input mode (video → frames), not just a
workaround.

- **2fps extraction (115 frames): FAIL.** Feature counts were noticeably lower than the professional
  photos (1,478–3,583 SIFT features/image vs. 4,777–13,112 for the `Bear` stills) — lower resolution,
  motion blur, and compression all contribute. Mapper only registered 3/115 images.
- **5fps extraction (289 frames): still FAIL at default settings** (3/289 registered) — despite
  **matching quality actually being healthy** (verified via direct COLMAP database query:
  7,076 pairs with >100 inliers, top pairs 900-1,500+ inliers between temporally-close frames).
- **Root-caused via the COLMAP database** (`two_view_geometries` table): matches were real, but the
  mapper's default `--Mapper.init_min_tri_angle=16°` was rejecting every candidate initial pair. This
  points to **insufficient camera translation (parallax) relative to rotation** — i.e. the video reads
  as someone standing in a small, cluttered room panning the phone around, rather than physically
  walking a loop through the space.
- **Fix confirmed by direct test:** re-ran `colmap mapper` standalone (reusing the already-computed
  5fps database) with `--Mapper.init_min_tri_angle=4` (down from 16) and
  `--Mapper.init_min_num_inliers=50` (down from 100). Result jumped from **3/289 → 256/289 images
  registered (88.6%)**, 26,329 sparse points.
- **Trained successfully:** undistorted the 256-image reconstruction, ran `train.py` for 7,000
  iterations (`--eval`). **Test PSNR 28.44, Train PSNR 29.91** — higher than the `truck` demo baseline
  (indoor scenes with the camera close to objects and consistent lighting tend to score higher than
  outdoor scenes with moving foliage). Rendered a held-out test view side-by-side with ground truth:
  desk, guitar, lamp, cardboard box, laptop, backpack, and wall shadow all reconstructed accurately.
- **Build/compat finding:** `convert.py` (written for an older COLMAP) calls
  `--SiftExtraction.use_gpu` / `--SiftMatching.use_gpu`; COLMAP 4.1.1 renamed these to
  `--FeatureExtraction.use_gpu` / `--FeatureMatching.use_gpu`. **Fixed** in `convert.py`.
- **Key takeaway for Day 3 (pose estimation tuning):** COLMAP's default `init_min_tri_angle=16°` is
  too strict for real estate walkthrough footage, which often has panning-in-place segments mixed with
  walking. This should become one of the auto-tuned/relaxed defaults in the pipeline's COLMAP config,
  not just a one-off fix.
- **Practical recommendation:** for future real estate capture, video walkthroughs with clear physical
  walking motion (not just panning in place) are more likely to produce solid reconstructions than a
  handful of static establishing photos, and are also easier to standardize as a client-facing capture
  instruction ("walk slowly through each room recording video") than "take 60+ overlapping photos."
- **30k-iteration run:** Test PSNR improved 28.44 → **30.67**, Train PSNR 29.91 → 33.21 (~7.5 min
  additional training). Visibly sharper on re-render (box edges, guitar outline, chair mesh texture),
  confirming the 7k result was undertrained, not just capped by source quality. Some softness remains
  from the source video's 720p resolution and in-camera motion blur — training further would show
  diminishing returns per the paper's own convergence curve, since densification (adding new Gaussian
  detail) stops by default at iteration 15,000; iterations beyond 30k mostly refine existing Gaussians
  rather than recover detail the source frames never captured. To meaningfully sharpen further, a
  higher-resolution/less-blurry source capture matters more than additional iterations.

### Day 1 follow-up #2 — second video, DemoVideo2.mp4 (2026-08-06)

Baked the tuned mapper settings (`init_min_tri_angle=4`, `init_min_num_inliers=50`) into `convert.py`
as the new default, then tested end-to-end on a second, different walkthrough video (close-up scan
around a tabletop figurine, 1280x720, 30fps, ~79s) to see if the tuning generalizes.

- Extracted 393 frames at 5fps. COLMAP registered **390/393 (99.2%)** on the first try with the tuned
  defaults — confirms the Day 3 tuning finding generalizes beyond the first video, not a one-off fit.
- **New finding:** COLMAP produced two disconnected models (`sparse/0`: 2 images, `sparse/1`: 390
  images) and `convert.py` would have silently undistorted the near-empty `sparse/0`. **Fixed**
  `convert.py` to auto-select the largest reconstruction by reading the registered-image count from
  each model's `images.bin` header. See FINDINGS.md — this is an important robustness fix for
  automation, since the wrong pick fails silently (no error, just a near-useless result).
- **30k-iteration result: Test PSNR 32.92, Train PSNR 34.35** — the best result yet, higher than both
  the `truck` demo baseline (25.44) and the first video (30.67). Likely because this is a close-range
  object scan (tabletop figurine) rather than a wide room, giving more consistent detail/lighting
  across views. Rendered comparison confirms it visually — fine details (gold accents, red vest
  shading, tabletop seams) reconstructed sharply.
- **Confirms the pipeline fixes generalize:** both the relaxed mapper thresholds and the
  largest-model-selection fix worked correctly on a second, different video without further tuning.

### Day 2 — Video ingestion automation

*(Rescoped 2026-08-06 — originally "HDR + undistortion pre-step." Dropped: HDR-bracket normalization
only applied to still-photo capture, which is no longer the primary input; undistortion is already
handled adequately by COLMAP's own per-scene camera model estimation in `image_undistorter`, confirmed
across two real test videos with no separate pre-undistort step needed.)*

**Tasks:** Formalize the manual `ffmpeg` frame-extraction step (used ad hoc during Day 1) into a proper
pipeline stage: a script that takes a video file, extracts frames at a configurable/auto-selected rate,
and validates basic frame quality (not solid-color/corrupt, not excessively blurry) before handing off
to COLMAP.

**✅ Validation checkpoint:**
- Run the extraction script on a new test video and confirm frame count + a few sample frames look
  correct (not all-black, not duplicated)
- **Pass** = extracted frames feed cleanly into Stage 3 (pose estimation) and achieve a registration
  rate consistent with what Day 1's manual runs achieved (88%+)

**Day 2 result (2026-08-06):** built `run_pipeline.py` + `run_pipeline.bat` — one command,
`run_pipeline.bat --video <path> --name <scene> [--fps 5] [--iterations 30000]`, running:
1. Frame extraction (`ffmpeg`, configurable fps)
2. Frame quality check (Laplacian-variance blur score per frame — min/p10/median/max reported,
   warns if median is low; doesn't auto-drop frames, since a genuinely bad shoot needs a reshoot,
   not silent thinning of an already-marginal frame set)
3. COLMAP conversion (`convert.py`, tuned settings + largest-model auto-select already baked in)
4. Training (`train.py`, `--eval`)
5. A text QC report (`qc_report.txt` next to the trained model): frames extracted, blur stats,
   % poses registered (with an automatic warning below the 90% target), test PSNR, total wall-clock
   time, and where to find the model to view it

**Validated on `DemoVideo.mp4` end-to-end as a true single command:** 256/289 frames registered
(88.6%, matching the earlier manual run), Test PSNR 28.99 at 7,000 iterations, 4.8 minutes total
wall-clock time (extraction + COLMAP + training). The auto-generated warning correctly flagged the
sub-90% registration rate without any manual log inspection needed.

### Day 3 — Pose estimation tuning

**Tasks:** ~~Adjust COLMAP feature matcher settings for low-texture indoor scenes.~~ **Core tuning
already found and applied during Day 1** (see Day 1 log): `--Mapper.init_min_tri_angle=4` and
`--Mapper.init_min_num_inliers=50` (down from COLMAP defaults 16/100), plus auto-selecting the largest
reconstruction when COLMAP splits into multiple disconnected models — both are now baked into
`convert.py` as defaults and validated on two different real videos (88.6% and 99.2% registration).
Remaining Day 3 work: test on 2-3 more room types to confirm the tuning generalizes further, and
consider whether the thresholds should adapt per-scene rather than being fixed constants.

**✅ Validation checkpoint:**
- Re-run pose estimation on a room that failed (or scored poorly) on Day 1's default settings
- Record before/after % of poses solved across 2–3 room types in a small table
- **Pass** = COLMAP successfully solves camera poses for rooms that failed on default settings
  (**already achieved twice** — 1% → 88.6% and a clean 99.2% first-try; remaining work is breadth of
  testing, not finding the fix)

> **Buffer:** if COLMAP pose estimation fails repeatedly on a particular room type (very common with
> plain white walls), budget an extra day here. This is the most likely bottleneck — everything else
> is comparatively predictable scripting work.

### Day 4 — Auto-config refinements

*(Rescoped 2026-08-06 — the entry-point script and a basic QC report generator were already built
during Day 2 (`run_pipeline.py`/`.bat`) and validated end-to-end. Day 4 is now specifically about
making the auto-config smarter, not building the orchestration from scratch.)*

**Refinement ideas identified 2026-08-06 (not yet built — to test/prioritize):**

1. **Auto-scale iteration count to scene size.** `--iterations` is currently a fixed default (30000)
   regardless of scene. A close-range object scan (small, tight point cloud) likely converges before
   that; a large multi-room walkthrough might need more. Scale off point count / scene bounding-box
   extent after COLMAP runs, instead of one constant for every scene.
2. **Auto-retry on low registration**, instead of just warning. The QC report already flags <90%
   registration (validated: it correctly caught the 88.6% case). Next step: automatically re-run
   COLMAP with an even more relaxed `init_min_tri_angle`, or bump extraction fps and retry, rather
   than requiring the same manual diagnosis done by hand on Day 1.
3. **Adaptive frame extraction rate.** Fixed 5fps worked for both test videos, but a fast pan vs. a
   slow deliberate walk have different actual overlap needs. Measure frame-to-frame motion (optical
   flow or simple pixel diff) and pick fps automatically instead of a flat default.
4. **Upgrade the QC report into a real quality score.** Currently: registration % + blur stats + test
   PSNR, reported separately. Fold in COLMAP's reprojection error too and combine into one pass/fail
   signal, matching the original plan's "output quality score" deliverable.
5. **Room-size presets** (bedroom/living room/kitchen). Adjust densification thresholds/target
   resolution based on estimated room size from the point cloud extent, rather than one training
   config for every scene size.
6. **Act on the blur data, not just report it.** Blur scores are already computed per-frame
   (`run_pipeline.py`'s Stage 2b) but only logged. Could optionally auto-drop the worst outlier-blurry
   frames if doing so doesn't hurt overlap.

**Prioritization note:** #1 and #2 are the highest-value and most groundable right now — they
directly address problems we hit by hand this session (fixed iteration count, manual registration
diagnosis). #3/#5/#6 need more varied test data (different room sizes, motion styles) to tune well,
so they're lower priority until more real scenes have been run through the pipeline.

**#1 + #2 built and tested (2026-08-08):**
- `convert.py` now accepts `--init_min_tri_angle` / `--init_min_num_inliers` (still defaulting to the
  validated 4 / 50) and a `--skip_feature_matching` flag that reuses the already-extracted COLMAP
  database but re-runs the mapper — needed so retries don't redo the expensive feature
  extraction/matching step every time
- `run_pipeline.py` now retries COLMAP up to twice with progressively relaxed thresholds
  (`(2.0, 30)` then `(1.0, 15)`) whenever registration lands under 90%, and auto-scales
  `--iterations` from the final registered-frame count (`<150` → 15k, `150-350` → 30k, `>350` → 45k)
  unless `--iterations` is passed explicitly
- **Test result on `DemoVideo.mp4` (the 88.6% scene):** the retry mechanism ran correctly — 3 logged
  attempts, each reusing cached features via `--skip_feature_matching` — but **all 3 landed on the
  identical 256/289 (88.6%)**. Auto-iterations correctly classified 256 as "medium" → 30k, and
  training proceeded normally (Test PSNR 30.59).
- **This is a real, useful finding, not a failed feature:** it confirms the 33 unregistered frames in
  this video have a genuine parallax ceiling — no amount of threshold relaxation recovers frames that
  truly lack enough camera translation relative to every other frame. Threshold relaxation alone
  can't manufacture parallax that isn't there.
- **Implication for #3 (adaptive extraction rate):** since threshold retries hit a wall here, a
  denser or differently-spaced frame extraction (which changes *which* frame pairs exist to compare,
  not just how strict the comparison is) is a more promising next lever than further threshold
  tuning for scenes stuck like this one. Bumps #3 up in priority for the next round of refinement.
- **Cost of the retry-that-didn't-help:** added ~2 extra COLMAP mapper passes to the total run
  (15.6 min total vs. the earlier single-attempt run's comparable time) — acceptable for now, but
  worth keeping in mind if retry counts increase later.

**#3 (adaptive extraction rate) built and tested (2026-08-08) — result: hypothesis refuted, but
still useful:**
- Added `measure_motion_rate()` (grayscale frame-difference sampling via OpenCV) and `adaptive_fps()`,
  calibrated against `DemoVideo2.mp4` (99.2% registration @ 5fps, `motion_per_second=0.212`) as the
  reference point. `--fps` is now optional/auto by default.
- **Test on `DemoVideo.mp4`:** measured motion_per_second=0.268 (higher than reference) → correctly
  auto-scaled to **6.3fps** (364 frames, up from 289 at the fixed 5fps default).
- **Result: registration stayed at essentially the same percentage — 322/364 (88.5%) vs. the earlier
  256/289 (88.6%).** This refutes the hypothesis from the #1+#2 test: denser sampling did *not*
  recover the "stuck" frames. Since the proportion held constant even with ~26% more frames, the
  real bottleneck is more likely a **specific segment of the video** where the camera pauses or pans
  without translating (a structural capture problem at that moment), not an extraction-density
  problem across the whole video.
- **Silver lining:** more absolute registered frames (322 vs 256) and a training PSNR improvement
  (31.25 vs 30.59 at 30k) — so adaptive fps isn't harmful and plausibly still helps in cases where
  the bottleneck genuinely is sampling density, just not this specific one. Cost: longer total
  pipeline time (21.2 min vs 15.6 min) from more frames + retries.
- **Follow-on fix:** since two separate tests now show identical registration counts across all
  three relaxation tiers, added an early-exit to the retry loop — if a retry produces the exact same
  registered count as the previous attempt, stop immediately instead of running the remaining tiers.
  Saves real time on structurally-stuck scenes without giving up the retry mechanism for cases where
  it might still help.
- **Updated conclusion:** "physically walk through the space" (Section 4.3) is confirmed as the
  dominant lever by process of elimination — neither threshold relaxation (#2) nor denser sampling
  (#3) moved this particular video's registration ceiling, which points at capture behavior during
  specific moments of the walkthrough rather than anything tunable in the pipeline.

**#4 (real quality score) and #6 (act on blur data) built and tested (2026-08-08):**
- `get_reprojection_error()`: parses COLMAP's `model_analyzer` output directly (`Mean reprojection
  error: X px`) — simple, reliable, no need to hand-parse binary model files.
- `compute_quality_score()`: combines registration % (40%), reprojection error (25%, normalized
  against the plan's own stated ~2px acceptable ceiling), blur median (15%), and test PSNR (20%,
  normalized against the ~24-33 range observed so far) into one 0-100 score with a PASS / NEEDS
  REVIEW verdict at 70. Explicitly labeled in the report as an uncalibrated first-pass heuristic.
- `drop_unusable_frames()`: moves (never deletes) frames with blur score < 5.0 — a deliberately
  conservative absolute floor (near-zero Laplacian variance = essentially featureless), not a
  percentile cut, so it doesn't worsen an already-marginal overlap situation.
- **Tested end-to-end on `DemoVideo2.mp4`, no crashes** across all three new pieces. Blur-drop
  correctly found nothing bad enough to drop (min score 5.9, just above the 5.0 floor).
- **Real finding: the blur-median warning threshold (50) doesn't correlate well with final quality.**
  This video's median blur score was 31.9 — below the warning threshold, flagged as "may be too
  blurry" — yet it's the **best-performing video all session** (99.2% registration, 30k PSNR 32.92,
  visibly sharp renders). Manually verified the quality-score formula still lands correctly on this
  video when given its real 30k PSNR (73.3/100, PASS) rather than the smoke test's artificially low
  200-iteration PSNR — so the formula itself checks out, but **the standalone blur-median warning
  threshold needs recalibrating or dropping**; a close-up scan can have naturally lower Laplacian
  variance (shallow depth of field, out-of-frame background) without actually being a bad capture.
  Left as-is for now (flagged, not removed) since only 2 data points isn't enough to pick a better
  threshold confidently.
- **#5 (room-size presets) deliberately not built yet** — every scene tested so far falls in a
  narrow band (150-390 registered frames, single rooms/objects), not enough size variety to derive
  presets that would mean anything. Revisit once a genuinely large multi-room scene has been run
  through the pipeline.

### Day 5 (early) — real RealEstate10k video test (2026-08-08)

Sourced a real test video via [RealEstate10k](https://google.github.io/realestate10k/) (Google
Research, camera-trajectory metadata is CC BY 4.0): extracted a sample entry's YouTube video ID,
downloaded the video with `yt-dlp` (public, non-commercial testing use — the metadata license doesn't
cover the underlying video, so this is for internal pipeline validation only, not client-facing demo
material). Video: **"505 Corte Madera Ave, Corte Madera CA"** — a real real-estate listing walkthrough,
1280x720, 217s (3.6 min), covering a full property rather than one room.

- Ran the full one-command pipeline (`run_pipeline.bat`) with all auto-scaling enabled.
- Auto-extracted 999 frames at 4.6fps (adaptive, motion-scaled).
- **COLMAP registration was poor and expensive:** attempt 1 (defaults) 29.6% (295/996, 46 min),
  attempt 2 (relaxed) **17.9% — worse than attempt 1**, attempt 3 (most relaxed) 26.0%. Total COLMAP
  time alone: ~140 minutes. Total pipeline time: **149.7 minutes**.
- **Real bug found and fixed:** the retry loop was keeping whichever attempt ran *last*, not the
  *best* one — so this run trained on attempt 3's 26.0% even though attempt 1's 29.6% was better.
  Fixed: `run_pipeline.py` now tracks the best attempt across all retries and restores it (one more
  COLMAP pass) before training if a later retry did worse. See FINDINGS.md. This fix landed after
  this specific run completed, so its 26.0%/259-image result technically understates what a rerun
  would now achieve (~29.6%/295) — re-running to confirm costs another ~2.5 hours, TBD whether that's
  worth it just to verify already-sound logic.
- **Tested and disproved a hypothesis in the process:** suspected editing cuts between rooms (common
  in professionally-edited listing videos) might explain the poor registration. Checked directly with
  `ffmpeg`'s scene-detection filter (`select='gt(scene,0.1)'`) — found no dense cutting, just one
  cluster of motion around 27-28s and a single isolated detection at 176s in the 217s video. This is
  mostly one continuous take. **Conclusion: the poor registration is more likely explained by the
  sheer scale/complexity of a full multi-room property (996 frames) than by video editing** — more
  opportunity for a weak-parallax segment to exist somewhere across 3.6 minutes, and more repetitive
  textures across similar rooms creating match ambiguity in a much larger search space than our
  single-room tests.
- **Result: PSNR 21.73 (30k, auto-scaled to "medium" tier off the 259 registered count), reprojection
  error 0.670px, quality score 44.3/100 (NEEDS REVIEW).** Worse than every single-room/object scene
  tested this session (24-33 PSNR range) — consistent with a genuinely harder, larger scene.
- **Practical implication for the real product:** a whole-property walkthrough video in one take is
  meaningfully harder for the current pipeline than per-room video. Worth considering whether the
  pipeline should expect/require **one video per room** (matching how real estate photography is
  already organized) rather than one continuous whole-property walkthrough, at least until room-size
  presets (#5) and possibly per-segment reconstruction are built out.

### Day 5 — office walkthrough (edited) and car scan (2026-08-11)

**`Demoofficeyt1.mp4`** (user-sourced from YouTube, manually trimmed to remove the creator's static
intro/outro before feeding in): 1920x1080, 10.6s, 319 frames.
- Auto-scaled to 7.3fps (higher motion detected) → 78 frames.
- **Result: 78/78 registered (100%) — best registration of any test this session, first attempt, no
  retries needed.** 15k iterations (auto-scaled small-scene tier), Test PSNR 28.85, reprojection
  error 0.791px, **quality score 76.2/100 (PASS)**. Total time 12.0 min.
- **Confirms the length lesson from the RealEstate10k test, inverted:** a short, cleanly-edited clip
  with no dead/low-parallax padding outperformed a much longer video with more content but more
  low-value segments. Length isn't the lever - coverage quality per second is. User's manual edit
  (cutting the creator's padding) directly caused the clean result.

**`tryialcar3d.mp4`** (car scan, user-sourced): 1890x922, 77.7s, 2331 frames.
- Motion measured very low (0.070 motion/sec vs. 0.212 reference) → `adaptive_fps()` clamped to its
  2.0fps floor → 155 frames.
- **Result: poor — final 11/155 registered (7.1%), quality score 37.3/100 (NEEDS REVIEW).**
- **Two new findings from this run (full detail in FINDINGS.md):**
  1. **COLMAP's mapper isn't fully deterministic.** Attempt 1 (defaults) registered 19/155; the
     "restore best" logic later re-ran COLMAP with those *exact same settings* and got 11/155 instead
     - a different result from identical parameters, due to RANSAC/initial-pair-search randomness in
     COLMAP's incremental SfM. The retry system's "restore best by re-running with the same
     thresholds" assumption doesn't fully hold. Not yet fixed - should cache the actual best sparse
     model directory instead of re-invoking COLMAP.
  2. **Very slow/low-motion capture (e.g. a wide slow circle around an object) reads as "low motion"
     to `adaptive_fps()` and gets extracted sparsely, but can still be low-parallax in practice** -
     a related but distinct failure mode from "panning in place," possibly needing a different fix.

### Day 5 — DemoVideo3.MOV, best result yet (2026-08-12)

Real iPhone footage (4K/3840x2160, 60fps, 43.2s, HEVC) - the highest-resolution source tested all
session, and the first genuine iPhone capture (vs. earlier Android/unknown-source clips).

- Auto-scaled to 4.4fps -> 190 frames; 12 dropped as unusable (blur < 5.0) -> 178 fed to COLMAP.
- **Result: 178/178 registered (100%), first attempt, no retries.** 30k iterations (auto-scaled
  medium tier), **Test PSNR 33.0, reprojection error 1.077px, quality score 71.0/100 (PASS)**.
  Rendered comparison against a held-out frame (a handbag on a textured rug) is close to
  indistinguishable from ground truth - fine texture (chevron rug weave), hardware, and material
  detail all reconstructed accurately. Best visual result of the whole session.
- **Confirms (a third time) that the blur-median warning threshold is unreliable**: fired here
  (median 14.4, well under 50) on what turned out to be the sharpest, highest-quality result all
  session. Reinforces the FINDINGS.md note that this specific warning shouldn't be trusted standalone
  - registration % and PSNR are the metrics actually predicting outcome quality, not this one.
- **Practical conclusion:** an ordinary iPhone, held and walked normally with the technique already
  established (continuous motion, trimmed dead footage), produces a genuinely client-presentable
  result without any special hardware (no LiDAR needed, confirmed - this was a standard video
  capture). Hardware was never the actual bottleneck this session; capture technique was.

### Day 5 — full-resolution training test (2026-08-12)

Tested whether training at native 4K (`--resolution 1`) instead of the default auto-downscale
(anything >1.6K width gets rescaled) would improve the `demovideo3` handbag scan, since the source
video is genuine 4K and the default behavior throws away most of that resolution before training
even starts.

- **Result: not a clear win.** Full-res took **2h26m** vs. 21 min downscaled (~7x longer) and Test
  PSNR came out slightly *lower* (32.36 vs. 33.00) - though PSNR isn't directly comparable across
  output resolutions (more fine detail scored at 4K tends to pull raw PSNR down even at equal or
  better real quality, so "lower" doesn't necessarily mean "worse").
- **Visual comparison confirms it's a wash, not a clear improvement**: rendered a held-out frame at
  both resolutions - the full-res version does capture the leather's fine ribbed texture with real
  fidelity, but side-by-side it's not a dramatic improvement over the already-good downscaled result.
- **Conclusion: the downscaled (1.6K) training was already close to this footage's real effective
  detail ceiling.** The bottleneck for further quality isn't training resolution - it's the same
  capture-coverage/sharpness factors identified throughout this session. Training resolution is not
  a lever worth the 7x time cost for this kind of scene; better spent on capture technique (angle
  variety, lighting) or a genuinely sharper/steadier source recording.

### Day 5 — DemoVideo4.MOV, VRAM thrashing on the largest scene yet (2026-08-13/14)

Tested a much larger video (4K/60fps, 2m3s, 1.18GB - the largest all session). COLMAP actually did
very well: **704/750 frames registered (93.9%) on the first attempt, no retries needed** - the best
raw registration count of any scene tested. This pushed the scene into the auto-iteration "large"
tier (>350 registered -> 45,000 iterations) for the first time ever - previously only validated on
medium-tier scenes (256, 390 registered).

- Training initialized **186,314 Gaussians** (previous max: 136,029) and then silently stalled after
  densification began growing that further. Left running, it consumed **over 24 hours** with
  `nvidia-smi` showing "100% utilization" the whole time.
- **Root-caused correctly, not just guessed:** power draw was only 134W and temperature 47°C -
  genuine heavy compute on this GPU draws 400-500+W. That gap revealed the GPU was thrashing on VRAM
  allocation (32,029/32,607 MiB used, RTX 5090's full 32GB), not doing real work, despite the
  misleading 100% utilization reading.
- Killed the process; VRAM immediately released back to 670MB, confirming it wasn't a real crash,
  just resource exhaustion.
- **Real gap identified:** `auto_iterations()` only considers registered-frame count, with zero
  awareness of resulting Gaussian scale or available VRAM - the exact risk flagged (but not yet
  built for) back when refinement #1 was first implemented. This is the first scene that actually
  triggered it. See FINDINGS.md for the full diagnosis and mitigation notes.
- **Practical lesson for future large-scene runs:** check GPU **power draw**, not just utilization %,
  to tell whether a long-running training job is actually progressing or silently stuck. Also: don't
  leave very large scenes training unattended overnight without a check-in until this gap is fixed.

### Day 5 — DemoVideo4 resolved: found the actual resolution ceiling (2026-08-17/18)

Root-caused the repeated thrashing: this scene contains reflective stainless steel appliances and a
large, highly detailed decorative poster - both well-documented pain points for Gaussian Splatting
(specular surfaces and high-frequency texture both drive excessive Gaussian proliferation). Tested a
sequence of fixes directly rather than guessing once and hoping:

1. Default settings (366 frames, ~1.6K auto-res, default densify threshold): thrashed again.
2. `--resolution 1024` + `--densify_grad_threshold 0.0005`: **worked** - 14 min, 105,117 initial
   Gaussians, Test PSNR 27.57. First successful completion on this video after 3 prior failed/killed
   attempts.
3. Same settings but `--resolution 2048`: **thrashed again** - only 2.6% done after ~20 hours, log
   itself confirmed 79-85 sec/iteration (~3,000x slower than the 1K run's ~0.03 sec/iteration).

**Conclusion: this scene has a real VRAM cliff between 1024px and 2048px training width** - scene-
dependent, not a fixed constant, driven by the reflective/high-detail content. `--resolution` accepts
an arbitrary target pixel width (not just 1/2/4/8), making it a cheap, precise tool to search for a
problem scene's actual ceiling. Full detail and evidence in FINDINGS.md.

**Practical takeaway for the pipeline going forward:** for scenes suspected of being unusually
complex (reflective materials, dense fine texture), test at a conservative resolution first (e.g.
1K) rather than defaulting straight to the ~1.6K auto-downscale - a working lower-resolution result
beats an unbounded thrashing risk at "default" settings.

### Day 5 — automated the fix: VRAM-thrashing guard built into the pipeline (2026-08-18)

Rather than leaving this as a manual playbook (notice idle GPU -> check power draw -> kill -> retry
at lower resolution), built it directly into `run_pipeline.py`: `train_with_thrashing_guard()`
watches training's real-time per-iteration pace and automatically kills + retries through the
validated escalation ladder (defaults -> 2048px -> 1024px -> 512px, with progressively relaxed
densification) if sustained thrashing is detected. Every attempt is logged in the QC report.

- Detection requires **two consecutive** slow checkpoints, not one spike, specifically to avoid
  false-killing a run that's just in a temporarily slow densification burst (the full-4K run earlier
  this session had individual slow patches like this while still finishing successfully in 2h26m).
- **Not yet re-validated end-to-end** - this session ran out of fresh thrashing scenes to confirm it
  against. Thresholds are a reasoned first pass from two real data points (this scene's normal ~0.03
  sec/it, legitimately-slow-but-working ~0.29 sec/it, and confirmed-thrashing 79-85 sec/it), not
  proven robust yet. Next scene that's suspected of being "hard" (reflective/highly detailed) is a
  good candidate to validate this against for real.
- This closes the loop on the entire VRAM saga from this session: found (DemoVideo4, 3 failed manual
  attempts) -> root-caused (scene content + resolution, not just frame count) -> fixed manually
  (1K + relaxed densify) -> now automated so future scenes don't need a repeat of this multi-day
  debugging cycle.

**✅ Validation checkpoint:**
- Run the one-command script on a fresh, never-before-seen room video, start to finish, with zero
  manual intervention
- Confirm the QC report's numbers match what you'd expect from eyeballing the point cloud (e.g. it
  doesn't claim good coverage on a scene that's visibly sparse)
- For whichever refinements get built: confirm they measurably improve on the fixed-default behavior
  on at least one real test video (e.g. auto-scaled iterations actually save time on a small scene
  without hurting PSNR, or auto-retry actually recovers a low-registration run without manual steps)
- **Pass (already achieved for the base script)** = one command takes a raw video file and produces a
  trained `.ply` plus a QC report, no manual steps (validated 2026-08-06, Day 2)

### Day 5 — Validation + documentation

**Tasks:** Run the full pipeline on 3–4 different rooms end-to-end. Record before/after (manual vs.
automated) time and quality. Write README + short case-study writeup with screenshots.

**✅ Validation checkpoint (this day *is* the full validation pass):**
Build a simple pass/fail table as you go:

| Room | Poses solved % | Training completed (Y/N) | QC score | Visual spot-check (Y/N) |
|---|---|---|---|---|
| Room 1 | | | | |
| Room 2 | | | | |
| Room 3 | | | | |
| Room 4 | | | | |

- **Pass** = you can show a clear before/after comparison and explain every design decision confidently

---

## 6. Deliverables (what you'll actually have at the end)

- A GitHub repo: orchestration script + config presets + README explaining the pipeline and design decisions
- A before/after comparison: manual multi-step process vs. your one-command pipeline, with time saved
- 3–4 trained 3D scenes from real walkthrough videos as demo outputs
- A short QC report sample showing how failed reconstructions get flagged automatically
- **A validation log / checkpoint results per day** — the pass/fail table from Day 5 plus notes from
  each day's checkpoint, showing the pipeline was verified incrementally rather than only at the end
- A one-paragraph case study written for LinkedIn / portfolio, plus a longer version for your resume/portfolio site

---

## 7. How To Talk About This In Interviews / Client Calls

**If asked "did you build 3D Gaussian Splatting yourself?"**
> "No — I used the official reference implementation from the original paper authors (Kerbl et al.,
> 2023). My contribution is the automated pipeline around it: turning a plain walkthrough video into a
> trained scene, handling camera pose estimation failures in low-texture and low-parallax footage —
> problems the base repo doesn't solve out of the box."

**If asked "what was the hardest part?"**
> "Getting COLMAP to reliably solve camera poses from real handheld walkthrough video — it turns out
> people pan the camera in place more than they physically walk, which starves the reconstruction of
> the parallax it needs even when feature matching itself is working fine. I found that by querying
> COLMAP's own match database directly instead of guessing from log output, then tuned the mapper's
> initialization thresholds to fix it — took registration from about 1% of frames to 88-99% across two
> different test videos."

**If asked "why video instead of photos?"**
> "I tested both. A real 20-photo set from a professional real estate shoot failed — only 4 of 20
> images could be reconstructed, because the photos were a handful of establishing shots, not an
> overlapping sequence. Asking photographers to shoot photogrammetry-style overlapping stills isn't
> realistic. Video solves that: consecutive frames naturally overlap, and 'walk through the room
> recording video' is a much easier instruction to give than 'take 60+ overlapping photos.'"

**If asked "why does this matter commercially?"**
> "Right now getting from raw walkthrough video to a usable 3D scene takes manual, technical steps that
> most real estate teams can't do themselves. This pipeline collapses that into one command, which is
> the necessary foundation before you can offer something like automated virtual staging at scale."

---

## 8. What Comes Next

| Stage | What it adds | Depends on |
|---|---|---|
| Option B — Web viewer export | Client-shareable link / embeddable 3D tour, no app needed | Clean scenes from this pipeline |
| Option C — Gaussian Grouping virtual staging | Furniture segmentation, removal, and re-staging | Clean scenes from this pipeline |

*Reference base repo: [github.com/graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)
— "3D Gaussian Splatting for Real-Time Radiance Field Rendering," Kerbl, Kopanas, Leimkühler,
Drettakis, ACM TOG 2023.*
