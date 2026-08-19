# Findings & Fixes Log

Quick-reference technical findings from building this pipeline. For the day-by-day narrative and
progress tracking, see [real_estate_3dgs_pipeline_project_plan.md](real_estate_3dgs_pipeline_project_plan.md).
This doc is the "if you hit this error / question again, here's what we know" reference.

---

## Environment & build

**RTX 5090 / Blackwell requires CUDA Toolkit 12.8+**
The repo's own `environment.yml` targets Python 3.7 / PyTorch 1.12 / CUDA 11.6 — none of which support
sm_120 (Blackwell). Installed CUDA Toolkit 12.8 instead, matched exactly to `torch.version.cuda`
(`real_estate_seg` has torch 2.11.0+cu128).

**`nvcc` missing even with a CUDA-enabled torch install**
`torch 2.11.0+cu128` only ships the CUDA *runtime* libraries, not the compiler. Installed
`cuda-toolkit=12.8` via conda, scoped inside `real_estate_seg` (not system-wide):
```
conda install -n real_estate_seg --override-channels -c nvidia -c conda-forge cuda-toolkit=12.8
```
(`conda-forge` needed too, for the `vs2015_runtime` dependency.)

**Nested `cmd /c "..."` from PowerShell mangles paths with `(x86)`**
Chaining `vcvarsall.bat` through multiple layers of quoted `cmd /c` calls causes spurious
"Access is denied" errors when nvcc spawns `cl.exe`. Fix: write a standalone `.bat` script
(`vcvarsall x64` → set env vars → run the actual command) and execute that directly instead of
nesting shell invocations.

**`error C2872: 'std': ambiguous symbol` in `torch/csrc/dynamo/compiled_autograd.h`**
Known upstream PyTorch bug on Windows for torch >2.8.0
([pytorch#173232](https://github.com/pytorch/pytorch/issues/173232),
[pytorch#166123](https://github.com/pytorch/pytorch/issues/166123)). PyTorch has its own guard for it
(`#if defined(_WIN32) && (defined(USE_CUDA)...)`, [pytorch#144707](https://github.com/pytorch/pytorch/pull/144707))
but it only activates when `USE_CUDA` is defined — true when PyTorch builds itself, not for third-party
extensions. **Fix:** add `-DUSE_CUDA` to `extra_compile_args` (`nvcc` and `cxx`) in the extension's
`setup.py`.

**`LNK1181: cannot open input file 'cudart.lib'`**
Conda's CUDA Toolkit package lays out libs flat at `Library\lib\*.lib`, not the `lib\x64\` layout
torch's Windows auto-detection expects. **Fix:** add explicit
`library_dirs=[os.path.join(os.environ["CUDA_HOME"], "lib")]` to the `CUDAExtension(...)` call.

**`error: invalid combination of type specifiers` / `bool char` in `CUDACachingAllocator.h`**
Windows SDK's `rpcndr.h` unconditionally does `#define small char` (legacy MIDL macro, no `#ifndef`
guard). This corrupts torch's own `StreamSegmentSize` constructor, which uses `small` as a parameter
name. **Fix:** renamed the parameter locally in the installed torch header (`small` → `is_small_arg`,
behavior-neutral one-line patch).

**Result:** all three CUDA extensions (`diff-gaussian-rasterization`, `simple-knn`, `fused-ssim`)
build and import cleanly in `real_estate_seg` with these five fixes applied.

---

## Real-time viewer (SIBR)

**Missing DLL errors launching `SIBR_gaussianViewer_app.exe`**
Two separate missing dependencies:
1. VC++ Redistributable not installed → installed `vc_redist.x64.exe` (official Microsoft installer)
2. `cudart64_12.dll` not found → copied it from
   `real_estate_seg\Library\bin\cudart64_12.dll` directly into `gaussian-splatting\viewers\bin\`
   (same-directory DLL search resolves it, no PATH/system changes needed)

**Default navigation is not mouse-look**
FPS navigator: `W A S D Q E` to move, `I K J L U O` to rotate — mouse does not look around by default.
Switch to **Trackball** mode from the floating menu for mouse-drag orbiting instead.

---

## COLMAP

**COLMAP 4.1.1 renamed CLI flags used by `convert.py`**
`--SiftExtraction.use_gpu` → `--FeatureExtraction.use_gpu`, `--SiftMatching.use_gpu` →
`--FeatureMatching.use_gpu` (COLMAP generalized these since it now supports non-SIFT feature types).
**Fixed** in `gaussian-splatting/convert.py`.

**Default `--Mapper.init_min_tri_angle=16°` is too strict for real estate walkthrough video**
Video-sourced frames (especially from someone panning a phone in place rather than walking) can have
excellent feature matches (verified via direct query of the COLMAP database's `two_view_geometries`
table — thousands of pairs, many with 100+ inliers) but still fail to initialize a reconstruction,
because there's not enough camera *translation* (parallax) between frames for triangulation, even
though there's plenty of rotation.

**Diagnosis method:** query the database directly rather than guessing from log text:
```python
import sqlite3
conn = sqlite3.connect("path/to/database.db")
c = conn.cursor()
c.execute("SELECT COUNT(*) FROM two_view_geometries WHERE config=3 AND rows > 100")
```
(`config=3` = valid uncalibrated/fundamental-matrix geometry; `config=6` = planar-or-panoramic i.e.
likely pure rotation; `config=0` = failed verification.)

**Fix:** lower the threshold — `--Mapper.init_min_tri_angle=4 --Mapper.init_min_num_inliers=50`
(defaults: 16 and 100). On a 289-frame test set this took registration from 3/289 (1%) to
256/289 (88.6%).

**Auto-scaled iterations don't account for VRAM — the "large" tier can silently thrash for 24+
hours instead of crashing cleanly.** `auto_iterations()` only looks at registered-frame count
(>350 -> 45k iterations), with no awareness of the resulting Gaussian/point-cloud scale or available
VRAM. Tested on `DemoVideo4.MOV` (704 registered frames, initialized 186,314 Gaussians - our highest
ever, vs. previous max 136,029): training silently stalled after densification began growing the
Gaussian count further, pinning VRAM at 32,029/32,607 MiB (RTX 5090's full 32GB) for **over 24 hours**
with near-zero real progress. Diagnosed via `nvidia-smi`: "100% utilization" was misleading -
power draw was only 134W and temperature 47°C (genuine heavy compute on this GPU draws 400-500+W and
runs much hotter), meaning the GPU was thrashing on memory allocation, not doing real work. PyTorch/
CUDA degraded into extreme slowness here rather than raising a clean OOM exception, which is worse
than crashing - a crash would have failed fast and been obvious; this wasted a full day before being
caught by directly checking power draw and temperature, not just utilization %.

**Fix status: not yet automated - documented here as a known gap.** Practical mitigation for now:
watch registered-frame count before committing to a long unattended `--iterations` run, and if a
scene is unusually large (many hundreds of registered frames, unusually high initial point count in
the "Number of points at initialisation" log line), treat GPU **power draw**, not just utilization %,
as the real signal of whether training is actually progressing. A proper fix would need the pipeline
to either check available VRAM before choosing the iteration tier, or reduce densification
aggressiveness (`--densify_grad_threshold`, `--densify_until_iter`) for large scenes to cap Gaussian
growth - neither implemented yet.

**Root cause narrowed down further: scene content (reflective surfaces + high-frequency texture),
and training *resolution* specifically, not just frame count.** `DemoVideo4.MOV`'s scene contains
reflective stainless steel appliances and a large, extremely detailed decorative poster - both
well-known pain points for Gaussian Splatting (specular surfaces violate the diffuse-surface
assumption and cause the optimizer to proliferate Gaussians trying to fake view-dependent
reflections; high-frequency texture needs many small Gaussians to represent sharply). Tested
directly:
- 366 registered frames, default resolution (~1.6K auto-downscale), default densify threshold:
  thrashed (same VRAM/power-draw signature as the 704-frame attempt).
- 366 frames, `--resolution 1024` (~1K width) + `--densify_grad_threshold 0.0005` (up from default
  0.0002): **worked cleanly** - 14 minutes total, 105,117 initial Gaussians, Test PSNR 27.57.
- Same frames, same densify threshold, `--resolution 2048` (~2K width): **thrashed again** - only
  790/30,000 iterations (2.6%) after ~20 hours, with the log itself confirming 79-85 seconds/iteration
  (vs. ~0.03 sec/iteration at 1K - roughly 3,000x slower per step) plus the same GPU signature
  (100% utilization, 127W power draw, 98% VRAM).
- **Conclusion: for this scene specifically, there's a real VRAM cliff somewhere between 1024px and
  2048px training width** - not a fixed constant, but scene-dependent (driven by reflective/
  high-frequency content), and resolution is at least as significant a lever as densification
  aggressiveness for controlling it. `--resolution` (an arbitrary target width, not just the 1/2/4/8
  presets - see `utils/camera_utils.py`'s `loadCam()`) is a cheap, precise way to search this ceiling
  for a problem scene before committing to a long run.

**Automated (2026-08-18): `run_pipeline.py` now detects and self-corrects this instead of requiring
a human to notice the GPU looks idle.** `train_with_thrashing_guard()` watches train.py's own
progress output in real time, computing actual per-iteration pace from wall-clock time (not trusting
tqdm's self-reported rate). If pace exceeds `THRASH_SEC_PER_ITER=2.0` sec/it for two consecutive
checkpoints (100 iterations apart, starting after iteration 200 to skip startup noise) - well above
the ~0.03-0.29 sec/it range seen on both normal and legitimately-slow-but-working runs, and well
below the 79-85 sec/it confirmed-thrashing case - it kills that attempt and retries through the
escalation ladder validated on this exact scene (defaults -> 2048px -> 1024px -> 512px, with
`densify_grad_threshold` relaxed at each step down). Every attempt is logged in the QC report. Not
yet re-validated end-to-end on a fresh thrashing scene (this session ran out of new problem scenes to
test it against) - the detection thresholds are a reasoned first pass from two data points, not
proven robust across many scenes. Watch for false positives (killing a legitimately slow-but-working
run) or false negatives (missing a slower-onset thrashing pattern) as more scenes are run through it.

**Threshold relaxation has a ceiling — it can't manufacture parallax that isn't there.** Built an
auto-retry into `run_pipeline.py` that progressively relaxes `init_min_tri_angle`/`init_min_num_inliers`
when registration is under 90%. On one test video (256/289, 88.6%), all three attempts (defaults, then
two looser tiers) landed on the *identical* result. The remaining unregistered frames genuinely lack
enough camera translation relative to every other frame — no threshold tuning fixes that, only a
different set of frame pairs to compare (e.g. a different extraction rate/spacing) has a chance to.
Don't expect threshold-relaxation retries to rescue a fundamentally low-parallax capture.

**Denser frame extraction doesn't fix it either — same evidence, different lever.** Built
`adaptive_fps()` (scales extraction rate to measured video motion, calibrated against the one video
that hit 99.2% registration at 5fps) expecting that a faster-moving video just needed denser sampling.
Tested on the 88.6%-ceiling video: motion-scaled extraction went from 5fps/289 frames to 6.3fps/364
frames — and registration landed at the *same percentage* (88.5% vs 88.6%), just scaled with more
frames. This rules out extraction density as the bottleneck for this video: if it were purely a
density problem, more frames should have recovered a meaningfully higher percentage, not landed on
the same ratio. The real cause is more likely a specific segment of the walkthrough where the camera
pauses or pans without translating — a capture-behavior problem at that moment, not something any
pipeline parameter fixes. **Practical implication:** don't spend more engineering effort chasing
parameter tuning for a stuck scene past this point — the fix is a better capture (walk continuously,
don't stop and pan), not a smarter pipeline.

**Relaxing thresholds further is not monotonically better — a retry can score *worse* than the
attempt before it.** Found on a real 996-frame multi-room property walkthrough (RealEstate10k sample,
see plan Day 5 log): attempt 1 (defaults) registered 29.6%, attempt 2 (more relaxed) registered only
17.9% — worse, not better or the same. Likely cause: a looser triangulation-angle threshold lets the
incremental solver accept a weaker initial image pair and chase a worse reconstruction path rather
than the same one with more tolerance. **Fix:** `run_pipeline.py`'s retry loop now tracks the best
registered count seen across all attempts (not just the last one tried) and re-runs COLMAP with
those best-known thresholds before training, if the final attempt wasn't actually the best. Without
this, the pipeline would silently train on whatever the last retry produced, even when an earlier
attempt was strictly better.

**Follow-up gap found (2026-08-11): COLMAP's mapper is not fully deterministic, so "restore best" can
still land on a worse result than the attempt it's restoring.** On a car-scan video (`tryialcar3d.mp4`),
attempt 1 (defaults) registered 19/155 images; after later attempts scored worse (2/155 each) and the
"restore best" logic re-ran COLMAP with attempt 1's exact settings, it landed on only 11/155 - a
different result from identical parameters. Root cause: COLMAP's incremental SfM involves RANSAC
sampling and heuristic initial-pair search, both of which have real run-to-run randomness. **Implication:**
re-running with the same thresholds is not guaranteed to reproduce the same registration count, so
"restore best" should ideally cache the actual sparse model directory from the best attempt rather than
re-invoking COLMAP with the same settings and hoping for the same outcome.

**Fixed (2026-08-11):** `run_pipeline.py` now snapshots `images/` + `sparse/` (convert.py's final
undistorted output) to `_best_attempt_snapshot/` whenever an attempt becomes the new best, and
restores by copying that snapshot back rather than re-invoking COLMAP. Verified on a re-run of the
same car video: "Restored best attempt's saved output" now exactly matches the original best attempt's
registered count (11/155 both times), where the old re-run approach had landed on a different number
(11 vs. the original 19) from identical settings.

**Low-motion scenes (object scans, slow circling) auto-scale to the fps floor and can still fail.**
`tryialcar3d.mp4` measured only 0.070 motion/sec (vs. the 0.212 reference), so `adaptive_fps()` clamped
to its 2.0fps minimum - correctly recognizing very little frame-to-frame change, but 155 frames at 2fps
over 77.7s still only registered 7-12%. Slow, deliberate motion (e.g. walking a wide slow circle around
a car) can still be low-parallax in absolute terms even though it reads as "low motion" rather than
"panning in place" - the two failure modes look similar to `adaptive_fps()` but may need different fixes.

**The blur-median "may be too blurry" warning threshold doesn't actually predict final quality.**
`run_pipeline.py` warns when a video's median Laplacian-variance blur score is under 50. The
best-performing video all session (`DemoVideo2.mp4`: 99.2% registration, 30k PSNR 32.92, visibly sharp
renders) has a median blur score of 31.9 — comfortably under that threshold, triggering a false "may be
too blurry" warning. Likely explanation: it's a close-up scan with a naturally shallower effective
depth of field (background falls out of focus), which lowers the Laplacian-variance score without
actually being a bad capture the way camera-shake blur is. The combined quality-score formula
(`compute_quality_score()`) still lands correctly on this video when given its real PSNR (73.3/100,
PASS) since PSNR and registration dominate the weighting — but the standalone blur-median warning
should not be trusted as a strong signal on its own. Left in place (not removed) since only 2 real
videos isn't enough evidence to pick a better threshold or replace the metric entirely.

**Action item for Day 3:** this should become one of the pipeline's auto-tuned/relaxed COLMAP defaults
for real estate content generally, not a one-off manual fix. **Update:** now baked into
`convert.py`'s default `mapper_cmd` (`--Mapper.init_min_tri_angle=4 --Mapper.init_min_num_inliers=50`).

**`convert.py` blindly undistorts `sparse/0`, which isn't always the largest reconstruction**
When COLMAP's mapper can't chain every image into one model, it writes multiple disconnected
reconstructions to `distorted/sparse/0`, `distorted/sparse/1`, etc. — numbered in the order found, not
by size. On a 393-frame test set, `sparse/0` had only 2 images while `sparse/1` had 390 (99.2%) —
`convert.py`'s stock undistortion step would have silently used the near-empty 2-image model.
**Fix:** patched `convert.py` to read the registered-image count directly from each model's
`images.bin` header (`struct.unpack("<Q", f.read(8))[0]`) and undistort the largest one automatically.
This matters a lot for automation — a silent wrong-model pick would otherwise produce a valid-looking
but near-useless training run with no obvious error.

---

## Capture methodology (not a pipeline bug, but blocks results either way)

**Minimum requirement (from the plan, Section 4.3): 40-150+ photos per room, 60-80% overlap between
consecutive frames.**

**Distinct-vantage-point stills fail regardless of feature quality.** Tested a real 20-photo
professionally-shot enfused set (`Bear_*`, 6192×4128): features were excellent
(4,777-13,112 SIFT/image) but only 4/20 images registered. Root cause: the photos were shot as a
handful of establishing shots (typical real estate listing photography), not an overlapping walkthrough
— there just isn't enough shared field-of-view between frames to chain them, no matter how much texture
each individual photo has.

**Video walkthroughs are a viable, more standardizable input mode** — extracting frames from a video
(1 frame every N frames) naturally gives high overlap, and "walk slowly through each room recording
video" is a much easier capture instruction to give a real estate photographer/agent than "take 60+
overlapping stills." Caveat: needs *actual walking* (translation), not just panning in place — see the
COLMAP tuning finding above for what happens when that's not the case.

**Video resolution/sharpness directly caps output quality.** A 720p video with in-camera motion blur
will train a blurrier model than sharp high-res stills, regardless of iteration count — Gaussian
Splatting can't reconstruct detail that was never captured in the source frames. If output quality
matters, source video resolution and shutter speed matter more than pipeline tuning.

**Input format:** the pipeline (COLMAP + 3DGS) only reads standard 8-bit image formats. Feed it
HDR-enfused/tone-mapped JPEG/PNG/TIFF — never RAW or floating-point HDR files directly.
