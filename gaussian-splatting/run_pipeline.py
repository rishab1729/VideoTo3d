"""
One-command pipeline: real estate walkthrough video -> trained 3D Gaussian Splatting scene.

    python run_pipeline.py --video path\to\walkthrough.mp4 --name living_room

Wraps the steps validated manually during Day 1 (see FINDINGS.md / the plan doc's Day 1 log):
extract frames at a walking-pace-appropriate rate -> COLMAP (with the tuned, relaxed mapper
thresholds already baked into convert.py) -> train.py -> a short text QC report.
"""
import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_COLMAP = r"C:\External Programs\COLMAP\bin\colmap.exe"


def run(cmd, log_path=None):
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for line in proc.stdout:
        lines.append(line)
        # progress bars are useless in a log file / spam the console - skip them
        if "Training progress:" not in line and "Rendering progress:" not in line:
            print(line, end="")
    proc.wait()
    output = "".join(lines)
    if log_path:
        log_path.write_text(output, encoding="utf-8", errors="ignore")
    if proc.returncode != 0:
        raise SystemExit(f"FAILED (exit {proc.returncode}): {' '.join(str(c) for c in cmd)}\n"
                          f"See {log_path if log_path else 'output above'} for details.")
    return output


# VRAM-thrashing guard for training (see FINDINGS.md, 2026-08-13 to 08-18): some scenes - seen so
# far with reflective surfaces and/or dense fine texture - push Gaussian growth past available
# VRAM, and PyTorch/CUDA degrade into extreme per-iteration slowness (79-85 sec/it observed)
# instead of raising a clean OOM. Left alone this silently "runs" for 24+ hours with near-zero
# progress. Validated reference points: normal runs ~0.03 sec/it; a legitimately slow-but-working
# full-resolution run still averaged ~0.29 sec/it despite brief slower patches during active
# densification. THRASH_SEC_PER_ITER sits well above the slow-but-working case and well below the
# confirmed-thrashing case, and requires TWO consecutive checkpoints over it (not one spike) before
# declaring thrashing, specifically to avoid killing a run that's merely in a temporarily slow
# densification burst.
THRASH_SEC_PER_ITER = 2.0
THRASH_CHECK_EVERY_ITERS = 100
THRASH_CHECK_START_ITER = 200
THRASH_CONSECUTIVE_REQUIRED = 2

# Escalating fallback if thrashing is detected: attempt 1 uses train.py's own defaults (best
# quality - most scenes never hit this at all), then progressively caps resolution/densification.
# Validated on one scene so far (DemoVideo4): default thrashed, 2048 thrashed, 1024 worked cleanly
# (14 min, PSNR 27.57). The exact ladder is a reasonable first pass, not proven optimal - see
# FINDINGS.md.
TRAINING_ESCALATION = [
    {},
    {"resolution": 2048, "densify_grad_threshold": 0.0005},
    {"resolution": 1024, "densify_grad_threshold": 0.0005},
    {"resolution": 512, "densify_grad_threshold": 0.0008},
]

ITER_PROGRESS_RE = re.compile(r"(\d+)/(\d+)\s*\[")


def _run_train_monitored(cmd, log_path):
    """Runs train.py, watching its own progress-bar output for a sustained per-iteration pace
    that indicates VRAM thrashing rather than real progress. Returns a dict with the outcome
    instead of raising, so the caller can decide whether to retry at a lower resolution."""
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    last_checkpoint_iter, last_checkpoint_time = None, None
    consecutive_slow = 0
    thrashing, thrash_at_iter, thrash_pace = False, None, None
    for line in proc.stdout:
        lines.append(line)
        if "Training progress:" not in line and "Rendering progress:" not in line:
            print(line, end="")
        matches = ITER_PROGRESS_RE.findall(line)
        if not matches:
            continue
        cur_iter = int(matches[-1][0])
        now = time.time()
        if last_checkpoint_iter is None:
            last_checkpoint_iter, last_checkpoint_time = cur_iter, now
            continue
        if cur_iter < THRASH_CHECK_START_ITER or cur_iter - last_checkpoint_iter < THRASH_CHECK_EVERY_ITERS:
            continue
        pace = (now - last_checkpoint_time) / (cur_iter - last_checkpoint_iter)
        last_checkpoint_iter, last_checkpoint_time = cur_iter, now
        if pace > THRASH_SEC_PER_ITER:
            consecutive_slow += 1
            print(f"\n[thrashing-guard] slow pace at iter {cur_iter}: {pace:.2f} sec/it "
                  f"({consecutive_slow}/{THRASH_CONSECUTIVE_REQUIRED} consecutive slow checkpoints)")
            if consecutive_slow >= THRASH_CONSECUTIVE_REQUIRED:
                thrashing, thrash_at_iter, thrash_pace = True, cur_iter, pace
                print(f"[thrashing-guard] sustained slow pace confirmed - killing this attempt "
                      f"(see FINDINGS.md for why this happens and what the retry ladder does next)")
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
        else:
            consecutive_slow = 0
    if not thrashing:
        proc.wait()
    output = "".join(lines)
    if log_path:
        log_path.write_text(output, encoding="utf-8", errors="ignore")
    return {
        "thrashing": thrashing, "thrash_at_iter": thrash_at_iter, "thrash_pace": thrash_pace,
        "returncode": proc.returncode, "output": output,
    }


def train_with_thrashing_guard(scene_dir, output_dir, iterations, log_dir):
    attempts_log = []
    for i, overrides in enumerate(TRAINING_ESCALATION, start=1):
        cmd = [sys.executable, "train.py", "-s", str(scene_dir), "-m", str(output_dir),
               "--iterations", str(iterations), "--save_iterations", str(iterations),
               "--test_iterations", str(iterations), "--disable_viewer", "--eval"]
        if "resolution" in overrides:
            cmd += ["--resolution", str(overrides["resolution"])]
        if "densify_grad_threshold" in overrides:
            cmd += ["--densify_grad_threshold", str(overrides["densify_grad_threshold"])]
        label = "defaults" if not overrides else ",".join(f"{k}={v}" for k, v in overrides.items())
        print(f"\n===== Training attempt {i}: {label} =====")
        result = _run_train_monitored(cmd, log_dir / f"train_attempt{i}.log")
        if result["thrashing"]:
            attempts_log.append(f"Attempt {i} ({label}): THRASHING - killed at iteration "
                                 f"{result['thrash_at_iter']} ({result['thrash_pace']:.1f} sec/it)")
            time.sleep(3)  # let VRAM actually release before the next attempt starts
            continue
        if result["returncode"] != 0:
            raise SystemExit(f"Training failed for a reason other than thrashing (exit "
                              f"{result['returncode']}) on attempt {i} ({label}). "
                              f"See {log_dir / f'train_attempt{i}.log'}.")
        attempts_log.append(f"Attempt {i} ({label}): succeeded")
        return result["output"], label, attempts_log
    raise SystemExit(f"All {len(TRAINING_ESCALATION)} training attempts hit VRAM thrashing, even "
                      f"at the most conservative settings ({TRAINING_ESCALATION[-1]}). This scene "
                      f"likely needs a fundamentally different approach - see FINDINGS.md.")


# Calibration reference for adaptive_fps(): DemoVideo2.mp4 achieved 99.2% registration at 5fps
# (see the plan's Day 1 log). motion_per_second measured via measure_motion_rate() on that video.
# This is a single-video calibration point, not a validated model - the *direction* (faster motion
# -> denser extraction) is sound reasoning, but the exact scaling constant needs more test videos
# before it should be trusted blindly. See the plan's Day 4 refinement notes.
REFERENCE_FPS = 5.0
REFERENCE_MOTION_PER_SECOND = 0.2122


def measure_motion_rate(video_path, samples_per_sec=2.0):
    """Average grayscale pixel-difference between frames sampled at samples_per_sec, downscaled
    to 160x90 for speed, normalized to 0-1. Returns None if the video can't be read."""
    cap = cv2.VideoCapture(str(video_path))
    native_fps = cap.get(cv2.CAP_PROP_FPS)
    if not native_fps or native_fps <= 0:
        cap.release()
        return None
    step = max(1, round(native_fps / samples_per_sec))
    prev, diffs, idx = None, [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is not None:
                diffs.append(float(np.mean(np.abs(gray - prev))) / 255.0)
            prev = gray
        idx += 1
    cap.release()
    if not diffs:
        return None
    return {"motion_per_second": float(np.mean(diffs)) * samples_per_sec}


def adaptive_fps(video_path, min_fps=2.0, max_fps=10.0):
    stats = measure_motion_rate(video_path)
    if stats is None or stats["motion_per_second"] <= 0:
        return REFERENCE_FPS, "motion measurement failed - using default 5fps"
    scaled = REFERENCE_FPS * (stats["motion_per_second"] / REFERENCE_MOTION_PER_SECOND)
    clamped = max(min_fps, min(max_fps, scaled))
    reason = (f"motion-scaled from {REFERENCE_FPS}fps reference "
              f"(this video: {stats['motion_per_second']:.3f} motion/sec vs. reference "
              f"{REFERENCE_MOTION_PER_SECOND:.3f})")
    if abs(clamped - scaled) > 1e-6:
        reason += f", clamped to [{min_fps}, {max_fps}]"
    return round(clamped, 1), reason


def extract_frames(video, scene_dir, fps):
    input_dir = scene_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    if any(input_dir.iterdir()):
        print(f"[skip] {input_dir} already has frames, not re-extracting")
    else:
        run(["ffmpeg", "-i", str(video), "-vf", f"fps={fps}", "-q:v", "2",
             str(input_dir / "frame_%04d.jpg")])
    return sorted(input_dir.glob("*.jpg"))


def check_blur(frames):
    """Laplacian-variance blur score per frame. Lower = blurrier."""
    per_frame = {}
    for f in frames:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        per_frame[f] = cv2.Laplacian(img, cv2.CV_64F).var() if img is not None else 0.0
    scores = sorted(per_frame.values())
    n = len(scores)
    stats = {"min": scores[0], "p10": scores[n // 10], "median": scores[n // 2], "max": scores[-1]}
    return per_frame, stats


# Deliberately conservative: only drops frames bad enough to be plausibly worthless (near-zero
# Laplacian variance = essentially featureless/fully blurred), not just "below median" - an
# already-marginal overlap situation (see FINDINGS.md) gets worse if we over-prune. Frames are
# moved, not deleted, so nothing is silently lost.
UNUSABLE_BLUR_THRESHOLD = 5.0


def drop_unusable_frames(scene_dir, per_frame_blur, threshold=UNUSABLE_BLUR_THRESHOLD):
    rejected_dir = scene_dir / "rejected_frames"
    dropped = []
    for frame_path, score in per_frame_blur.items():
        if score < threshold:
            rejected_dir.mkdir(parents=True, exist_ok=True)
            frame_path.rename(rejected_dir / frame_path.name)
            dropped.append((frame_path.name, score))
    return dropped


def registered_fraction(scene_dir):
    images_dir = scene_dir / "images"
    input_dir = scene_dir / "input"
    if not images_dir.exists():
        return 0, len(list(input_dir.glob("*.jpg")))
    return len(list(images_dir.glob("*.jpg"))), len(list(input_dir.glob("*.jpg")))


# COLMAP's incremental mapper is NOT fully deterministic (RANSAC sampling, heuristic initial-pair
# search) - re-running with identical thresholds can land on a different, worse result (validated
# 2026-08-11: 19 registered -> 11 registered from the same settings, see FINDINGS.md). So "restore
# the best attempt" has to mean "copy back its actual output," not "re-run COLMAP and hope."
BEST_SNAPSHOT_DIRNAME = "_best_attempt_snapshot"


def save_best_snapshot(scene_dir):
    snapshot_dir = scene_dir / BEST_SNAPSHOT_DIRNAME
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir)
    snapshot_dir.mkdir(parents=True)
    shutil.copytree(scene_dir / "images", snapshot_dir / "images")
    shutil.copytree(scene_dir / "sparse", snapshot_dir / "sparse")


def restore_best_snapshot(scene_dir):
    snapshot_dir = scene_dir / BEST_SNAPSHOT_DIRNAME
    for name in ("images", "sparse"):
        target = scene_dir / name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(snapshot_dir / name, target)
    shutil.rmtree(snapshot_dir)


# Escalating relaxation for retrying COLMAP when registration comes in low. First attempt uses
# convert.py's own defaults (4 / 50, already relaxed from COLMAP's stock 16 / 100 - see
# FINDINGS.md). These are progressively looser fallbacks, not re-derived from new evidence, so
# treat them as a starting point to validate on more scenes rather than tuned constants.
RETRY_THRESHOLDS = [(2.0, 30), (1.0, 15)]

REGISTRATION_TARGET_PCT = 90.0


def run_colmap(scene_dir, colmap_exe, log_dir, init_min_tri_angle=None, init_min_num_inliers=None,
                skip_feature_matching=False, attempt_label="initial"):
    cmd = [sys.executable, "convert.py", "-s", str(scene_dir), "--colmap_executable", colmap_exe]
    if init_min_tri_angle is not None:
        cmd += ["--init_min_tri_angle", str(init_min_tri_angle)]
    if init_min_num_inliers is not None:
        cmd += ["--init_min_num_inliers", str(init_min_num_inliers)]
    if skip_feature_matching:
        cmd.append("--skip_feature_matching")
    run(cmd, log_dir / f"convert_{attempt_label}.log")
    registered, total = registered_fraction(scene_dir)
    pct = 100 * registered / total if total else 0
    return registered, total, pct


def auto_iterations(num_registered):
    """Heuristic only - validated on two scenes so far (256 and 390 registered images, both
    landing in/near the 'medium' tier). Needs more varied test data before the thresholds
    themselves should be trusted; see the plan's Day 4 refinement notes."""
    if num_registered < 150:
        return 15000, "small scene (<150 registered frames)"
    elif num_registered <= 350:
        return 30000, "medium scene (150-350 registered frames)"
    else:
        return 45000, "large scene (>350 registered frames)"


def extract_psnr(train_log):
    matches = re.findall(r"Evaluating test: L1 [\d.]+ PSNR ([\d.]+)", train_log)
    return float(matches[-1]) if matches else None


def get_reprojection_error(scene_dir, colmap_exe):
    result = subprocess.run([colmap_exe, "model_analyzer", "--path", str(scene_dir / "sparse" / "0")],
                             capture_output=True, text=True)
    match = re.search(r"Mean reprojection error:\s*([\d.]+)px", result.stdout + result.stderr)
    return float(match.group(1)) if match else None


def compute_quality_score(registration_pct, reprojection_error, blur_median, psnr):
    """First-pass heuristic combining the signals the pipeline already collects into one 0-100
    score, matching the original plan's 'output quality score' deliverable. Weights and
    normalization points are NOT calibrated against enough scenes to trust precisely (only 2-3
    real videos tested as of 2026-08-08) - treat this as a starting point to validate further,
    not a tuned formula. See the plan's Day 4 refinement notes."""
    reg_score = registration_pct / 100.0
    # ~2px is the plan's own stated "typical acceptable" reprojection error ceiling (Section 3).
    reproj_score = max(0.0, min(1.0, 1 - reprojection_error / 2.0)) if reprojection_error is not None else 0.5
    # Reference: both validated real videos had median blur ~65-70; 100 is a soft, uncalibrated cap.
    blur_score = max(0.0, min(1.0, blur_median / 100.0))
    # Reference: observed PSNR range across all runs so far was ~24-33.
    psnr_score = max(0.0, min(1.0, (psnr - 20) / 15.0)) if psnr is not None else 0.5

    weighted = 0.40 * reg_score + 0.25 * reproj_score + 0.15 * blur_score + 0.20 * psnr_score
    score = round(weighted * 100, 1)
    verdict = "PASS" if score >= 70 else "NEEDS REVIEW"
    return score, verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, type=Path, help="Path to the walkthrough video")
    ap.add_argument("--name", required=True, help="Scene name (used for data/<name> and output/<name>)")
    ap.add_argument("--fps", type=float, default=None,
                     help="Frame extraction rate. Default: auto-scaled from measured video motion "
                          "(see adaptive_fps()) - pass explicitly to override.")
    ap.add_argument("--iterations", type=int, default=None,
                     help="Training iterations. Default: auto-scaled from registered frame count "
                          "(see auto_iterations()) - pass explicitly to override.")
    ap.add_argument("--colmap", default=DEFAULT_COLMAP, help="Path to colmap.exe")
    args = ap.parse_args()

    if not args.video.exists():
        raise SystemExit(f"Video not found: {args.video}")

    scene_dir = REPO_ROOT / "data" / args.name
    log_dir = scene_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    report = [f"=== Pipeline report: {args.name} ===", f"Source video: {args.video}"]

    if args.fps is not None:
        fps = args.fps
        report.append(f"Extraction rate: {fps} fps (explicit)")
    else:
        fps, fps_reason = adaptive_fps(args.video)
        report.append(f"Extraction rate: {fps} fps (auto: {fps_reason})")
        print(f"\nAuto-scaled extraction rate: {fps} fps ({fps_reason})")

    print(f"\n===== Stage 1-2: Ingest + frame extraction ({fps} fps) =====")
    frames = extract_frames(args.video, scene_dir, fps)
    report.append(f"Frames extracted: {len(frames)} (at {fps} fps)")

    print("\n===== Stage 2b: Frame quality check (blur) =====")
    per_frame_blur, blur = check_blur(frames)
    report.append(f"Blur score (Laplacian variance, higher=sharper): "
                   f"min={blur['min']:.1f} p10={blur['p10']:.1f} median={blur['median']:.1f} max={blur['max']:.1f}")
    if blur["median"] < 50:
        report.append("WARNING: median blur score is low - source video may be too blurry for a sharp result")
        print(f"WARNING: median blur score {blur['median']:.1f} is low - expect a soft reconstruction")

    dropped = drop_unusable_frames(scene_dir, per_frame_blur)
    if dropped:
        report.append(f"Dropped {len(dropped)} unusable frame(s) (blur score < {UNUSABLE_BLUR_THRESHOLD}, "
                       f"moved to rejected_frames/): {', '.join(n for n, _ in dropped)}")
        print(f"Dropped {len(dropped)} unusable frame(s): {[n for n, _ in dropped]}")

    print("\n===== Stage 3: COLMAP (pose estimation, tuned settings) =====")
    registered, total, pct = run_colmap(scene_dir, args.colmap, log_dir, attempt_label="attempt1_default")
    num_colmap_attempts = 1
    attempts_log = [f"Attempt 1 (defaults: tri_angle=4, inliers=50): {registered}/{total} ({pct:.1f}%)"]
    print(f"Registration: {registered}/{total} ({pct:.1f}%)")

    # Track the best attempt seen, not just the last one. Validated by testing (2026-08-08, a
    # 996-frame multi-room scene): relaxing thresholds is NOT monotonically better - a looser
    # threshold can let the incremental solver accept a weaker initial pair and chase a worse
    # reconstruction path (attempt 2 there scored 17.9% vs. attempt 1's 29.6%). Without this,
    # the pipeline would silently train on whichever attempt ran last, even if an earlier one
    # was actually better.
    best_registered, best_total, best_pct = registered, total, pct
    save_best_snapshot(scene_dir)  # attempt 1 is the best-so-far by definition

    for i, (tri_angle, inliers) in enumerate(RETRY_THRESHOLDS, start=2):
        if pct >= REGISTRATION_TARGET_PCT:
            break
        print(f"\n===== Stage 3 retry {i - 1}: registration {pct:.1f}% < {REGISTRATION_TARGET_PCT}% target, "
              f"relaxing to tri_angle={tri_angle}, inliers={inliers} =====")
        prev_registered = registered
        registered, total, pct = run_colmap(
            scene_dir, args.colmap, log_dir, init_min_tri_angle=tri_angle, init_min_num_inliers=inliers,
            skip_feature_matching=True, attempt_label=f"attempt{i}_relaxed")
        num_colmap_attempts += 1
        attempts_log.append(f"Attempt {i} (tri_angle={tri_angle}, inliers={inliers}): "
                             f"{registered}/{total} ({pct:.1f}%)")
        print(f"Registration: {registered}/{total} ({pct:.1f}%)")
        if registered > best_registered:
            best_registered, best_total, best_pct = registered, total, pct
            save_best_snapshot(scene_dir)
        if registered == prev_registered:
            # Identical registration across relaxation tiers means the remaining unregistered
            # frames have a structural parallax problem, not a threshold that further relaxing
            # will fix. Stop wasting time on more attempts that won't help.
            print(f"No change from previous attempt ({prev_registered} -> {registered}) - "
                  f"stopping retries early, further threshold relaxation is unlikely to help "
                  f"(see FINDINGS.md)")
            attempts_log.append("(stopped retrying early - no change from previous attempt)")
            break

    if registered != best_registered:
        # Restore the best attempt's actual saved output rather than re-running COLMAP with its
        # settings - COLMAP's mapper isn't fully deterministic (RANSAC/initial-pair-search
        # randomness), so re-running the same thresholds is not guaranteed to reproduce the same
        # result (validated 2026-08-11: a re-run landed on 11 registered vs. the original 19 from
        # identical settings). Copying the saved snapshot back is exact, not a re-roll.
        print(f"\n===== Stage 3: restoring best attempt's saved output ({best_registered}/{best_total}, "
              f"{best_pct:.1f}%) - a later retry did worse, not better =====")
        restore_best_snapshot(scene_dir)
        registered, total, pct = best_registered, best_total, best_pct
        attempts_log.append(f"Restored best attempt's saved output: {registered}/{total} ({pct:.1f}%)")
        print(f"Restored: {registered}/{total} ({pct:.1f}%)")
    else:
        # Nothing to restore, but the snapshot is no longer needed either way.
        snapshot_dir = scene_dir / BEST_SNAPSHOT_DIRNAME
        if snapshot_dir.exists():
            shutil.rmtree(snapshot_dir)

    report.extend(attempts_log)
    report.append(f"Final poses registered: {registered}/{total} ({pct:.1f}%)")
    if pct < REGISTRATION_TARGET_PCT:
        report.append(f"WARNING: still below the {REGISTRATION_TARGET_PCT:.0f}% registration target after "
                       f"{num_colmap_attempts} attempt{'s' if num_colmap_attempts != 1 else ''} - check FINDINGS.md "
                       "(likely cause: not enough walking/translation in the video; no amount of "
                       "threshold relaxation substitutes for missing parallax)")
        print(f"WARNING: only {pct:.1f}% of frames registered after retries - reconstruction may be unreliable")
    elif len(attempts_log) > 1:
        print(f"Retry succeeded: {pct:.1f}% registration on attempt {len(attempts_log)}")

    if args.iterations is not None:
        iterations = args.iterations
        report.append(f"Training iterations: {iterations} (explicit)")
    else:
        iterations, reason = auto_iterations(registered)
        report.append(f"Training iterations: {iterations} (auto-scaled: {reason})")
        print(f"\nAuto-scaled iterations: {iterations} ({reason})")

    output_dir = REPO_ROOT / "output" / f"{args.name}_{iterations}"

    print(f"\n===== Stage 4-5: Train ({iterations} iterations, VRAM-thrashing guard active) =====")
    train_log, settings_used, train_attempts_log = train_with_thrashing_guard(
        scene_dir, output_dir, iterations, log_dir)
    report.extend(f"  {line}" for line in train_attempts_log)
    if len(train_attempts_log) > 1:
        report.append(f"Training needed {len(train_attempts_log)} attempts due to VRAM thrashing - "
                       f"succeeded with: {settings_used} (see FINDINGS.md)")
    psnr = extract_psnr(train_log)
    report.append(f"Test PSNR at iteration {iterations}: {psnr if psnr else 'N/A (check train.log)'}")

    reprojection_error = get_reprojection_error(scene_dir, args.colmap)
    report.append(f"Mean reprojection error: {f'{reprojection_error:.3f}px' if reprojection_error is not None else 'N/A'}")

    quality_score, verdict = compute_quality_score(pct, reprojection_error, blur["median"], psnr)
    report.append(f"Quality score: {quality_score}/100 ({verdict}) "
                   f"[heuristic, not yet calibrated on enough scenes - see FINDINGS.md]")

    elapsed = time.time() - t0
    report.append(f"Total pipeline time: {elapsed / 60:.1f} min")
    report.append(f"Trained model: {output_dir}")

    print("\n===== Stage 6: QC report =====")
    report_text = "\n".join(report)
    print(report_text)
    (output_dir / "qc_report.txt").write_text(report_text, encoding="utf-8")
    print(f"\nView it: view_model.bat -> drag output\\{output_dir.name}, "
          f"or: viewers\\bin\\SIBR_gaussianViewer_app.exe -m {output_dir}")


if __name__ == "__main__":
    main()
