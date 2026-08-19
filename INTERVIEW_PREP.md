# Interview Prep — Real Estate 3DGS Pipeline

## The 30-second pitch

"I took the official 3D Gaussian Splatting reference implementation and built an automated pipeline
around it that turns a raw walkthrough video into a trained 3D scene — one command, no manual COLMAP
tuning, no ML background needed. Along the way I had to get the reference repo running on hardware and
a software stack it was never built for, and had to root-cause several real failures in how COLMAP
handles handheld video, not just plug pieces together."

## How I built this (the actual story, chronologically)

1. **Started from a written project plan** targeting still-photo capture (40-150+ overlapping photos
   per room), following the original 3DGS paper's typical input assumption.
2. **Day 0 — environment.** Confirmed the target GPU (RTX 5090 / Blackwell) and existing conda env
   already exceeded the official repo's requirements on paper — except the repo's own `environment.yml`
   pins Python 3.7 / PyTorch 1.12 / CUDA 11.6, none of which support this GPU at all. Installed a
   version-matched CUDA Toolkit instead, scoped inside the existing environment rather than system-wide.
3. **Day 1 — baseline, then real failures.** Got the stock pipeline running on the official demo
   dataset (this part was easy — the paper's own benchmark data is clean). Then ran it against a real
   20-photo professional real-estate photo set — and it failed: only 4 of 20 images could be
   reconstructed. Root cause: those were a handful of establishing shots, not an overlapping sequence.
   That's when the project pivoted from "capture more photos" to **video input**, since consecutive
   video frames naturally overlap and "walk through the room recording video" is a far more realistic
   instruction to give someone than "take 60+ overlapping stills."
4. **Building the CUDA extensions was its own multi-bug saga**, before any of the above could even run:
   a CUDA-toolkit/torch version mismatch, a Windows-specific PyTorch compiler bug (traced to an actual
   upstream GitHub issue, not solved by guessing), a linker path issue from a non-standard install
   layout, and a Windows SDK macro (`#define small char`) silently corrupting a totally unrelated torch
   header.
5. **Day 2-3 — the core recurring bug.** Video frames kept failing to register in COLMAP even with
   plenty of feature matches. Diagnosed it by querying COLMAP's own match database directly instead of
   guessing from logs — the real issue was camera *rotation* without enough *translation* (someone
   panning in place instead of walking), which starves 3D triangulation of parallax even when 2D
   feature matching looks fine. Fixed by relaxing COLMAP's initialization thresholds, validated across
   multiple independent videos.
6. **Day 4 — turned manual fixes into automation**: adaptive frame-extraction rate (measured from the
   video's own motion), automatic COLMAP retries with early-exit, auto-scaled training length, a
   combined quality score, and a real bug fix along the way — COLMAP's solver isn't fully
   deterministic, so "retry and keep the best result" needed to snapshot actual output rather than
   re-running with the same settings and assuming the same answer.
7. **Day 5 — broader real-world testing** surfaced the actual limits: a whole-property video in one
   continuous take performed far worse than short, well-shot per-room clips; a video-game car showcase
   with a solid-color background and slow rotation failed for a different, compounding reason (no
   background texture *and* low parallax at once).

## Likely interview questions

### Overview / motivation
- **"What is this project?"** — see the 30-second pitch above.
- **"Why did you build this instead of using an existing tool (Matterport, Polycam, Luma)?"** — this
  was about understanding and adapting a research codebase end-to-end, not just using a product. It's
  also the foundation for planned follow-on work (web-viewable export, then AI-driven virtual staging)
  that needs the underlying editable Gaussian representation, not a black-box commercial tool.
- **"Did you build 3D Gaussian Splatting yourself?"** — No. The reference implementation is from the
  original paper authors (Kerbl, Kopanas, Leimkühler, Drettakis, ACM TOG 2023). My contribution is the
  automation and robustness layer around it.

### Technical deep-dive
- **"Walk me through the pipeline."** — Video → `ffmpeg` frame extraction (rate auto-scaled to the
  video's measured motion) → COLMAP structure-from-motion (tuned thresholds, automatic retry, largest-
  reconstruction auto-selection) → 3DGS training (`train.py`, iteration count auto-scaled to scene
  size) → a QC report combining registration %, reprojection error, blur, and PSNR into one score.
- **"What is COLMAP actually doing, and why does it matter here?"** — Structure-from-Motion: solving
  camera position/orientation for every frame and a sparse 3D point cloud, purely from matched 2D
  features across images. 3DGS needs those camera poses as its starting point; if COLMAP can't solve a
  frame's pose, that frame is unusable no matter how good the training step is.
- **"What's a Gaussian, in this context?"** — A 3D primitive (position, covariance/shape, color,
  opacity) that gets optimized via gradient descent so that rendering all of them from the training
  camera angles matches the real photos. Densification adds/removes Gaussians during training to match
  scene detail.
- **"Why does COLMAP need camera translation, not just rotation?"** — Triangulating a 3D point requires
  observing it from two different positions (parallax). Pure rotation (panning in place) keeps the
  camera's optical center fixed, so there's no baseline to triangulate from, even if the same features
  are matched across frames.

### Debugging / problem-solving
- **"What was the hardest part?"** — Getting COLMAP to reliably solve poses on real handheld video.
  Feature matching looked fine, but the mapper couldn't bootstrap a reconstruction. Root-caused it by
  querying COLMAP's own SQLite database directly (`two_view_geometries` table) instead of guessing from
  log text, which showed the matches were genuinely good — the *default threshold* was rejecting valid
  pairs. That distinction (bad data vs. wrong threshold) determined the entire fix.
- **"Tell me about a bug you found that surprised you."** — COLMAP's incremental solver isn't fully
  deterministic. A "restore the best attempt by re-running it with the same settings" fix I'd written
  turned out to sometimes produce a *worse* result than the original run it was supposed to restore,
  purely from RANSAC randomness. Fixed by snapshotting the actual output instead of trusting
  re-execution to reproduce it.
- **"How did you validate your fixes actually worked, not just seemed to?"** — Every fix was tested
  against a real video with a measured before/after number (e.g., 1% → 88.6% registration after the
  threshold fix), not just "it ran without crashing." When a hypothesis was wrong (editing cuts
  breaking a multi-room video), I checked it directly with ffmpeg's scene-detection filter and dropped
  the theory when the data didn't support it, rather than keeping an untested explanation.

### Design decisions / trade-offs
- **"Why video instead of photos?"** — Tested both. A real 20-photo professional set failed (4/20
  registered) because real estate photography isn't shot with photogrammetry overlap in mind. Video
  frames overlap naturally, and "walk through recording video" is realistic to ask of anyone.
- **"Why not use a newer/fancier method (NeRF, pose-free Gaussian Splatting)?"** — Researched real
  alternatives (COLMAP-free 3DGS variants, feed-forward methods like AnySplat). They target exactly our
  pain point (COLMAP's pose estimation) but are mostly unreleased or immature research code, not
  production-ready tools — swapping to one mid-project would mean re-doing significant environment work
  on a less-proven foundation to fix a problem already meaningfully improved by tuning the existing tool
  directly. Worth prototyping later, not a swap to make now.
- **"How did you decide on auto-scaled iterations/fps instead of fixed defaults?"** — Fixed defaults
  were validated to work on 2-3 videos, then explicitly documented as unproven beyond that — the
  auto-scaling heuristics are clearly labeled in code/docs as first-pass, not over-claimed as
  calibrated science.

### Failure modes / limitations (be upfront about these)
- **Whole-property video in one continuous take performs much worse than per-room clips** (26-30%
  registration vs. 88-100%) — more opportunity for a low-parallax segment to exist somewhere in a long
  recording, and more repetitive textures across similar rooms causing match ambiguity.
- **Auto-config heuristics (iteration/fps scaling, quality-score weights) are calibrated on only a
  handful of real videos** — directionally reasonable, not rigorously tuned. Said explicitly in the
  code comments and docs, not hidden.
- **No fix yet for genuinely low-parallax footage** (slow circling, panning in place) beyond flagging
  it — that's a capture problem, and no amount of pipeline tuning substitutes for it. Tested and
  confirmed this directly (denser sampling and threshold relaxation both failed to move a stuck scene).
- **Solid/textureless backgrounds compound the parallax problem** — found when testing a video-game car
  showcase against a flat background; COLMAP has nothing to match on outside the subject.

### Behavioral / reflection
- **"What would you do differently if you started over?"** — Test with real, imperfect video earlier —
  the official demo dataset is clean, curated benchmark data that doesn't surface the real-world
  problems (low parallax, motion blur, editing) that actually mattered. Real-world testing should come
  before, not after, most of the automation work.
- **"What did you learn about the video's own literature or ecosystem?"** — That there's active,
  fast-moving research specifically on COLMAP-free/pose-free Gaussian Splatting aimed at exactly the
  handheld-video problem this project hit — a sign the pain point is real and general, not specific to
  this setup.
