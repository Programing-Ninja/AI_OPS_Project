# Iterations

## Iteration 0 — Planning & repo setup (27 Oct 2026)
**Objective:** Turn the proposal into a 4-week plan that covers every rubric line, and set up a clean repo.
**Method:** Read the development and evaluation guidelines, the proposal and SUGGESTED_PROJECTS.md, and audited the available assets (FSDS sim, baseline `best.pt/onnx/engine`, conda envs, RAM/disk). Decided: a separate git repo in `project/`, Ray Data for ingestion, FSOCO as the real-world split, docker-compose `serve`/`pipeline` profiles to fit in 7.4 GB RAM.
**Results:** `PLAN.md` (objectives with acceptance criteria, architecture, 8 iterations). Constraints found: 7.6 GB free disk, and the FSDS `settings.json` has no camera yet (needed for Iteration 2).
**Revision (27 Oct):** Added Jetson captures as a second real-world source, labelled by a large teacher model (YOLO11x fine-tuned on FSOCO, with an open-vocabulary model as a fallback). Added a hand-verified audit set so the student is never evaluated only against teacher labels. Jetson access moves up to Iteration 2.
**Revision (27 Oct, disk freed: 7.6 → 73 GB):** RAM remains the only binding limit, so the compose profiles stay. Raw data is now kept as video. Training runs in a GPU Docker container used as the MLproject `docker_env`. Dataset cap removed; more training variants kept. DVC remote defaults to `~/dvcstore`.
**Revision (27 Oct, camera = ZED 2i):** Jetson records SVO2 LOSSLESS (the Orin Nano has no hardware encoder), adapted from zed_test `01_record.py`. The laptop decodes SVO2 with pyzed inside Ray, which also yields depth for distance-binned AP.

## Iteration 1 — Design documents (27 Oct 2026)
**Objective:** Fix the design before writing code: architecture diagram, HLD, LLD with endpoint I/O specs, test plan with acceptance criteria, and the `params.yaml` contract.
**Method:**
- Read the baseline ONNX metadata: 4 classes (`Blue/Yellow/Orange/Big Orange Cone`), trained at **1280 px**. Default `imgsz` set to 1280 for a fair comparison; 640 and 960 kept as sweep variants.
- Architecture written as Graphviz code (`docs/architecture.dot` → `.png`); switched to a top-to-bottom layout after the left-to-right render came out 5.5:1.
- HLD: 8 acceptance criteria (AC1–AC8), a block table, 13 design decisions with rejected alternatives, and the drift → retrain loop.
- LLD: 8 gateway endpoints with request/response JSON, 8 error codes in one envelope, a shared `/invocations` contract for the laptop and the Jetson, Parquet manifest schema, Prometheus metric names, DVC stage table.
- Test plan: 32 cases (14 unit, 11 integration, 4 e2e, 3 performance) mapped to the ACs.

**Results:** `docs/{HLD,LLD,test_plan}.md`, `docs/architecture.{dot,png}`, `params.yaml`. The design adds the Pushgateway (DVC stages are batch jobs Prometheus can't scrape) and MLflow aliases (`@production`/`@previous`) for rollback.

## Iteration 2 — Simulator data collection (27 Oct 2026)
**Objective:** Collect labelled sim frames from FSDS across 4 maps (TrainingMap, CompetitionMap1–3) × 4 scenarios (clear, dusk, fog, rain), 900 frames each, versioned with DVC.
**Method:**
- `src/collect/fsds_capture.py` teleports the car to jittered poses around track midpoints, sets weather and time of day, and saves a 1280×720 JPEG, a 320×180 depth PNG, and the camera pose per frame.
- `src/data/label_sim.py` (DVC stage `label_sim`) projects the referee cones through each frame's camera pose into YOLO boxes. Filters: behind the camera, < 8 px, < 60 % visible, mostly occluded, or *missing* (depth shows only ground behind the box).
- Speed: the settle time was cut 0.25 → 0.05 s (verified safe), and 4 sim instances run in parallel on ports 41451–54. The run was paused and resumed once: capture is resumable from `frames.jsonl` row counts with identical poses. A 97 °C GPU thermal guard and a lid-close sleep block ran alongside.
- Quality checks: an integrity scan (rows/jpg/depth counts, decodability), a duplicate-frame scan (stale renders), a colour-in-box score, and visual spot checks.

**Results:**
- 14,400 frames (3.4 GB), all sessions complete, 0 unreadable, 0 stale duplicates. Raw data in `data/raw/sim.dvc` (md5 `5e18212c…`), pushed to `~/dvcstore`.
- Throughput: 2.4 fps → ~10 fps combined on clear/fog/rain, ~6 fps on dusk (GPU-bound at 98 %). Collection took ~45 min of wall time; peak GPU temperature 73 °C.
- Labels: **190,812 boxes, 13.3 per frame** (blue 91,311 / yellow 93,612 / large_orange 5,889 / **orange 0**). Labelling takes 26 s for all frames.
- Findings:
  - FSDS has **no small orange cones**, so that class must come from FSOCO.
  - **35.7 % of teleport poses overlapped a cone**, which occasionally knocked cones away while the referee keeps their initial positions. The depth "missing" check removed ~1.8k such boxes, and footprint rejection sampling now prevents it in future captures. Known limitation: a few displaced cones per map are visible but unlabelled.
  - `simSetTimeOfDay` darkens the ground at every hour, so it's used only for `dusk`. CompetitionMap3's default lighting is dusk-like even in `clear`.

## Iteration 3 — Ray ingestion, validation, split (27 Oct 2026)
**Objective:** Add FSOCO as the real-world source and build the data-engineering part of the DVC DAG: Ray ingestion (decode, resize, clean labels, scene stats, dedup), a validation gate, and leakage-safe splits, with measured throughput.
**Method:**
- FSOCO (14.5 GB, YOLO, same 4 classes and order as the baseline) moved to `data/raw/fsoco` and versioned with DVC. The cache switched to hardlinks, so no duplicate local copy.
- `ingest` (Ray Data, 6 CPUs): caps the long side at 1280, writes JPEG plus cleaned labels into `data/interim/frames`, computes scene stats and a 256-bit pHash, and marks near-duplicates per session. Test frames are never dropped.
- `validate`: 6 checks with thresholds from `params.yaml`; exits 1 on failure. `split` depends on its report.
- `split`: `test_fsoco` = original FSOCO val (the baseline was trained on FSOCO train after the 14 Sep move, as the user confirmed); `test_sim` = held-out map CompetitionMap2; `val` = random 10 %; train/val frames near-duplicating any test frame are dropped.
- 17 unit tests (projection, scene stats, pHash, dedup, label checks, clipping, split rules, leak guard).

**Results:**
- Throughput: **22,779 images / 17.1 GB in 113 s = 202 frames/s, 152 MB/s** (6 Ray CPUs). Scaling 1→6 CPUs: 63 → 169 frames/s on a sample, with diminishing returns beyond 6 (I/O-bound).
- The validation gate caught two real problems on the first run, and both were fixed at the source rather than by loosening thresholds:
  - 614 FSOCO boxes spilled outside the image; now clipped in ingest (1,145 boxes clipped overall).
  - The 64-bit pHash flagged 14.5 % of frames, a false-positive rate that the sim (random poses, no true duplicates) exposed. Switched to 256-bit at distance ≤ 16 (calibrated by sim/FSOCO rates and visual pair review): 113 duplicates (0.5 %).
- A second subtle issue: dedup across FSOCO train and val had silently removed 16 test images; now test frames are kept first. `test_fsoco` = **999 images, identical labels to the baseline's val**.
- Final splits: train 16,262 (9,712 sim + 6,550 FSOCO), val 1,806, test_fsoco 999, test_sim 3,598. Leak guard dropped 1 frame. All classes ≥ 8.8k boxes in train; small orange comes only from FSOCO (15.2k).
- Disk: 29 GB free. The local DVC remote (`~/dvcstore`, 19 GB) is a second copy on the same disk.

## Iteration 4 — Training + tracking (in progress, paused 27 Oct)
**Objective:** Evaluate the baseline, fine-tune candidates with MLflow tracking beyond autolog, and close the DVC DAG with `train → evaluate → export → gate → register`.
**Done so far:**
- Env: the project now runs on the existing `ml_lab` env (Ultralytics + CUDA torch already there). MLflow, ONNX, ONNX Runtime GPU and Ray were added (additive only), and Ultralytics was upgraded to 8.4.67 to match the baseline (YOLO26 + MuSGD need 8.4).
- Baseline: `models/baseline.pt` is DVC-tracked. Its recipe was recovered from the checkpoint (the training script isn't on this machine): YOLO26n-p2_lean (1.46M params), polish stage of 18 epochs, MuSGD lr 3e-4, augmentation off except flip, batch 8, RAM cache. Architecture saved to `configs/model/yolo26n-p2_lean-cones.yaml` (rebuilds an identical model).
- Baseline metrics (`eval_baseline` stage): test_fsoco **mAP50-95 0.573**, mAP50 0.821; test_sim 0.230 (the sim→real gap seen from the real side); AP50 by cone height on test_fsoco: <16 px 0.60, 16–32 0.85, 32–64 0.91, ≥64 0.95.
- Code: size-binned AP evaluator (unit-tested), `evaluate.py` logging to MLflow, ONNX pyfunc `ConeModel` (matches Ultralytics within 1.6 px, CUDA EP), `export.py` (ONNX + quantile drift reference + latency benchmark), `gate.py` (vs @production or baseline, registers the pyfunc, moves the @production/@previous aliases). 21 tests passing.
- Incidents:
  1. An Ultralytics `predict` on a list source loads the whole list at once (OOM at 999 images). Fixed by feeding batch-sized chunks.
  2. Training at batch 8 / 1280 px with the P2 head overflows 6 GB VRAM. Ultralytics' automatic batch retry leaks data-loader workers, and the TaskAlignedAssigner's CPU fallback (up to 104 cones × 136k anchors) exhausted RAM. That crashed the session and rebooted the machine. Fix: batch 2 (2.2 GB VRAM, ~8 img/s, RAM stable), and every GPU job now runs under `scripts/resource_guard.sh` (kills the job below 1.2 GB free RAM or at 97 °C).

**Remaining:** decide the experiment budget, then run the candidate fine-tune(s) and the full DAG through gate/register.
