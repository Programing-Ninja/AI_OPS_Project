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

## Iteration 4 — Training + tracking (27 Oct, finished 14 Nov 2026)
**Objective:** Evaluate the baseline, fine-tune candidates with MLflow tracking beyond autolog, and close the DVC DAG with `train → evaluate → export → gate → register`.
**Done so far:**
- Env: the project now runs on the existing `ml_lab` env (Ultralytics + CUDA torch already there). MLflow, ONNX, ONNX Runtime GPU and Ray were added (additive only), and Ultralytics was upgraded to 8.4.67 to match the baseline (YOLO26 + MuSGD need 8.4).
- Baseline: `models/baseline.pt` is DVC-tracked. Its recipe was recovered from the checkpoint (the training script isn't on this machine): YOLO26n-p2_lean (1.46M params), polish stage of 18 epochs, MuSGD lr 3e-4, augmentation off except flip, batch 8, RAM cache. Architecture saved to `configs/model/yolo26n-p2_lean-cones.yaml` (rebuilds an identical model).
- Baseline metrics (`eval_baseline` stage): test_fsoco **mAP50-95 0.573**, mAP50 0.821; test_sim 0.230 (the sim→real gap seen from the real side); AP50 by cone height on test_fsoco: <16 px 0.60, 16–32 0.85, 32–64 0.91, ≥64 0.95.
- Code: size-binned AP evaluator (unit-tested), `evaluate.py` logging to MLflow, ONNX pyfunc `ConeModel` (matches Ultralytics within 1.6 px, CUDA EP), `export.py` (ONNX + quantile drift reference + latency benchmark), `gate.py` (vs @production or baseline, registers the pyfunc, moves the @production/@previous aliases). 21 tests passing.
- Incidents:
  1. An Ultralytics `predict` on a list source loads the whole list at once (OOM at 999 images). Fixed by feeding batch-sized chunks.
  2. Training at batch 8 / 1280 px with the P2 head overflows 6 GB VRAM. Ultralytics' automatic batch retry leaks data-loader workers, and the TaskAlignedAssigner's CPU fallback (up to 104 cones × 136k anchors) exhausted RAM. That crashed the session and rebooted the machine. Fix: batch 2 (2.2 GB VRAM, ~8 img/s, RAM stable), and every GPU job now runs under `scripts/resource_guard.sh` (kills the job below 1.2 GB free RAM or at 97 °C).

**14 Nov (final-day sprint):**
- *Budget:* one candidate run only, fine-tuning the baseline on FSOCO train (6,550) plus sim capped at 3,000 frames (evenly subsampled, new `train.caps` param), 9,550 images in all. The FSOCO-only control and the sim-only run were dropped for time.
- *Remote multi-GPU training:* the laptop can't train at 1280 px beyond batch 2, so the `train` stage now ships the job to a 4×1080 Ti box (GPU 2 excluded, it is unstable). It rsyncs code, params and split lists, launches a detached `--fit-only` DDP run on GPUs 0, 1 and 3, polls a return-code file every 60 s (so it survives SSH drops), pulls `runs/train/<name>` back, and logs params, per-epoch metrics from `results.csv`, artifacts and the candidate locally to MLflow.
- *Sizing:* another user's `llama-server` holds 5–7 GB on every card. An FP32 memory probe at 1280 px (no fast FP16 on Pascal, so `amp: false`) gives 2.55 GB at batch 2, 3.85 GB at batch 3 and 5.1 GB at batch 4 per GPU, so batch 6 = 2 per GPU. `cache: ram` (440 GB host) and 12 loader workers per rank (40 threads). A DDP smoke test ran at ~12 img/s (2.6 GB/GPU), so 6 epochs ≈ 1.5 h.
- *Data transfer:* the laptop→box link runs at ~1.2–1.7 MB/s (hostel Wi-Fi uplink; raw TCP was no faster than SSH, and 8 parallel rsyncs didn't help). Only the frames the run uses are sent (train subset + val = 11,356 images, 3.0 GB). `scripts/train_after_sync.sh` starts `dvc repro train` when the sync ends.
- *Export fixes:* `device='cpu'` export made Ultralytics set `CUDA_VISIBLE_DEVICES=-1`, so ONNX Runtime silently benchmarked on the CPU; export now uses the GPU. FP32 ONNX Runtime-CUDA p95 was 30.6 ms (over the 30 ms gate), FP16 is **16.6 ms** with matching boxes (pyfunc now feeds the graph's input dtype).
- *Bootstrap:* the baseline was exported and registered as `coneops` **v1 @production** (`gate.py --bootstrap <baseline run>`), so serving works before any candidate exists.
- *Run:* 6 epochs in ~58 min (~19 img/s on 3 GPUs vs ~8 img/s on the laptop). Val mAP50-95 0.571 → 0.579 → 0.583 → 0.584 → **0.586** → 0.586 (best = epoch 5). An SSH launch without `< /dev/null` kept the channel open after the job ended. Fixed with `setsid … < /dev/null`, and an attach mode (`CONEOPS_ATTACH=1 dvc repro train`) collected the finished run without retraining.
- *Laptop GPU fault:* NVIDIA Xid 31 at 18:35 ("Node Reboot Required"). The reboot waited until the train stage had pulled its results; evaluate/export/gate ran after it.

**Results (14 Nov):**

| mAP50-95 | baseline v1 | candidate v2 | Δ |
|---|---|---|---|
| test_fsoco (real, gate metric) | **0.573** | 0.555 | −0.018 |
| test_sim (held-out map) | 0.230 | **0.608** | +0.378 |
| val (sim + real) | 0.449 | 0.586 | +0.137 |
| AP50 tiny cones (<16 px), FSOCO | 0.605 | 0.578 | −0.027 |
| ONNX FP16 p95 (3050) | 16.6 ms | 15.6 ms | |

- **Gate rejected the candidate** (gain −0.018 < +0.02). It is registered as v2 `@candidate` (the gate now registers every candidate, so rejected models stay traceable); v1 stays `@production`. `dvc repro` exits 1 at `gate`, i.e. the CI run is red, as designed.
- **Sim→real (AC2):** 3k sim frames nearly triple sim-test mAP, but cost a little on real cameras, mostly on tiny cones. Sim data closes the sim gap without improving the real domain at this mix. Next (not run): an FSOCO-only control, fewer sim frames or sim only early, and sim with photometric augmentation.
- **Rollback drill (E2E-03):** v2 promoted by hand → served (`X-Model-Version: 2`) → `make rollback` (now swaps `@production`/`@previous` and restarts inference) → v1 served again.


## Iteration 5 — Serving + containers (14 Nov 2026)
**Objective:** Expose the registered model behind a loosely coupled REST API, with a separate UI, all reproducible via Docker Compose and an MLproject.
**Method:**
- `inference`: `mlflow models serve -m models:/coneops@production`. The pyfunc runs FP16 ONNX on CUDA when available, warms up at load (per-thread CUDA EP init cost ~100 ms otherwise) and exports `coneops_infer_seconds` on :9101.
- `gateway` (FastAPI, `services/gateway/app.py`): the 8 LLD endpoints with one error envelope and request ids. Inputs are validated (type, size, conf, backend); `local`/`jetson` backends share the `/invocations` contract; `/models` and `/pipeline/runs` come from the MLflow Registry, `/pipeline/dag` is built from `dvc.yaml` plus Pushgateway stage metrics, and `/drift` and `/drift/alert` handle drift.
- `frontend`: static HTML/JS (Detect, Pipeline, Models, Monitoring, Help) on nginx. It only talks to the gateway over REST.
- Docker: one `coneops-py` image (python:3.11-slim + `requirements-serve.txt`, CPU onnxruntime) for mlflow/inference/gateway. The internet link is ~1.2 MB/s, so a CUDA image (~3 GB of libraries) wasn't viable; `scripts/serve_native.sh` runs the same services natively on the GPU.
- The repo is mounted at its host path in containers, so MLflow's absolute artifact URIs resolve unchanged.
- `MLproject` (+ `python_env.yaml`) exposes train/evaluate/export/gate; `requirements.txt` pinned to the `ml_lab` versions.
**Results:**
- Gateway → native GPU inference, 200 sequential FSOCO test frames at 1280 px: **p50 58 ms, p95 66 ms** end-to-end (AC8 target ≤ 150 ms). The model alone takes ~15 ms; the rest is base64, JSON and scene stats.
- ONNX FP16 on CPU (container path): ~86 ms per frame with identical detections.
- Error paths are verified by tests: 400 `INVALID_IMAGE`/`INVALID_PARAM`, 413, 415, 503 (backend down / Jetson unset), 504 (timeout).

## Iteration 6 — Monitoring, drift, retraining loop (14 Nov 2026)
**Objective:** Make ops, model and pipeline behaviour visible, and close the loop from input drift to retraining.
**Method:**
- Prometheus scrapes the gateway, inference, Pushgateway (pipeline stages), node-exporter and the Jetson slot. Rules: `InputDrift` (max PSI > 0.2 for 1 m), `HighErrorRate`, `SlowInference`.
- Alertmanager routes `InputDrift` to `POST /drift/alert`, which appends to `logs/retrain_queue.jsonl` (consumed by `make repro`).
- Grafana is provisioned with a 14-panel dashboard generated by `scripts/make_dashboard.py`: request rate, latency p50/p95, backend vs ONNX latency, PSI per feature with the 0.2 threshold line, detections and confidence per class, model version, error rate, firing alerts, stage duration/throughput/status, host CPU/RAM. It is embedded in the UI's Monitoring tab.
- `DriftMonitor`: a rolling 200-image window of luma, saturation and blur (the same `scene_stats` as ingest) plus per-detection conf and box height, compared against quantile-bin reference histograms exported with the model. Features are only scored after 30 *images*: the first version counted values, so 2 images × 19 detections fired a false alert.
- Drift reference = FSOCO (real-camera) training frames only (`export.drift_sources`). With the mixed reference, real FSOCO test frames scored luma PSI 1.9, because 60 % of the reference was sim.
**Results:**
- E2E-02: 200 sim frames streamed through the gateway → luma PSI 5.0, saturation 2.5, blur 1.0, conf 0.79 → alert.
- Tests: 40 unit + gateway-integration tests pass (mocked backend), and 4 live tests pass against the running stack (IT-07, IT-08, PT-02, E2E-02).

## Iteration 7 — Jetson edge node (14 Nov 2026)
**Objective:** Serve the same model on the car's Jetson Orin Nano with TensorRT, behind the same `/invocations` contract, monitored by the laptop's Prometheus.
**Method:**
- Jetson: JetPack R39.2 (L4T 39.2.1), TensorRT 10.16, Python 3.12, MAXN_SUPER, reached over Tailscale. A venv with `--system-site-packages` reuses the system TensorRT bindings and adds FastAPI, cuda-python, OpenCV and prometheus_client (the system OpenCV was built against an older numpy).
- An FP32 ONNX (static 1280², end-to-end head) is exported on the laptop. `trtexec --fp16` builds the engine **on the device** (engines are tied to the GPU/TRT version), taking 11 min.
- `services/jetson/app.py`: a `TrtEngine` binds host/device buffers once (TRT 10 tensor API, `execute_async_v3` on a CUDA stream), with a lock around the single execution context. Preprocessing is identical to the pyfunc (letterbox 114, RGB, /255). It serves `/invocations` (MLflow scoring format), `/ping`, `/health` and `/metrics` (`coneops_infer_seconds`, `coneops_jetson_temp_c`, `coneops_jetson_gpu_util`).
- Gateway: `JETSON_URL=http://100.120.20.111:8002` in `.env`, so `backend=jetson` works without code changes. Prometheus scrapes the node.
- `scripts/jetson_deploy.sh <onnx> <tag>` does copy → on-device build → benchmark → restart.
- Incidents: (1) a remote `pkill -f 'uvicorn app:app'` matched its own SSH command line and killed the session (fixed with `pgrep -f '[u]vicorn …'`); (2) the node died with the SSH session until started with `setsid … & disown`; (3) some thermal zones return "No data available", which crashed `/metrics` until reads were made tolerant.
**Results:**
- `trtexec` on the Orin Nano, 1280 px FP16: p50 17.9 ms, **p95 18.3 ms**, 60 qps (AC3 target ≤ 25 ms, met at engine level).
- Inside the Python node: p50 26.8 / p95 27.2 ms. The extra ~9 ms is copying the 20 MB FP32 input from pageable memory; pinned buffers or uint8 upload with on-GPU normalisation would close most of it.
- Through the gateway over Tailscale: p50 108 / p95 166 ms. Same detections as the laptop model on the same frame (7 blue, 12 yellow).

**Laptop GPU fault (18:35):** the kernel logged NVIDIA Xid 31 (MMU fault, `CE2_PBDMA0`) and set "Node Reboot Required". New CUDA contexts fail with `cudaErrorUnknown` (999); the Jetson and the remote training box are unaffected. The reboot is deferred until the remote `train` stage has pulled its results, then evaluate/export/gate run on the recovered GPU.

## Iteration 8 — Self-grading against the evaluation guideline, then closing the gaps (14 Nov 2026)
**Objective:** Score the project against every rubric item (~16.3/20 before the viva) and fix the cheapest high-value gaps.
**Method and results:**
- *MLproject verified:* `mlflow run . -e evaluate --env-manager local -P weights=models/baseline.pt -P splits=test_fsoco` → run `926f8c6e` reproduced FSOCO mAP50-95 0.573.
- *Pipeline management console:* `POST /pipeline/run` (all or one stage, optionally forced), `GET /pipeline/jobs`, `GET /pipeline/jobs/{id}/log`, run by a host worker (`make worker`); the UI has a run control, a jobs table and log tails. A forced `validate` ran from the UI in 5.3 s with its real duration on the DAG. Drift alerts queue a retrain job. Incident: the first drift-triggered job found every stage stale after the reformat and started re-ingesting; it was stopped, outputs restored from the DVC cache and stages `dvc commit`ted; the gate is now idempotent per candidate run.
- *UI:* video upload with client-side frame sampling (one `/predict` per sampled frame, a clickable strip of annotated frames), a busy indicator, and a responsive layout below 900 px. E2E test with a 5.6 s WebM: 6 frames, 64 ms each.
- *Monitoring:* all 9 Prometheus targets up (gateway, inference container + native, Jetson, MLflow, nginx, node + laptop GPU, Pushgateway with persistence); 17-panel dashboard. The baseline was repackaged as **v4 @production** so inference exports `coneops_infer_seconds`. Drift windows for per-detection features are now sized in images: box-height PSI on 200 real test frames went from 0.30 to 0.08; every feature ≤ 0.08 and no alert.
- *Style + CI:* black (120, single quotes) + flake8 with 0 findings; docstrings on all public modules, classes and functions; `make ci` (lint, 41 tests, `dvc status`) as a git pre-push hook.
- *FSOCO-only control* (`ft_fsoco_control`, MLflow `f5e9c714`, 6,550 images, same recipe, early-stopped after 4 epochs with best = epoch 1):

| mAP50-95 | baseline | FSOCO-only | FSOCO + 3k sim |
|---|---|---|---|
| test_fsoco | **0.573** | 0.565 | 0.555 |
| test_sim | 0.230 | 0.179 | **0.608** |
| val | 0.449 | 0.429 | 0.586 |
| AP50 tiny (FSOCO) | **0.605** | 0.602 | 0.578 |

Even real-only fine-tuning loses 0.008 on FSOCO-test, so most of the drop comes from re-training the already-polished baseline at lr 3e-4, not from sim. Sim adds only −0.010 on real images but +0.43 on sim.
- *Far-cone mixed run* (`ft_far_mix`, MLflow `4a3e1ae0`): all FSOCO + 1,992 sim frames chosen for distant cones (the most boxes < 24 px tall per session: 14.8 far cones/frame vs 9.7 on average), lr0 1e-4 (3× lower), 5 epochs, ~49 min on 3 GPUs. Selection: `far_cone_frames()` in `src/train/data.py`; overrides via `train.py --set`.

| mAP50-95 (AP50 tiny / small) | baseline v1/v4 | FSOCO-only | FSOCO + 3k sim (v2) | FSOCO + 2k far-cone sim, lr 1e-4 |
|---|---|---|---|---|
| **test_fsoco** (gate) | **0.573** (0.605 / 0.853) | 0.565 (0.602 / 0.849) | 0.555 (0.578 / 0.848) | 0.556 (0.586 / 0.850) |
| test_sim | 0.230 (0.494 / 0.800) | 0.179 (0.414 / 0.683) | **0.608** (0.774 / 0.937) | 0.556 (0.776 / 0.936) |
| val (sim + real) | 0.449 | 0.429 | **0.586** | 0.564 |

**Conclusion of the experiments:** none of the fine-tunes beats the already-polished baseline on real images, so the gate keeps it in production (both experiments are tagged `gate: rejected` in MLflow). Choosing far-cone sim frames and lowering the LR recovered part of the tiny-cone loss on real images (0.578 → 0.586) and kept the sim gain on tiny/small cones (0.776 / 0.936), but sim appearance still pulls real accuracy down slightly. The sim→real gap (AC2) is consistent across all four models: sim data transfers to sim almost perfectly and to real cameras slightly negatively. Next, for real gains: domain randomisation/photometric augmentation on sim, mixing sim only in early epochs, or real Jetson captures (the deferred data source).
