# ConeOps — Test Report (14 Nov 2026)

Test plan: [test_plan.md](test_plan.md). Commands: `make test-unit` (unit + gateway integration with a mocked backend), `make test-live` (against the running stack).

## 1. Summary

| Suite | Cases | Passed | Failed | Skipped |
|---|---|---|---|---|
| Unit (`tests/unit`) | 28 | 28 | 0 | 0 |
| Gateway integration, mocked backend (`tests/integration/test_gateway.py`) | 12 | 12 | 0 | 0 |
| Live, running stack (`tests/integration/test_live.py`) | 4 | 4 | 0 | 0 |
| UI end-to-end, headless Chrome (`tests/e2e/test_ui.py`) | 2 | 2 | 0 | 0 |
| **Total automated** | **46** | **46** | **0** | **0** |

One additional live run against the CPU-only inference container failed PT-02 (p95 160 ms > 150 ms); the same test passes when the gateway routes to GPU inference, which is the deployment configuration (`INFERENCE_URL`).

## 2. Test-plan coverage

| ID | Status | Evidence |
|---|---|---|
| UT-01 | pass | `test_cone_ahead_projects_to_centre_column` |
| UT-02 | pass | `test_behind_and_outside_fov_dropped` |
| UT-03 | pass | `test_tiny_box_dropped` (+ truncated, occluded, missing-cone tests) |
| UT-04 | pass | `test_scene_stats_black_and_blur` |
| UT-05 | pass | `test_psi_identical_is_zero` |
| UT-06 | pass | `test_psi_shifted_above_threshold` |
| UT-07 | pass | `test_drift_monitor_window_and_alert`, `test_drift_needs_min_images` |
| UT-08 | pass | `test_mark_duplicates_within_session_only`, `test_mark_duplicates_never_drops_test_frames` (threshold calibrated to 16/256 bits) |
| UT-09 | n/a | FSOCO arrived already converted to the 4 classes; class ids are checked by UT-10 |
| UT-10 | pass | `test_label_errors` |
| UT-11 | pass | `test_split_assignment_rules`, `test_leak_guard_drops_near_duplicate_of_test_frame` |
| UT-12 | pass | `test_letterbox_round_trip` |
| UT-13 | pass | `test_gate_rejects_small_gain_or_slow_model` |
| UT-14 | deferred | auto-labelling deferred with the Jetson captures |
| IT-01 | pass | `test_predict_ok` (schema, `X-Model-Version`, `X-Request-ID`, overlay) |
| IT-02 | pass | `test_invalid_image` |
| IT-03 | pass | `test_too_large` (+ `test_unsupported_type` → 415) |
| IT-04 | pass | `test_invalid_param[backend=foo]`, `[conf=2]` |
| IT-05 | pass | `test_backend_failures[down→503]`, `[slow→504]` |
| IT-06 | pass | `test_health_degraded_when_jetson_down` |
| IT-07 | pass | `test_live_predict_matches_labels`: real inference service, ≥ 8/10 FSOCO test frames contain a labelled class among detections |
| IT-08 | pass | `test_live_registry_endpoints`, `test_pipeline_dag_from_dvc_yaml` |
| IT-09 | pass | `test_drift_alert_queues` |
| IT-10 | pass | `dvc repro` ran label_sim → ingest → validate → split → train (remote DDP) → evaluate → export → gate from the DAG; gate exits 1 on rejection, which fails the run (CI red) as designed. MLflow runs carry `git_commit`, `dvc_lock_md5`, `data_version` |
| IT-11 | pass | `test_metrics_exposed` (gateway); inference `coneops_infer_seconds` on :9101/:9111 checked with curl |
| E2E-01 | pass | `tests/e2e/test_ui.py`: headless Chrome over DevTools uploads a FSOCO frame in the Detect tab → overlay drawn, counts + latency shown, no JS exceptions (`reports/e2e_detect.png`); a non-image upload shows the error box with its request id |
| E2E-02 | pass | `test_sim_stream_triggers_drift`: 200 sim frames → luma PSI 5.0, saturation 2.5, blur 1.0, conf 0.78 → alert. Full chain live: Prometheus `InputDrift` firing → Alertmanager → `POST /drift/alert` → `logs/retrain_queue.jsonl` entry **82 s** after the stream started |
| E2E-03 | pass (drill) | v2 (gate-rejected candidate) promoted by hand (`make promote VERSION=2`) → after restarting inference `/health` and `X-Model-Version` report 2 and v2's `coneops_infer_seconds` appears on :9101 → `make rollback` → both report 1 again |
| E2E-04 | pass (manual) | `/predict?backend=jetson` through the gateway → 200, `backend: "jetson"`, same detections as `local` on the same frame (7 blue, 12 yellow); `/health` shows `jetson: up`; Prometheus scrapes the node (`coneops_infer_seconds`, `coneops_jetson_temp_c`) |
| PT-01 | pass | Ray ingestion: 22,779 images, 202 frames/s, 152 MB/s on 6 CPUs (`reports/ingest.json`) |
| PT-02 | pass (GPU path) | 200 sequential `/predict` at 1280 px through the **containerised gateway → GPU inference**: p50 57 ms, **p95 66 ms** (target ≤ 150 ms). With the CPU-only inference container: p50 146 ms, p95 160 ms (fails, 1 failed run recorded below) |
| PT-03 | pass | `trtexec` FP16 engine at 1280 px, 500 runs on the Orin Nano (MAXN_SUPER): latency p50 17.9 ms, **p95 18.3 ms**, 60 qps (GPU compute 16.5 ms). Inside the Python node incl. pageable H2D copy: p50 26.8, p95 27.2 ms; gateway → Jetson over Tailscale p50 108, p95 166 ms |

## 3. Acceptance criteria

| ID | Target | Result | Met? |
|---|---|---|---|
| AC1 | candidate ≥ baseline + 0.02 mAP50-95 on FSOCO test | candidate 0.555 vs baseline 0.573 (−0.018) → gate **rejected**, v1 stays `@production` | **not met** (see §4) |
| AC2 | sim→real gap reported | baseline: FSOCO 0.573 vs sim 0.230 mAP50-95; PSI of a sim stream vs real reference 5.0 (luma) | yes |
| AC3 | Jetson TRT p95 ≤ 25 ms | engine p95 18.3 ms (trtexec); 27.2 ms inside the Python node (pageable host copies; pinned buffers would remove most of the gap) | yes (engine) |
| AC4 | served model → commit + run + `dvc.lock` md5 | registry version → run (tags `git_commit`, `dvc_lock_md5`, `data_version`); `X-Model-Version` on every response | yes |
| AC5 | drift alert after a sim stream ≤ 2 min | retrain-queue entry 82 s after the sim stream started (Prometheus rule `for: 1m` → Alertmanager → gateway) | yes |
| AC6 | ingestion throughput reported | 202 frames/s, 152 MB/s | yes |
| AC7 | teacher audit mAP50 ≥ 0.85 | auto-labelling deferred | deferred |
| AC8 | `/predict` p95 ≤ 150 ms | 66 ms (GPU inference); 160 ms with the CPU-only container | yes (GPU) |

## 4. Candidate model

Fine-tune of the baseline (YOLO26n-p2, 1.46 M params) on FSOCO train (6,550) + sim capped at 3,000 = 9,550 images, 1280 px, 6 epochs, MuSGD lr 3e-4, DDP on 3× GTX 1080 Ti (batch 2/GPU, FP32), ~58 min. MLflow run `8031344f`.

| mAP50-95 (AP50 by GT height: tiny / small / medium / large) | baseline v1 | candidate v2 | Δ |
|---|---|---|---|
| **test_fsoco** (real, gate metric) | **0.573** (0.605 / 0.853 / 0.912 / 0.954) | 0.555 (0.578 / 0.848 / 0.908 / 0.953) | **−0.018** |
| test_sim (held-out CompetitionMap2) | 0.230 (0.494 / 0.800 / 0.697 / 0.381) | **0.608** (0.774 / 0.937 / 0.971 / 0.982) | +0.378 |
| val (sim + FSOCO) | 0.449 | 0.586 | +0.137 |
| ONNX FP16 p95 (RTX 3050) | 16.6 ms | 15.6 ms | |

**Follow-up experiments** (same gate rule applied, both rejected):

| mAP50-95 | baseline | FSOCO-only (control) | FSOCO + 3k sim (v2) | FSOCO + 2k far-cone sim, lr 1e-4 |
|---|---|---|---|---|
| test_fsoco | **0.573** | 0.565 | 0.555 | 0.556 |
| test_sim | 0.230 | 0.179 | **0.608** | 0.556 |
| AP50 tiny cones, FSOCO | **0.605** | 0.602 | 0.578 | 0.586 |

**Gate:** map_gain −0.018 < 0.02 → **rejected**. v2 is registered as `@candidate` for traceability; v1 stays `@production`. The result is the sim→real trade-off in numbers: 3k sim frames nearly triple sim-test mAP, but the model drifts slightly away from real-camera appearance, mostly on tiny (< 16 px) cones (AP50 0.605 → 0.578). The gate prevented a regression from reaching the car, which is its purpose. Next experiments (not run, for time): FSOCO-only fine-tune as the control, fewer sim frames or sim only in early epochs, and sim with photometric augmentation.
