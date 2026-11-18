# ConeOps — Test Plan

## 1. Scope & levels

| Level | Tool | What |
|---|---|---|
| Unit | pytest | Pure functions: projection, PSI, scene stats, class mapping, validation rules, NMS/letterbox, schemas |
| Integration | pytest + FastAPI `TestClient`, docker compose | Gateway ↔ inference, gateway ↔ MLflow, DVC stages on a 20-frame fixture dataset |
| End-to-end | pytest + `requests` against the running `serve` profile | Upload → detections → metrics visible in Prometheus → drift alert |
| Performance | `scripts/bench.py` | Ray throughput, `/predict` latency, Jetson TensorRT latency |

**Environment:** laptop (i7-13650HX, RTX 3050 6 GB, 7.4 GB RAM), Jetson Orin Nano + ZED 2i. Fixtures in `tests/fixtures/` (sample images with known labels, a short sim meta file, a tiny ONNX model).
**Entry:** code merged on `master`, `dvc status` clean. **Exit:** all P1 tests pass and the acceptance criteria are met.

## 2. Acceptance criteria

Taken from HLD §2: **AC1–AC8**. The test report records each one as measured value vs target, PASS/FAIL.

## 3. Test cases

| ID | Level | P | Component | Case | Expected |
|---|---|---|---|---|---|
| UT-01 | unit | 1 | label_sim | Cone straight ahead 10 m projects to image centre column | box centre x ≈ W/2 ± 2 px |
| UT-02 | unit | 1 | label_sim | Cone behind the camera / outside FOV | no box |
| UT-03 | unit | 1 | label_sim | Box smaller than `min_box_px` | dropped |
| UT-04 | unit | 1 | scene_stats | Black image → luma 0; blurred image → lower blur var than sharp | as stated |
| UT-05 | unit | 1 | drift.psi | Identical histograms | PSI ≈ 0 |
| UT-06 | unit | 1 | drift.psi | Shifted distribution | PSI > 0.2 |
| UT-07 | unit | 1 | DriftMonitor | Window rolls at N=200; alert only when max PSI > threshold | as stated |
| UT-08 | unit | 1 | ingest | Two near-identical frames (pHash dist ≤ 6) | one kept |
| UT-09 | unit | 1 | label | FSOCO `unknown_cone` | dropped; other names mapped to the 4 ids |
| UT-10 | unit | 1 | validate | Box out of [0,1], bad class id, cross-split duplicate | validation fails with a reason |
| UT-11 | unit | 1 | split | Same session never in two splits | as stated |
| UT-12 | unit | 1 | pyfunc | Letterbox + rescale round trip | boxes map back within 1 px |
| UT-13 | unit | 2 | gate | Candidate below `min_map_gain` or above latency budget | not promoted, exit 1 |
| UT-14 | unit | 2 | autolabel | Box with conf < `review_conf` | frame flagged `needs_review` |
| IT-01 | integ | 1 | gateway | `POST /predict` with valid JPEG (mock backend) | 200, schema valid, `X-Model-Version` set |
| IT-02 | integ | 1 | gateway | Non-image bytes | 400 `INVALID_IMAGE` |
| IT-03 | integ | 1 | gateway | 11 MB file | 413 `FILE_TOO_LARGE` |
| IT-04 | integ | 1 | gateway | `backend=foo`, `conf=2` | 400 `INVALID_PARAM` |
| IT-05 | integ | 1 | gateway | Backend down / slow | 503 / 504 with error envelope |
| IT-06 | integ | 1 | gateway | `GET /health` with Jetson down | 200 `degraded` |
| IT-07 | integ | 1 | inference | `POST /invocations` on the real container with a fixture image | detections match the expected classes |
| IT-08 | integ | 2 | gateway | `/models`, `/pipeline/runs`, `/pipeline/dag` against a local MLflow + repo | 200, non-empty |
| IT-09 | integ | 2 | gateway | `POST /drift/alert` with a Grafana payload | 202, line appended to queue |
| IT-10 | integ | 1 | pipeline | `dvc repro` on the fixture dataset | all stages green, MLflow run has the `git_commit` + `dvc_lock_md5` tags |
| IT-11 | integ | 2 | metrics | `/metrics` on gateway, inference, jetson | expected metric names present |
| E2E-01 | e2e | 1 | UI→API | Upload image in the Detect tab | boxes drawn, counts shown, no console errors |
| E2E-02 | e2e | 1 | monitoring | Send 200 sim-only frames to `/predict` | `coneops_drift_psi` > 0.2, Grafana alert fires ≤ 2 min (AC5) |
| E2E-03 | e2e | 2 | rollback | Move `@production` to the previous version and restart inference | `/health` shows the old version |
| E2E-04 | e2e | 2 | edge | `backend=jetson` | 200, `backend: "jetson"` |
| PT-01 | perf | 1 | ingest | Ray ingestion on the full raw set | frames/s, MB/s recorded (AC6) |
| PT-02 | perf | 1 | gateway | 200 sequential `/predict` requests at 1280 px | p95 ≤ 150 ms (AC8) |
| PT-03 | perf | 1 | jetson | 500 TensorRT inferences | p95 ≤ 25 ms (AC3) |

## 4. Reporting

Test results (totals, pass/fail per level, and the acceptance-criteria table) are in section 6 of [REPORT.md](../REPORT.md). Run `make test-unit` for unit and gateway integration tests, and `make test-live` against the running stack. The git `pre-push` hook runs the unit and integration suites.
