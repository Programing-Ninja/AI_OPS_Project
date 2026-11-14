# ConeOps — Low-Level Design

## 1. Services & ports

| Service | Port | Base URL (env var) |
|---|---|---|
| frontend (nginx) | 3000 (HTTP), 3443 (HTTPS, proxies `/api/` → gateway) | gateway = `https://<host>:3443/api` over HTTPS, else `http://<host>:8000`; override with `localStorage.coneops_api` |
| gateway | 8000 | — |
| inference (container, CPU ONNX) | 8001, metrics 9101 | `INFERENCE_URL` (default `http://inference:8001`) |
| inference (native GPU, `serve_native.sh`) | 8011, metrics 9111 | `INFERENCE_URL=http://host.docker.internal:8011` |
| jetson-node | 8002 (Tailscale/LAN) | `JETSON_URL` in `.env` (empty = backend disabled) |
| mlflow | 5000 | `MLFLOW_TRACKING_URI` |
| prometheus / alertmanager / pushgateway / grafana / node-exporter | 9090 / 9093 / 9091 / 3001 / 9100 | `PUSHGATEWAY_URL` |

Class ids are fixed everywhere: `0 blue, 1 yellow, 2 orange, 3 large_orange`. Boxes are `[x1, y1, x2, y2]` in pixels of the original image.

## 2. Gateway API (FastAPI)

All errors use one envelope:
```json
{"error": {"code": "INVALID_IMAGE", "message": "could not decode image", "request_id": "c0f3…"}}
```

| HTTP | code | When |
|---|---|---|
| 400 | `INVALID_IMAGE` | Bytes are not a decodable image |
| 400 | `INVALID_PARAM` | Bad query value (e.g. `backend=foo`, `conf>1`) |
| 413 | `FILE_TOO_LARGE` | Upload > `MAX_UPLOAD_MB` (default 10) |
| 415 | `UNSUPPORTED_TYPE` | Content type not jpeg/png/webp |
| 503 | `BACKEND_UNAVAILABLE` | Inference/Jetson unreachable |
| 504 | `BACKEND_TIMEOUT` | Backend slower than `BACKEND_TIMEOUT_S` (default 5) |
| 404 | `NOT_FOUND` | Unknown pipeline job id (log endpoint) |
| 502 | `UPSTREAM_ERROR` | MLflow/Prometheus/DVC call failed |
| 500 | `INTERNAL` | Unhandled; logged with stack trace and `request_id` |

### 2.1 `POST /predict`
Detect cones in one image.

| Input | Type | Default |
|---|---|---|
| `file` (multipart) | image/jpeg, image/png, image/webp | required |
| `backend` (query) | `local` \| `jetson` | `local` |
| `conf` (query) | float 0–1 | 0.25 |
| `annotate` (query) | bool: also return a JPEG overlay | false |

**200**
```json
{
  "detections": [{"cls": 0, "label": "blue", "conf": 0.91, "box": [412.0, 300.5, 440.2, 352.0]}],
  "counts": {"blue": 5, "yellow": 4, "orange": 0, "large_orange": 2},
  "latency_ms": {"total": 48.2, "backend": 31.7, "infer": 14.9},
  "model_version": "7",
  "backend": "local",
  "image": {"width": 1280, "height": 720},
  "drift": {"max_psi": 0.04, "alert": false},
  "overlay_b64": null
}
```
Header: `X-Model-Version: 7`, `X-Request-ID`.

### 2.2 `GET /health`
**200** `{"status": "ok"|"degraded", "backends": {"local": "up", "jetson": "down"}, "mlflow": "up", "model_version": "7"}`. Returns `degraded` (still 200) when any dependency is down.

### 2.3 `GET /models`
Registered versions of `coneops` from the MLflow Registry.
**200** `{"models": [{"version": "7", "aliases": ["production"], "run_id": "ab12…", "git_commit": "40f284f", "created": "2026-11-10T12:00:00Z", "metrics": {"fsoco_test/map50_95": 0.61, "p95_latency_ms": 18.2}}]}`

### 2.4 `GET /pipeline/runs?limit=20`
Merges MLflow runs and Pushgateway stage metrics.
**200** `{"runs": [{"run_id": "…", "name": "train", "status": "FINISHED"|"FAILED"|"RUNNING", "start": "…", "duration_s": 5321, "params": {…}, "metrics": {…}, "tags": {"git_commit": "…", "dvc_lock_md5": "…"}}]}`

### 2.5 `GET /pipeline/dag`
Built from `dvc.yaml` (edge = a stage depends on another stage's out) plus `dvc.lock` (`locked`) and the Pushgateway's last status/duration/throughput per stage. `status` is `ok`, `failed` or `unknown` (never pushed).
**200** `{"nodes": [{"id": "ingest", "cmd": "python -m src.data.ingest_ray", "locked": true, "status": "ok", "last_duration_s": 212, "throughput": {"frames_s": 202.1, "mb_s": 152.0}}], "edges": [["label_sim", "ingest"]]}`

### 2.6 `GET /drift`
**200** `{"window": 200, "n": 143, "features": {"luma": 0.03, "saturation": 0.11, "blur": 0.02, "box_h": 0.07, "conf": 0.05}, "max_psi": 0.11, "threshold": 0.2, "alert": false, "reference_version": "7"}`. Features are scored once ≥ 30 images are in the window (`n` counts images). `conf`/`box_h` add one value per detection, so their windows hold 200 × 25 values (≈ 200 images).

### 2.7 `POST /drift/alert`
Alertmanager webhook receiver (route for `InputDrift`). Body: the Alertmanager JSON (fields used: `status`, `alerts[].labels`).
**202** `{"queued": true, "queue_len": 1, "job": "<pipeline job id>"}`. Appends `{"ts", "reason", "labels", "max_psi", "model_version", "job"}` to `retrain_queue.jsonl` and, for firing alerts, queues a pipeline job `all` (§2.8).

### 2.8 `POST /pipeline/run`
Pipeline console: queue a DVC run for the host worker (`scripts/pipeline_worker.py`, `make worker`).
Body `{"target": "all" | <stage>, "force": false, "reason": "manual (UI)"}`. `force` re-runs only that stage (`dvc repro --force --single-item`).
**202** `{"id": "20261114-143229-6658", "target": "validate", "force": true, "reason": "manual (UI)", "queued": 1794666749.4}`. **400** `INVALID_PARAM` for an unknown stage.

### 2.9 `GET /pipeline/jobs?limit=20`
**200** `{"jobs": [{"id", "target", "force", "reason", "queued", "state": "queued"|"running"|"succeeded"|"failed", "cmd", "started", "finished", "duration_s", "exit_code"}], "worker": "up"}`. Queue = `logs/pipeline_queue.jsonl` (appended by the gateway), state = `logs/pipeline_jobs.json` (written atomically by the worker only).

### 2.10 `GET /pipeline/jobs/{id}/log?tail=80`
**200** `text/plain` tail of `logs/jobs/<id>.log`. **404** `NOT_FOUND`.

### 2.11 `GET /metrics`
Prometheus text exposition (see §6).

## 3. Inference contract — `POST /invocations` (inference :8001 and jetson-node :8002)

MLflow pyfunc scoring format (identical on both backends):
```json
{"dataframe_split": {"columns": ["image_b64", "conf"], "data": [["/9j/4AAQ…", 0.25]]}}
```
**200**
```json
{"predictions": [{"boxes": [[412.0, 300.5, 440.2, 352.0]], "scores": [0.91], "classes": [0], "infer_ms": 14.1}]}
```
Also: `GET /ping` → 200 (MLflow), `GET /version` → MLflow version; jetson-node adds `GET /health` → `{"engine": "coneops_v7_fp16.engine", "imgsz": 1280}` and `GET /metrics`.

## 4. Modules & classes

```
src/common/   config.py (load params.yaml + sim camera), log.py (file + stderr logger), metrics.py (push_stage_metrics)
src/collect/  fsds_capture.py, jetson_capture.py      scripts/  sim.sh (start/stop FSDS), collect_sim.sh (all maps)
src/data/     ingest_ray.py, label_sim.py, validate.py, split.py, scene_stats.py
src/train/    data.py (split lists → YOLO yaml, per-source caps), train.py (local or remote DDP fit + MLflow), evaluate.py, metrics.py (AP by size), export.py, gate.py, pyfunc_model.py
services/gateway/   app.py (FastAPI routes, error envelope, Prometheus metrics), drift.py (psi, DriftMonitor)
services/frontend/  index.html, app.js, style.css (served by nginx)
services/Dockerfile one image for mlflow / inference / gateway        monitoring/  prometheus.yml, alerts.yml, alertmanager.yml, grafana/
services/jetson/    app.py (FastAPI + `TrtEngine`: TRT 10 tensor API, cuda-python buffers, one context behind a lock)
```

| Class / function | Responsibility |
|---|---|
| `scene_stats(img, boxes=None) -> dict` | luma, saturation, blur (Laplacian variance), box area, n_cones. Shared by ingest, export and gateway, so training and serving compute features identically. |
| `project_cones(cones, cam_t, cam_q, ground_z, cam, depth) -> boxes` | Sim ground truth: pinhole projection of the cone base and apex, ± half-width; drops boxes that are behind the camera, too small (< `min_box_px`), truncated (< `min_visible_frac` visible) or occluded (planar depth at box centre < distance − margin) |
| `ConeModel(mlflow.pyfunc.PythonModel)` | `load_context` creates the ONNX session (CUDA if available, else CPU; FP16 or FP32 input picked from the graph), warms it up and starts the `:9101` metrics server; `predict` decodes, letterboxes, runs ONNX (end-to-end head, no NMS needed), filters by conf and rescales |
| `BACKENDS = {'local': INFERENCE_URL, 'jetson': JETSON_URL}` | the gateway posts the same `/invocations` body to either URL |
| `DriftMonitor(reference, window, threshold)` | `update(stats)`, `psi() -> dict`, `alert -> bool` |
| `psi(ref_hist, cur_hist, eps=1e-4)` | `Σ (c − r)·ln(c / r)` over bins shared with the reference |

## 5. Data schemas

**`data/interim/manifest.parquet`** (one row per raw image, written by `ingest`)

| column | type | notes |
|---|---|---|
| frame_id | str | `{source}/{session}/{stem}` |
| source | str | `sim` \| `fsoco` (\| `jetson` later) |
| session | str | sim `<map>_<scenario>`, FSOCO team prefix; the dedup group |
| src, lbl | str | raw image / raw label paths |
| path, label_path | str | repo-relative paths in `data/interim/frames/{images,labels}/…` (long side ≤ `ingest.max_side`) |
| hint | str | `test` for FSOCO `val` (the baseline's held-out set), else empty |
| label_source | str | `gt_sim` \| `fsoco` \| `teacher` \| `human` |
| orig_w, orig_h, width, height | int | before / after resize |
| luma, saturation, blur | float | `scene_stats()`; blur = Laplacian variance at 640 px width |
| phash | str | 256-bit pHash, 64 hex chars |
| n_boxes, n_blue, n_yellow, n_orange, n_large_orange, min_box_px | int/float | label stats after clipping |
| boxes_clipped | int | boxes clipped back inside the image |
| bytes_in, ok, error, has_label, dup, blurry | — | throughput / quality flags |

**`data/processed/`** (written by `split`): `{train,val,test_fsoco,test_sim}.txt` (repo-relative image paths, one per line) plus `splits.parquet` (`frame_id, source, session, path, label_path, split`).

**Labels:** YOLO txt (`cls cx cy w h`, normalised). Jetson frames also store per-box distance in metres from ZED depth, in `labels_meta/*.json`.
**Drift reference** (`drift_reference.json`, an MLflow artifact): `{feature: {"bins": [...], "hist": [...]}}`.
**Sim capture** (`raw/sim/<map>_<scenario>/`): `NNNNNN.jpg` (1280×720, q95), `NNNNNN_depth.png` (320×180 uint16 mm, planar depth), plus
- `session.json`: `{"map", "scenario", "tod", "fog", "rain", "wet", "camera": {"width", "height", "fov_deg", "depth_size"}, "cones": [{"xyz": [x, y], "color"}], "n_frames", "created"}`, with cones in ENU metres relative to the car start (static per map)
- `frames.jsonl`: one line per frame, `{"idx", "cam_t": [x, y, z], "cam_q": [w, x, y, z], "ground_z"}`, where the camera pose is ENU world and the body frame is x fwd, y left, z up

## 6. Prometheus metrics

| Metric | Type | Labels | Source |
|---|---|---|---|
| `coneops_requests_total` | counter | endpoint, status | gateway |
| `coneops_request_latency_seconds` | histogram | endpoint, backend | gateway |
| `coneops_backend_latency_seconds` | histogram | backend | gateway |
| `coneops_detections_total` | counter | cls | gateway |
| `coneops_confidence` | histogram | cls | gateway |
| `coneops_drift_psi` | gauge | feature | gateway |
| `coneops_model_version` | gauge | backend | gateway |
| `coneops_infer_seconds` | histogram | — | inference :9101 (native :9111), jetson |
| `coneops_jetson_gpu_util`, `coneops_jetson_temp_c` | gauge | — | jetson |
| `coneops_stage_duration_seconds` | gauge | stage | Pushgateway |
| `coneops_stage_throughput` | gauge | stage, unit | Pushgateway |
| `coneops_stage_status` | gauge (1 ok / 0 fail) | stage | Pushgateway |
| `node_*` | — | — | node-exporter |
| `coneops_gpu_util_percent`, `coneops_gpu_memory_used_mb`, `coneops_gpu_temp_c`, `coneops_gpu_power_w` | gauge | gpu | laptop GPU via `scripts/gpu_metrics.sh` → node-exporter textfile collector |
| `mlflow_http_request_total`, `mlflow_http_request_duration_seconds` | counter / histogram | method, status | MLflow server (`--expose-prometheus`) |
| `nginx_http_requests_total`, `nginx_connections_*` | counter / gauge | — | nginx `stub_status` via nginx-prometheus-exporter |

Alert rules (`monitoring/alerts.yml`): `InputDrift` `max(coneops_drift_psi) > 0.2 for 1m` → Alertmanager → `POST /drift/alert`; `HighErrorRate` 5xx ratio > 5 % for 2m; `SlowInference` backend p95 > 200 ms for 2m.

## 7. DVC stages

| Stage | cmd | deps | outs / metrics |
|---|---|---|---|
| label_sim | `python -m src.data.label_sim` | `data/raw/sim`, `label_sim.py` | `data/interim/labels/sim`; metrics `reports/label_sim.json` |
| ingest | `python -m src.data.ingest_ray` | `data/raw/{sim,fsoco}`, sim labels, `ingest_ray.py`, `scene_stats.py` | `data/interim/frames`, `manifest.parquet`; metrics `reports/ingest.json` |
| train_teacher *(deferred)* | `python -m src.train.train_teacher` | FSOCO subset | `models/teacher.pt`; `reports/teacher.json` |
| autolabel *(deferred)* | `python -m src.data.autolabel` | manifest, teacher.pt | `data/interim/labels_teacher`, `review_queue.csv` |
| validate | `python -m src.data.validate` | manifest, frames | `reports/validate.json` (exit 1 on failure) |
| split | `python -m src.data.split` | manifest, `reports/validate.json` | `data/processed/*.txt`, `splits.parquet`; metrics `reports/split.json` |
| train | `python -m src.train.train` (also `mlflow run . -e train`) | processed, baseline.pt, `params.yaml:train` | `models/candidate.pt`; `reports/train.json` (MLflow run id) |
| eval_baseline / evaluate | `python -m src.train.evaluate --weights … --name …` | baseline.pt / candidate.pt, processed | `reports/eval_{baseline,candidate}.json` |
| export | `python -m src.train.export` | candidate.pt, manifest | `models/candidate.onnx` (FP16), `drift_reference.json`; `reports/export.json` |
| gate | `python -m src.train.gate` | eval.json, onnx | `reports/gate.json` (exit 1 when not promoted) |

Every stage logs timestamped lines to `logs/<stage>.log` and pushes duration, throughput and status to the Pushgateway in a `finally:` block, so failures are visible too.
