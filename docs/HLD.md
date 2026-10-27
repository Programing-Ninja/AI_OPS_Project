# ConeOps — High-Level Design

## 1. Problem & business goal

A driverless Formula Student car finds the track boundaries by detecting coloured cones: blue (left), yellow (right), orange and large orange (start/finish). The detector runs on a Jetson Orin Nano. Today, data collection, labelling, training and deployment are manual. Nobody can say which weights are on the car, what data they were trained on, or whether they beat the previous version. Detectors trained on simulator images also degrade on real images (the **sim→real gap**).

ConeOps is a reproducible, monitored lifecycle for the cone detector: **collect → ingest → label → train → evaluate → gate → serve (laptop + Jetson) → monitor drift → retrain**.

## 2. Success metrics (acceptance criteria)

| ID | Metric | Target |
|---|---|---|
| AC1 | mAP@50-95 on FSOCO test split vs baseline `best.pt` (1280 px) | ≥ baseline + 0.02 |
| AC2 | Sim→real gap reported for sim-only vs sim+real models | Both mAPs and PSI logged in MLflow |
| AC3 | Jetson TensorRT FP16 p95 latency at deployed imgsz | ≤ 25 ms |
| AC4 | Every served model → git commit + MLflow run ID + `dvc.lock` md5 | 100 % |
| AC5 | Drift alert fires after a sim-only image stream is sent to the API | ≤ 2 min |
| AC6 | Ray ingestion throughput reported | frames/s and MB/s in `reports/ingest.json` |
| AC7 | Teacher auto-label quality on the hand-verified audit set | mAP@50 ≥ 0.85 |
| AC8 | `/predict` p95 latency on the laptop (gateway → inference, 1280 px) | ≤ 150 ms |

## 3. Scope

**In scope:** single-frame 2D cone detection (4 classes), image upload and client-side video frame sampling in the UI, laptop and Jetson inference backends, drift monitoring, gated retraining.
**Out of scope:** cone depth / 3D localisation (stretch goal), tracking across frames, control or planning, cloud anything.

## 4. Architecture

![architecture](architecture.png)

| Block | Responsibility | Tech |
|---|---|---|
| FSDS simulator | Renders track frames. The API gives car pose and referee cone positions, which become ground-truth labels. | AirSim/UE4, `fsds` Python client |
| Jetson + ZED 2i | Captures real SVO2 recordings, and later serves the model at the edge | ZED SDK, TensorRT |
| FSOCO | Public, human-labelled real cone dataset; used as the gold test set and for teacher training | — |
| ingest | Decode SVO2/PNG/JPEG → sample → pHash dedup → per-frame scene stats → Parquet manifest | **Ray Data** |
| label | Projects sim cones to 2D boxes; converts FSOCO to YOLO with the class map | NumPy |
| train_teacher / autolabel | YOLO11x trained on FSOCO pseudo-labels the Jetson frames; low-confidence frames go to a review queue | Ultralytics, Ray GPU actor |
| validate | Data quality gate (box bounds, class ids, empty-frame ratio, cross-split duplicates, class balance) | pandas |
| split | Session-grouped train/val/test split plus a 150-frame Jetson audit set | — |
| train / evaluate | Trains the student YOLO11n, evaluates it on FSOCO-test, Jetson-audit and sim-test, and logs to MLflow | Ultralytics, MLflow |
| export / gate | ONNX export plus drift reference histograms; gate checks mAP and latency, then registers the model and sets alias `@production` | ONNX, MLflow Registry |
| inference | Serves `models:/coneops@production` as an MLflow pyfunc on ONNXRuntime | `mlflow models serve` |
| gateway | The single REST API for the UI: validation, backend routing, drift computation, pipeline/registry aggregation, `/metrics` | FastAPI |
| jetson-node | Same `/invocations` contract as inference, backed by a TensorRT engine built on the device | FastAPI, TensorRT |
| frontend | Static UI: Detect, Pipeline, Monitoring, Manual | nginx, HTML/JS |
| monitoring | Scrapes every component; Grafana dashboards and drift alert | Prometheus, Pushgateway, Grafana |

## 5. Design choices & rationale

| Decision | Alternatives | Why |
|---|---|---|
| **Ray Data** for ingestion | Spark, K8s | Python-native, lighter on RAM (7.4 GB host); GPU actors make the teacher auto-labeller parallel in the same framework; already used in Assignment 3 |
| **DVC DAG as CI** | GitHub Actions, Jenkins | Guidelines forbid cloud; `dvc repro` reruns only stale stages; `dvc dag` is the CI diagram; `gate` fails the run on regression |
| **Teacher → student auto-labelling** | Hand-label all Jetson frames | Thousands of frames are too many to hand-label. A large model trained on FSOCO labels them, a 150-frame hand-verified audit set measures label quality, and the student is never evaluated against teacher labels only (leakage guard). |
| **Sim labels by projection** | Segmentation camera | Referee cone positions plus the car pose give exact 3D boxes. A depth check handles occlusion. No extra sim sensors are needed. |
| **SVO2 LOSSLESS** on the Jetson | H.264 MP4 | The Orin Nano has no hardware encoder. SVO2 keeps stereo, depth and IMU, so cone distance is available for distance-binned AP. |
| **Session-grouped split** | Random frame split | Neighbouring frames are near-duplicates; a random split leaks them between train and test |
| **MLflow Registry aliases** (`@production`, `@previous`) | Stages (deprecated) | Rollback means moving an alias and restarting inference, with no rebuild |
| **ONNXRuntime serving image**, separate from the training image | Serve with PyTorch | Image a few hundred MB instead of about 10 GB, fast start-up, the same ONNX goes on to TensorRT |
| **Gateway in front of MLflow serve** | UI calls MLflow directly | Keeps the UI decoupled from model internals; one place for validation, routing, drift, auth and metrics |
| **Same `/invocations` contract** on laptop and Jetson | Different APIs | The gateway swaps backends without code changes (Strategy pattern) |
| **Static HTML/JS frontend** | React, Streamlit | Least code. Strictly decoupled from the backend: it calls only the gateway at a configurable `API_BASE`. |
| **Two compose profiles** (`serve`, `pipeline`) | One stack | 7.4 GB RAM can't run Ray, training and the full serving and monitoring stack together; the profiles isolate them deliberately |
| **Pushgateway** for pipeline stages | None | DVC stages are short-lived batch jobs that Prometheus can't scrape, so each stage pushes its duration, throughput and status |
| **Self-signed TLS** on gateway and frontend | Plain HTTP | Encryption in transit (a guidelines best practice); secrets in `.env`, which is not committed |

**Paradigm.** Pipeline stages are functional: each is a pure `main(params) -> outputs` script with its deps and outs declared in `dvc.yaml`. Services are object-oriented where state exists: an `InferenceBackend` interface with `LocalBackend` and `JetsonBackend`, a `DriftMonitor` with a rolling window, and an `MlflowClient` wrapper.

## 6. Data flow & versioning

1. Raw data (`data/raw/{sim,jetson,fsoco}`) is tracked with `dvc add`. Everything after that is a DVC stage output.
2. Each MLflow run is tagged with `git_commit`, `dvc_lock_md5`, `data_version` (the md5 of the split dir) and `teacher_version`.
3. Gate registers the model as `coneops` version *N* and, if it passes, moves `@production` to N and `@previous` to the old N.
4. Responses carry an `X-Model-Version` header, so every prediction can be traced back to its commit and data.

## 7. Monitoring & retraining loop

- **Ops metrics:** request rate, latency histograms, errors (gateway, inference, Jetson), host CPU/RAM/GPU (node-exporter, Jetson tegrastats), pipeline stage durations and throughput (Pushgateway).
- **Model metrics:** per-class detection counts, mean confidence, boxes per frame.
- **Drift:** for each scene stat (luma, saturation, blur, mean box area, confidence), the gateway keeps a rolling window of the last 200 requests and computes PSI against the reference histogram exported with the model. Grafana alerts when max PSI > 0.2 for 1 min, and the alert webhook hits `POST /drift/alert` on the gateway. The gateway logs it and appends to `retrain_queue.jsonl`. A host-side watcher runs `dvc repro` with any new Jetson captures, and the gate then decides whether to promote.

## 8. Deployment

| Profile | Services | Approx RAM |
|---|---|---|
| `serve` | frontend, gateway, inference, mlflow, prometheus, pushgateway, grafana, node-exporter | ~2.5 GB |
| `pipeline` | ray-head (+ trainer container launched by `mlflow run`), mlflow, pushgateway | ~4 GB |
| edge | jetson-node on the Orin Nano (systemd or docker), scraped by the laptop's Prometheus over LAN | — |

## 9. Risks

| Risk | Mitigation |
|---|---|
| ZED SDK not available for the Jetson's JetPack 7.2.1 | Check in Iteration 2; fallback: capture on the laptop with the ZED connected over USB |
| Teacher labels too noisy | Audit set (AC7), review queue, confidence threshold in `params.yaml` |
| RAM exhaustion | Compose profiles, Ray `num_cpus` cap, batch sizes in params |
| Sim frames look too different to help | That gap is itself the drift result (AC2); real data carries the final model |
