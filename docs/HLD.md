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
| FSOCO | Public, human-labelled real cone dataset; its held-out val split is the gold test set; its train split is the real-domain training data | — |
| ingest | Decode SVO2/PNG/JPEG → sample → pHash dedup → per-frame scene stats → Parquet manifest | **Ray Data** |
| label | Projects sim cones to 2D boxes; converts FSOCO to YOLO with the class map | NumPy |
| train_teacher / autolabel | *(deferred until Jetson captures exist)* A large model trained on FSOCO pseudo-labels Jetson frames; low-confidence frames go to a review queue | Ultralytics |
| validate | Data quality gate (box bounds, class ids, empty-frame ratio, cross-split duplicates, class balance) | pandas |
| split | Session-grouped train/val/test split plus a 150-frame Jetson audit set | — |
| train / evaluate | Fine-tunes the baseline YOLO26n-p2 (1.46 M params) on FSOCO + capped sim with DDP on a remote multi-GPU box over SSH; evaluates on FSOCO-test, sim-test and val (incl. AP by box size); logs to MLflow on the laptop | Ultralytics, MLflow |
| export / gate | ONNX export plus drift reference histograms; gate checks mAP and latency, then registers the model and sets alias `@production` | ONNX, MLflow Registry |
| inference | Serves `models:/coneops@production` (FP16 ONNX) as an MLflow pyfunc on ONNXRuntime: CUDA when run natively, CPU in the container | `mlflow models serve` |
| gateway | The single REST API for the UI: validation, backend routing, drift computation, pipeline/registry aggregation, `/metrics` | FastAPI |
| jetson-node | Same `/invocations` contract as inference, backed by a TensorRT engine built on the device | FastAPI, TensorRT |
| frontend | Static UI: Detect, Pipeline, Models, Monitoring, Help | nginx, HTML/JS |
| monitoring | Scrapes every component; alert rules route the drift alert to the gateway's retrain queue; Grafana dashboards | Prometheus, Pushgateway, Alertmanager, Grafana, node-exporter |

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
| **Compose runs serving + monitoring only; the pipeline runs natively** | Training container | A CUDA PyTorch image is ~10 GB to download on a 1 MB/s link, and the laptop's 6 GB GPU / 7.4 GB RAM cannot train at 1280 px with batch > 2. Pipeline stages run with DVC in the pinned conda env; `train` ships the job to a remote GPU box. |
| **Remote multi-GPU training over SSH** | Train on the laptop (batch 2, ~8 img/s) | The `train` stage rsyncs code + split lists, launches a detached DDP job on 3 GPUs, polls, and pulls the run back; MLflow logging stays local so the registry has one source of truth. |
| **FP16 ONNX export** | FP32 ONNX | FP32 ONNXRuntime-CUDA on the 3050 measured p95 30.6 ms (over the 30 ms gate); FP16 halves it (16.6 ms) with matching boxes |
| **Drift reference = real-camera (FSOCO) training frames** | Whole mixed train set | The car runs on real cameras; a reference that is 60 % sim makes real frames look drifted. With an FSOCO reference, real test frames sit near PSI 0 and sim/fog streams alarm. |
| **Pipeline console = gateway queue + host worker** | Run DVC inside the gateway container | The container has no DVC, data or GPU; the gateway only appends jobs, and a host worker runs `dvc repro` and reports state/logs back. Drift alerts use the same queue, which closes the retrain loop. |
| **Pushgateway** for pipeline stages | None | DVC stages are short-lived batch jobs that Prometheus can't scrape, so each stage pushes its duration, throughput and status |
| **TLS at the nginx edge** (`https://localhost:3443`, self-signed via `make certs`) | TLS in every service | nginx terminates TLS and proxies `/api/` to the gateway, so the browser talks to one encrypted origin. Plain :3000/:8000 stay for local debugging. Certs and `.env` are not committed. |

**Paradigm.** Pipeline stages are functional: each is a pure `main(params) -> outputs` script with its deps and outs declared in `dvc.yaml`. Services are object-oriented where state exists: `ConeModel` (pyfunc wrapping the ONNX session) and `DriftMonitor` (rolling window + PSI). Backends are just URLs sharing one `/invocations` contract, so the gateway routes by name without backend classes.

## 6. Data flow & versioning

1. Raw data (`data/raw/{sim,jetson,fsoco}`) is tracked with `dvc add`. Everything after that is a DVC stage output.
2. Each MLflow run is tagged with `git_commit`, `dvc_lock_md5`, `data_version` (the md5 of the split lists).
3. Gate registers every candidate as `coneops` version *N* with alias `@candidate` (rejected models stay traceable). Only if it passes does `@production` move to N, with `@previous` on the old version. `make rollback` swaps the two aliases and restarts inference.
4. Responses carry an `X-Model-Version` header, so every prediction can be traced back to its commit and data.

## 7. Monitoring & retraining loop

- **Ops metrics:** request rate, latency histograms, errors (gateway, inference, Jetson, MLflow, nginx); host CPU/RAM (node-exporter), laptop GPU (nvidia-smi → textfile collector), Jetson temperature/GPU load; pipeline stage durations, throughput and status (Pushgateway, persisted).
- **Model metrics:** per-class detection counts, mean confidence, boxes per frame.
- **Drift:** for each scene stat (luma, saturation, blur, mean box area, confidence), the gateway keeps a rolling window of the last 200 requests and computes PSI against the reference histogram exported with the model. The reference is computed from real-camera (FSOCO) training frames at export time. A Prometheus rule fires when max PSI > 0.2 for 1 min; Alertmanager posts it to `POST /drift/alert`, which logs it and appends to `logs/retrain_queue.jsonl`. The operator (or a cron job) runs `make repro` on new data, and the gate decides whether to promote.

## 8. Deployment

| Where | Services | Notes |
|---|---|---|
| `docker compose up` | mlflow, inference (CPU ONNX), gateway, frontend (nginx), prometheus, alertmanager, pushgateway, grafana, node-exporter | one shared `coneops-py` image for the Python services |
| `scripts/serve_native.sh` | mlflow, inference on the GPU (:8011), gateway, frontend | low-latency path; compose's gateway can point at it via `INFERENCE_URL` |
| native (`make repro`) | DVC pipeline in the `ml_lab` env; `train` runs on the remote GPU box | pushes stage metrics to the Pushgateway |
| edge | jetson-node on the Orin Nano (JetPack R39.2, TensorRT 10.16), `scripts/jetson_deploy.sh` builds the FP16 engine on-device and starts the node on :8002; scraped by the laptop's Prometheus over Tailscale | engine p95 18.3 ms at 1280 px |

## 9. Risks

| Risk | Mitigation |
|---|---|
| ZED SDK not available for the Jetson's JetPack 7.2.1 | Check in Iteration 2; fallback: capture on the laptop with the ZED connected over USB |
| Teacher labels too noisy | Audit set (AC7), review queue, confidence threshold in `params.yaml` |
| RAM exhaustion | Training moved off the laptop; `resource_guard.sh` kills a GPU job at < 1.2 GB free RAM or ≥ 97 °C; Ray `num_cpus` cap |
| Slow uplink to the GPU box (~1.2 MB/s) | Send only the frames the run uses (train subset + val, 3 GB); training starts automatically when the sync ends |
| Sim frames look too different to help | That gap is itself the drift result (AC2); real data carries the final model |
