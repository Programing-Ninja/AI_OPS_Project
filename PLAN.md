# ConeOps — Project Plan

Reproducible pipeline for cone detection: **FSDS simulator + Jetson captures → Ray ingestion (large-model auto-labelling) → DVC/MLflow training → gated registry → REST serving (laptop + Jetson Orin Nano) → Prometheus/Grafana drift monitoring**.
Source of truth: `my_proposal.txt`, scored against `AI Application Evaluation Guideline (1).pdf`.

## 1. Objectives & acceptance criteria

| # | Objective | Acceptance criterion |
|---|---|---|
| O1 | Beat the baseline (`~/Raftar/zed_test/Yolo/best.pt`) | mAP@50-95 on the FSOCO real test split ≥ baseline + 0.02 |
| O2 | Quantify sim→real drift | Report mAP(sim-test) − mAP(real-test) for a sim-only model vs the sim+real model, plus PSI of scene stats |
| O7 | Auto-labelling quality | Teacher labels reach ≥ 0.85 mAP@50 vs hand labels on a 150-frame audit set of Jetson captures; low-confidence frames go to manual review |
| O3 | Edge deployment | Jetson TensorRT FP16, p95 latency ≤ 25 ms at the deployed imgsz (baseline runs at 1280), served over REST |
| O4 | Reproducibility | Every model maps to a git commit, an MLflow run ID and a `dvc.lock` hash; `dvc repro` from clean is green |
| O5 | Monitoring | Drift alert fires in Grafana within 2 min of a sim-only image stream being fed to the API |
| O6 | Data pipeline throughput | Ray ingestion throughput is measured and reported (frames/s, MB/s) |

## 2. Architecture

```
            ┌──────────── pipeline profile (on demand) ─────────────┐
FSDS sim ──► collect_sim ─┐
Jetson ────► capture ─────┴► Ray ingest ─► autolabel ─► label/validate ─► split ─► train ─► eval ─► export ─► gate ─► register
FSOCO ─────────────────────┘  (dedup, scene stats, parquet)          │ MLflow tracking + registry   │
            └────────────────────────── DVC DAG = CI ────────────────┴──────────────────────────────┘
                                                                                       │ ONNX / TRT
            ┌──────────── serve profile (always on) ──────────────────────────────────▼──────────┐
Browser ──► frontend (nginx, static) ──REST──► gateway (FastAPI) ──REST──► inference (mlflow serve, ONNXRuntime)
                                                    └──────REST──► jetson-node (FastAPI + TensorRT)
            prometheus ◄── /metrics from gateway, inference, jetson, ray, node-exporter ──► grafana (+ drift alert)
```

**Resource constraint:** 7.4 GB RAM is the only binding limit; disk is 73 GB free after cleanup. Two docker-compose profiles (`serve` and `pipeline`) never run together; this is documented in the HLD as a deliberate isolation choice. Budget is about 35 GB for raw video, frames, DVC cache, the DVC remote, images and MLflow artifacts. The DVC cache uses the default copy mode, which is safest.

## 3. Repo layout (target)

```
project/
├── docs/          HLD.md LLD.md architecture.png test_plan.md test_report.md USER_MANUAL.md
├── data/          (DVC) raw/sim raw/fsoco processed/ splits/
├── src/
│   ├── collect/   fsds_capture.py jetson_capture.py   # sim frames + cone GT; ZED/USB frames on the Jetson
│   ├── data/      ingest_ray.py label_sim.py autolabel.py validate.py split.py
│   ├── train/     train.py evaluate.py export.py gate.py register.py
│   └── common/    config, logging, metrics helpers
├── services/      gateway/ inference/ jetson/ frontend/
├── monitoring/    prometheus.yml alert_rules.yml grafana/
├── tests/         unit/ integration/
├── dvc.yaml params.yaml MLproject docker-compose.yml   # MLproject uses docker_env (trainer image)
└── iterations.md explainations.md PLAN.md
```

## 4. Iterations (about 4 weeks, 27 Oct to 24 Nov 2026)

Each iteration ends with an `iterations.md` entry (objective, method, results), an `explainations.md` entry with code snippets, and a commit.

| It. | Dates | Deliverable | Rubric lines hit |
|---|---|---|---|
| **0** | 27 Oct | Plan, repo init, disk cleanup (done: 7.6 → 73 GB free) | — |
| **1** | 28–30 Oct | **Design docs first:** HLD, LLD (endpoint I/O schemas), architecture diagram, test plan skeleton, `params.yaml` | Design (2), Testing |
| **2** | 31 Oct–3 Nov | **Data collection (sim + real):** `jetson_capture.py`, adapted from `~/Raftar/zed_test/scripts/01_record.py` by copying rather than importing, since that repo is local-only, records **SVO2 (LOSSLESS)** on the Orin Nano with the ZED 2i at HD720, 15 fps. The Orin Nano has no hardware video encoder, so H.264 would be CPU-bound. Each recording has a JSON sidecar (time, exposure, location tag) and is rsynced to `data/raw/jetson`. Keeping SVO2 rather than extracted frames keeps stereo, depth and IMU, and frame rate and resolution can be changed later and re-extracted reproducibly. **Sim:** add a camera to FSDS `settings.json`; `fsds_capture.py` drives the track and logs frames, car pose and referee cone positions; project 3D cones to 2D boxes (intrinsics from FOV, depth-image occlusion check) to get YOLO labels | Data collection |
| **3** | 4–6 Nov | **Ray ingestion:** SVO2 decode with pyzed (ZED SDK 5.4.1 is already on the laptop; one Ray task per SVO; left image plus depth) → frame sampling → pHash dedup → scene stats (luma, saturation, blur, box-size histogram) → Parquet; **auto-labelling** of Jetson frames with a large teacher model running as a Ray GPU actor (see §5); FSOCO class mapping; data quality checks; throughput measured; `dvc add` + first DVC stages | Data Eng (2), DVC |
| **4** | 7–10 Nov | **Training + tracking:** baseline eval; train YOLO11n inside the GPU `trainer` container via `mlflow run` (sim-only, sim+real, plus a P2-head variant and an imgsz sweep, since there's room to keep every checkpoint); MLflow beyond autolog (per-class AP, AP by box size, AP by **cone distance** from ZED depth on real frames, PR curves, confusion matrix, git commit, dvc.lock hash, data version); full `dvc.yaml` DAG with `eval → export → gate → register` | Exp. tracking (2), CI (2) |
| **5** | 11–14 Nov | **Serving:** MLflow pyfunc (ONNXRuntime) + FastAPI gateway (`/predict`, `/models`, `/pipeline`, `/health`, `/metrics`); Dockerfiles; compose profiles; `MLproject`; self-signed TLS on nginx | Packaging (2) |
| **6** | 15–18 Nov | **Frontend + monitoring:** vanilla HTML/JS (Detect, Pipeline console, Monitoring, Manual tabs); Prometheus exporters on every service; Grafana ops + model-quality dashboards; PSI drift gauge + alert rule | UI (3), Pipeline viz (2), Exporters (2) |
| **7** | 19–21 Nov | **Jetson edge node:** ONNX → TensorRT FP16 on the Orin Nano; FastAPI + `/metrics`; the node logs a sample of live frames back into `raw/jetson`, which closes the capture → auto-label → retrain loop; gateway can route to the laptop or the Jetson; latency benchmark | O3 |
| **8** | 22–24 Nov | **Close-out:** unit and integration tests + test report (pass/fail counts), user manual, demo script (happy path → drift injection → alert → retrain → promote), viva notes | Testing (1), docs |

The DL-lab deadline (7 Nov) falls in Iteration 4. Training can run unattended in the background while you work on that.

## 5. Key technical decisions

- **Ground truth from the sim:** FSDS referee state gives cone world positions, which are projected through the car pose and camera intrinsics into image boxes. That gives free labels and no hand-labelling.
- **Real data, two sources:** (a) FSOCO (path from you), with classes mapped to `blue, yellow, orange, large_orange`, is the gold-labelled public set. (b) Jetson captures, which match our own camera and track, are labelled by a teacher model.
- **Auto-labelling (teacher → student distillation):** the teacher is YOLO11x fine-tuned on FSOCO, which knows our 4 classes directly. An open-vocabulary model (Grounding DINO / OWLv2, prompt "traffic cone" plus an HSV colour classifier on each crop) is a fallback or second opinion. Boxes where the two disagree, or with confidence < 0.5, go to a manual-review queue. Every label file records the teacher model version as DVC metadata.
- **Leakage guard:** the student is never evaluated on teacher labels alone. Test sets are the FSOCO test split plus a hand-verified Jetson audit set of ~150 frames (also used for O7).
- **Drift signal:** PSI per scene stat and on prediction confidence and box-size distributions, computed in the gateway against a training reference stored with the model in MLflow.
- **CI = DVC:** `dvc repro` runs the DAG, and `gate.py` fails the run when mAP regresses or latency exceeds budget. A git `pre-push` hook runs `pytest` plus `dvc status`. No cloud CI, because the guidelines forbid cloud platforms.
- **Frontend:** static HTML/JS behind nginx, talking only to the gateway, with the base URL in `config.js`. That is the least code that still keeps the UI loosely coupled from the backend.
- **Containerised training:** the `trainer` image (ultralytics + CUDA, using the NVIDIA runtime, which is installed and verified) is the `docker_env` of the MLproject, so dev and test environments are identical. The serve image uses only `onnxruntime` to stay small for fast start-up, not to save disk.
- **Data scale:** no dataset cap. Target is about 15k sim frames (several FSDS tracks and lighting setups) plus Jetson frames and FSOCO. The DVC remote is a local directory, `~/dvcstore`, which keeps it off the cloud.

## 6. Open items / needed from you

- FSOCO dataset path (Iteration 3).
- Jetson network address and SSH access, needed by **Iteration 2** for captures. Camera: **ZED 2i** (decided). Check that a ZED SDK build matches the Jetson's current JetPack (7.2.1 per notes; zed_test used SDK 5.4.1 on JP 6.2).
- Optional: an external SSD as a second DVC remote for a real off-disk backup. Default is `~/dvcstore`.
