# ConeOps — Project Report

## 1. What this project does

A driverless Formula Student car finds the track edges by spotting coloured cones. ConeOps is a pipeline that collects images, trains a cone detector, checks it, serves it, and watches it for problems.

Cone colours: **blue** = left edge, **yellow** = right edge, **orange** = entry/exit, **large orange** = start/finish.

Explanation video: https://drive.google.com/file/d/1rH5fzqCPHC0z3t1jGWdZmhSGQJzU-Pgb/view?usp=sharing

## 2. Required documents

| Required document | Where |
|---|---|
| Architecture diagram + block explanation | [docs/architecture.png](docs/architecture.png), section 3 below |
| High-level design (choices and reasons) | [docs/HLD.md](docs/HLD.md), section 4 below |
| Low-level design (endpoints, inputs/outputs) | [docs/LLD.md](docs/LLD.md), section 5 below |
| Test plan and test cases | [docs/test_plan.md](docs/test_plan.md), section 6 below |
| Test report | [docs/test_report.md](docs/test_report.md), section 6 below |
| User manual (non-technical) | [docs/user_manual.md](docs/user_manual.md), section 7 below |

## 3. Architecture

![architecture](docs/architecture.png)

| Block | Job |
|---|---|
| Simulator (FSDS) + FSOCO dataset | Source of images. The simulator gives exact cone positions, which become labels. FSOCO is a real, hand-labelled dataset. |
| Ingest (Ray) | Reads images, removes duplicates, saves a table of every frame. |
| Validate + split | Checks data quality. Splits train/val/test by session so near-identical frames never leak between sets. |
| Train + evaluate | Fine-tunes the baseline YOLO model. Tracks everything in MLflow. |
| Export + gate | Converts to ONNX. Only promotes a model if it beats the current one. |
| Inference | Serves the approved model. |
| Gateway (FastAPI) | The only API the web page talks to. |
| Frontend (nginx) | The web page. |
| Jetson node | The same model on the car's computer (TensorRT). |
| Monitoring | Prometheus + Grafana watch speed, errors and drift. Drift triggers retraining. |

The frontend and the model are separate. They talk only through the gateway's REST API.

## 4. High-level design

**Goals (acceptance criteria):** beat the baseline by 0.02 mAP on real images; report the sim→real gap; edge latency under 25 ms; every model traceable to a git commit and MLflow run; drift alert within 2 minutes; ingestion speed reported; `/predict` under 150 ms.

**Main choices and why:**

| Choice | Why |
|---|---|
| Ray for ingestion | Python-based and light on memory. |
| DVC pipeline as CI | Cloud is not allowed. Only changed stages re-run. |
| Split by session | Neighbouring frames look the same, so a random split would leak. |
| MLflow aliases `@production` / `@previous` | Rollback is just moving a label. |
| Gateway in front of the model | Keeps the UI independent from the model. |
| Same `/invocations` API on laptop and Jetson | The backend can be swapped with no code change. |
| FP16 ONNX | Half the latency of FP32. |
| Drift reference = real-camera images | The car uses a real camera, so real images should look normal. |

**Versioning:** every MLflow run stores the git commit, `dvc.lock` hash and data version. Every prediction returns `X-Model-Version`.

**Drift loop:** the gateway compares the last 200 images to the training images (PSI score). If the score stays above 0.2 for 1 minute, an alert queues a retraining run.

## 5. Low-level design

All errors use one format: `{"error": {"code", "message", "request_id"}}`.

| Endpoint | What it does |
|---|---|
| `POST /predict` | Image in → cones out (class, confidence, box), counts, latency, model version, drift. Options: `backend=local\|jetson`, `conf`, `annotate`. |
| `GET /health` | Status of the backends and MLflow. |
| `GET /models` | Registered model versions with scores. |
| `GET /pipeline/runs` | Recent MLflow runs. |
| `GET /pipeline/dag` | Pipeline stages with status and speed. |
| `POST /pipeline/run`, `GET /pipeline/jobs`, `GET /pipeline/jobs/{id}/log` | Run stages and see job logs. |
| `GET /drift` | Current drift scores. |
| `POST /drift/alert` | Receives alerts from Alertmanager and queues retraining. |
| `GET /metrics` | Prometheus metrics. |
| `POST /invocations` (inference, Jetson) | Model API used by the gateway. |

Error codes: `INVALID_IMAGE`, `INVALID_PARAM` (400), `FILE_TOO_LARGE` (413), `UNSUPPORTED_TYPE` (415), `BACKEND_UNAVAILABLE` (503), `BACKEND_TIMEOUT` (504), `NOT_FOUND` (404), `UPSTREAM_ERROR` (502), `INTERNAL` (500). Full request/response examples are in [docs/LLD.md](docs/LLD.md).

## 6. Testing

The plan has 32 test cases: unit, integration, end-to-end and performance. All are listed in [docs/test_plan.md](docs/test_plan.md).

| Suite | Cases | Passed | Failed |
|---|---|---|---|
| Unit | 28 | 28 | 0 |
| Gateway integration | 12 | 12 | 0 |
| Live stack | 4 | 4 | 0 |
| UI end-to-end | 2 | 2 | 0 |
| **Total** | **46** | **46** | **0** |

**Acceptance criteria:**

| ID | Target | Result | Met |
|---|---|---|---|
| AC1 | +0.02 mAP on real test set | −0.018 (gate rejected it) | No |
| AC2 | Report sim→real gap | Real 0.573 vs sim 0.230 | Yes |
| AC3 | Jetson p95 ≤ 25 ms | 18.3 ms | Yes |
| AC4 | Model traceable | Commit + run ID + data hash | Yes |
| AC5 | Drift alert ≤ 2 min | 82 s | Yes |
| AC6 | Ingestion speed | 202 frames/s | Yes |
| AC7 | Auto-label quality | Skipped (auto-labelling not built) | Deferred |
| AC8 | `/predict` p95 ≤ 150 ms | 66 ms on GPU (160 ms on CPU-only) | Yes |

## 7. User manual (short)

Full version: [docs/user_manual.md](docs/user_manual.md).

1. Open **http://localhost:3000**. A green pill at the top right means all is well.
2. **Detect:** drop an image (JPEG/PNG/WebP, up to 10 MB). Cones appear with boxes, colours and counts. The slider changes how sure the model must be. Pick *Laptop GPU* or *Jetson*.
3. **Pipeline:** see each step and whether it passed.
4. **Models:** see model versions and scores. *production* is the one in use.
5. **Monitoring:** red drift bars mean new images look different from the training images.
6. If an error appears, note the **request id** and tell the operator.

## 8. Main result

The trained model did not beat the baseline on real images, so the gate kept the baseline in production.

| mAP50-95 | Baseline | FSOCO only | FSOCO + 3k sim | FSOCO + far-cone sim |
|---|---|---|---|---|
| Real test set | **0.573** | 0.565 | 0.555 | 0.556 |
| Sim test set | 0.230 | 0.179 | **0.608** | 0.556 |

Adding simulator images greatly helps on sim images but slightly hurts real images, mostly for tiny, far-away cones. This is the sim→real gap. The gate did its job: it stopped a worse model from reaching the car.

## 9. Run it

```bash
dvc pull          # get data and baseline
make repro        # run the pipeline
make up           # start the app, MLflow, Grafana, Prometheus
make test-unit    # run tests
```

More detail: [README.md](README.md).
