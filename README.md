# ConeOps

Reproducible, monitored lifecycle for a Formula Student cone detector: FSDS simulator + FSOCO → Ray ingestion → validated, leakage-safe splits → DVC/MLflow training (remote multi-GPU) → gated MLflow Registry → REST serving → Prometheus/Grafana drift monitoring → retraining queue.

Explaination video: https://drive.google.com/file/d/1rH5fzqCPHC0z3t1jGWdZmhSGQJzU-Pgb/view?usp=sharing

Docs: [report](REPORT.md) · [HLD](docs/HLD.md) · [LLD](docs/LLD.md) · [architecture](docs/architecture.png) · [test plan](docs/test_plan.md) · [test report](docs/test_report.md) · [user manual](docs/user_manual.md) · [iterations log](iterations.md) · [code explanations](explainations.md)

## Layout

```
src/collect/   FSDS teleport capture          src/data/   label_sim, ingest_ray (Ray), validate, split, scene_stats
src/train/     train (local/remote DDP), evaluate, export (FP16 ONNX + drift reference), gate, pyfunc_model
services/      gateway (FastAPI), frontend (static), Dockerfile      monitoring/  Prometheus, Alertmanager, Grafana
dvc.yaml       the pipeline DAG                params.yaml  every tunable     MLproject  MLflow entry points
```

## Run

```bash
# environment (pipeline + native serving)
conda create -n ml_lab python=3.11 && pip install -r requirements.txt
dvc pull                                   # data/raw/{sim,fsoco}, models/baseline.pt from the DVC remote

# pipeline: only stale stages rerun; train ships to the GPU box in params.yaml:train.remote (remove `remote` to train locally)
make repro                                 # label_sim → ingest → validate → split → train → evaluate → export → gate

# serving + monitoring in Docker (inference on CPU ONNX)
make up                                    # http://localhost:3000 UI · :8000 API · :5000 MLflow · :3001 Grafana · :9090 Prometheus
# low-latency GPU inference without containers
make serve-native                          # same ports; inference on :8011
make rollback                              # move @production back to @previous, then restart inference

make test-unit                             # unit + gateway integration (mocked backend)
make test-live                             # against the running stack: IT-07/08, PT-02, E2E-02
```

The repo is mounted into containers at its host path (`REPO_DIR` in `.env`, written by `make up`) so MLflow's artifact paths resolve identically inside and outside Docker.
