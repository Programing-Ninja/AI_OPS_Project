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
