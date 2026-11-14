# Explanations

## Iteration 1 — Design

### Architecture diagram as code
`docs/architecture.dot` is Graphviz source and `architecture.png` is generated from it, so the diagram is versioned like code and re-renders in one command:
```bash
dot -Tpng -Gdpi=110 docs/architecture.dot -o docs/architecture.png
```
Clusters (`subgraph cluster_*`) draw the two compose profiles as boxes. Dashed edges are control or occasional calls, dotted edges are pushes.

### `params.yaml` — the single knob file
Every tunable lives here, grouped by DVC stage. DVC reads it per stage (`params: [train]`), so changing `train.epochs` makes only `train` and the stages after it stale, not `ingest`:
```yaml
train:
  model: yolo11n.pt
  imgsz: 1280      # matches the baseline's training size → fair comparison
gate:
  min_map_gain: 0.02
  primary_metric: fsoco_test/map50_95
```
Variants are run without editing the file: `dvc exp run -S train.imgsz=640`.

### Sim ground truth by projection
The simulator gives each cone's world position. A point is mapped into the image with the pinhole model; doing this for the cone's 3D corners and taking their min/max gives the box:
```
p_cam = T_cam_car · T_car_world · p_world        # world → camera frame
[u, v, 1]ᵀ ∝ K · p_cam,  K = [[f,0,W/2],[0,f,H/2],[0,0,1]],  f = (W/2)/tan(FOV/2)
```
Cones with `p_cam.z ≤ 0` are behind the camera. A cone is dropped as occluded when the sim depth image at the box centre is much nearer than `p_cam.z`.

### Drift — Population Stability Index
For each scene feature, the training distribution is binned once at export (`drift_reference.json`). The gateway bins the last 200 requests the same way and compares:
```
PSI = Σ_i (c_i − r_i) · ln(c_i / r_i)      # r = reference share, c = current share per bin
```
Rule of thumb: < 0.1 stable, 0.1–0.2 moderate, > 0.2 significant, which is the alert threshold. The same `scene_stats()` function is used in training and serving, so the features can't silently differ (no train/serve skew).

### Strategy pattern for backends
The laptop and Jetson both speak the MLflow `/invocations` format, so the gateway holds two instances of one class and picks one by the `backend` query param:
```python
backends = {"local": HttpBackend(INFERENCE_URL), "jetson": HttpBackend(JETSON_URL)}
dets = backends[backend].predict(img_bytes, conf)
```

### Error envelope
Every failure returns `{"error": {"code", "message", "request_id"}}` with a fixed HTTP code per error type (LLD §2), so the UI can show friendly messages by `code` and logs can be joined by `request_id`.

## Iteration 2 — Simulator data collection

### Driving the sim without a controller: teleport
FSDS exposes AirSim's `simSetVehiclePose`, so the car is placed directly at sampled poses instead of being driven. Each pose is a random track midpoint plus lateral/longitudinal jitter and a yaw perturbation, which gives more viewpoint variety than a lap would, with no control code:
```python
k = rng.integers(len(mids))
lat, lon = rng.uniform(-P['lateral_m'], P['lateral_m']), rng.uniform(-2, 2)
yaw = heads[k] + math.radians(np.clip(rng.normal(0, P['yaw_std_deg']), -30, 30))
```
The RNG is seeded with `crc32(map) + seed`. Python's `hash()` is randomised per process and would make runs unreproducible.

### Track midpoints and heading without ordering the cones
Blue cones are on the left and yellow on the right. Pairing each blue cone with its nearest yellow gives a midpoint. The driving direction is the blue→yellow vector rotated by +90°, so the cones never need ordering along the track:
```python
d = yn - b                          # points to the right of the car
heading = np.arctan2(d[:, 0], -d[:, 1])   # rotate (dx, dy) -> (-dy, dx)
```

### Coordinate frames (verified empirically)
- The referee returns cones in Unreal world **centimetres**, along with the car start position. ENU metres = `((x - sx)/100, -(y - sy)/100)`; the minus sign converts Unreal's left-handed y to ENU, as the FSDS ROS bridge does.
- `simGetVehiclePose` and each image's `camera_position/orientation` are already ENU relative to the start. Teleport set and get agree to 1 cm once the car is stationary. An early mismatch was leftover momentum, which is why the script now holds brake and handbrake.
- The cone base sits at the car pose's `z` (≈ 0.25), not at 0. Using `z = 0` put the projected boxes about 40 px too low.

### Labels by projection (`src/data/label_sim.py`)
The camera body frame is x forward, y left, z up. A world point is rotated into the camera with the transposed quaternion rotation matrix, then projected with a pinhole model (f = (W/2)/tan(FOV/2) = 640 px):
```python
xc, yc, zc = (np.array([*c['xyz'], ground_z]) - cam_t) @ quat_to_R(*cam_q)   # (p - t) @ R  ==  Rᵀ (p - t)
u = W / 2 - f * yc / xc                          # left (+y) -> smaller u
full = [u - half, H/2 - f*(zc + h)/xc, u + half, H/2 - f*zc/xc]   # apex .. base
```
Four filters, all set in `params.yaml → label`:
| Filter | Rule | Why |
|---|---|---|
| behind camera | `xc < 0.5` | Projection is meaningless |
| tiny | box height < `min_box_px` (8) | Horizon cones a few pixels tall are noise, not signal |
| truncated | clipped area < `min_visible_frac` (0.6) × full area | A cone cut off at the image edge would otherwise get a box much wider than its visible part |
| occluded | planar depth at box centre < `xc − 0.5 m` | Something nearer is in front |

Capture and labelling are separate stages on purpose. Changing a filter re-labels from the saved depth and pose in under a second per session, with no need to re-run the sim.

### Lighting and weather variety
`simEnableWeather` + `simSetWeatherParameter` (0 rain, 1 road wetness, 7 fog) works on every scenario. `simSetTimeOfDay` makes the ground almost black at *every* hour on these maps (mean ground brightness 6–15 vs 76 when disabled), so it's used only for the deliberate low-light `dusk` scenario. Scenarios: `clear`, `dusk`, `fog`, `rain`.

### Launch quirks
- AirSim's `-settings=<path>` argument fails (`parse error - unexpected '='`), because the plugin matches `settings` without the `=`. AirSim reads `settings.json` from the **launch directory** first, so `scripts/sim.sh` does `cd configs/fsds` before starting, and the repo config is used without touching `~/Formula-Student-Driverless-Simulator/settings.json`.
- `pkill -f "Blocks FSOnline"` kills the shell that runs it, because the pattern appears in its own command line. The `"[B]locks FSOnline"` regex matches the sim but not itself.
- The depth camera is captured at 320×180. A full-resolution float depth list over msgpack-RPC is slow, and the occlusion check only needs one sample per box.
- ROS Humble's `PYTHONPATH` leaks a pytest plugin into the env. The `Makefile` runs Python with `env -u PYTHONPATH PYTHONNOUSERSITE=1`.

### Making collection ~4× faster
| Change | Single-instance fps |
|---|---|
| Initial (`settle_s` 0.25) | 2.4 |
| `settle_s` 0.05 | 4.7 |
| + 4 sim instances in parallel (one per map) | about 3.5 each, ~13 combined (expected) |

**Why a short settle is safe:** each image response carries the camera pose *at render time*, and labels use that pose, not the requested one. To confirm the render really is at the new pose, the test teleported back and forth between two far-apart poses. It compared each capture against a reference taken after 1 s at the same pose: even with no settle, the mean pixel difference was 2–3 grey levels (clouds and noise), where a stale frame would differ by tens. The remaining ~165 ms per frame is the sim's render and RPC round-trip.

**Why parallel instances fit:** one FSDS instance uses about 0.9 GB RAM and 1.1 GB VRAM. Each instance gets its own launch directory, `run/fsds_<port>/settings.json`, generated from the repo config with a different `ApiServerPort`:
```bash
sed "s/\"SettingsVersion\": 1.2,/\"SettingsVersion\": 1.2, \"ApiServerPort\": $PORT,/" configs/fsds/settings.json > run/fsds_$PORT/settings.json
```
`sim.sh stop <port>` kills only the process listening on that port (`ss -ltnpH "sport = :$PORT"`), so instances are managed independently. `?listen` was dropped from the map URL, because every instance would otherwise fight over UDP port 7777. Competition maps load as `/Game/Competition/CompetitionMapN`; the bare name hangs the loader without any error.

### Verifying labels after collection
Four checks, because "the boxes looked right in a 4-frame preview" isn't enough at 14k frames:
| Check | How | Result |
|---|---|---|
| Integrity | rows = jpg = depth = 900 per session; `cv2.imread` every jpg | 16/16 sessions complete, 0 unreadable |
| Stale renders | mean abs diff of consecutive 160×90 frames; a stale image would duplicate the previous one | 0 near-duplicates (minimum diff 2.7 vs threshold 1.5) |
| Colour in box | share of near boxes (≥ 40 px) whose crop has ≥ 8 % pixels in the class hue range | 0.95–0.98 on TrainingMap clear/dusk. Unreliable on competition maps and in fog, because the sim's yellow cones are pale cream and fog desaturates colour |
| Spot check | random frames per map and scenario drawn with boxes | Found boxes on empty asphalt (TrainingMap rain #331) |

### Knocked-over cones and the depth "missing" check
The referee reports each cone's *initial* position. A teleport that drops the car on a cone (35.7 % of poses had a cone inside the 3.8 × 2.0 m car footprint) can knock it away, leaving a label on empty ground. The depth image tells the two cases apart: in the **upper 60 %** of the box, only the cone itself sits at the cone's distance `xc`, while the ground behind it is farther away (a ray through a point 0.13 m above the ground, from a camera 1 m up, meets the ground ≈ 15 % beyond `xc`):
```python
d = cone_depth(depth, x1, y1, x2, y2, W, H)              # depths in the upper 60 % of the box
if np.median(d) < xc - P['occlusion_margin_m']:          # mostly hidden behind something nearer
    continue
if y2 - y1 >= P['verify_min_px'] and d.min() > xc + max(0.3, P['missing_rel'] * xc):
    continue                                             # nothing at the cone's distance: knocked away
```
The **median** is used for occlusion, so a partly hidden cone (still visible) is kept, while the **minimum** is used for "missing": a single cone pixel at the right distance proves the cone is there. Boxes under 16 px tall are skipped, since they cover only ~4 pixels of the 320×180 depth map. Result: ~1.8k boxes removed and frame #331's two phantom boxes gone, while partly occluded large-orange cones went *up* by 600.

To prevent it in future, `sample_pose` resamples until no cone lies inside the car's footprint in the car frame:
```python
fx, fy = dx * cos(yaw) + dy * sin(yaw), -dx * sin(yaw) + dy * cos(yaw)   # cones in the car frame
if not np.any((np.abs(fx) < hl) & (np.abs(fy) < hw)): return x, y, yaw
```

### DVC: raw data + first stage
```bash
dvc add data/raw/sim                                   # 28,832 files → one md5 in data/raw/sim.dvc
dvc stage add -n label_sim -d src/data/label_sim.py -d src/common/config.py -d data/raw/sim \
    -p label,classes -o data/interim/labels/sim -M reports/label_sim.json "python -m src.data.label_sim"
dvc repro && dvc push                                  # remote: ~/dvcstore (local, no cloud)
```
`-p label,classes` makes the stage depend only on those `params.yaml` sections, so tweaking `train.*` never re-labels. `-M` marks the label summary as a metric, so `dvc metrics diff` shows how a filter change moved the class counts.

## Iteration 3 — Ray ingestion, validation, split

### Pipeline (DVC DAG)
```
data/raw/sim.dvc ─► label_sim ─┐
data/raw/sim.dvc ──────────────┼─► ingest (Ray) ─► validate (gate) ─► split
data/raw/fsoco.dvc ────────────┘
```
`validate` writes `reports/validate.json` and exits 1 on any failed check. `split` depends on that report, so DVC never produces splits from data that failed validation.

### Ray Data ingestion (`src/data/ingest_ray.py`)
One row per raw image goes in. Each row is a pure function of its inputs, so Ray can schedule rows anywhere:
```python
df = ray.data.from_items(rows, override_num_blocks=a.num_cpus * 8).map(process).to_pandas()
```
`process` decodes the image, caps the long side at 1280 px (FSOCO goes up to 6024×4024; YOLO resizes to `imgsz=1280` anyway, so nothing is lost), writes a JPEG and the cleaned label into `data/interim/frames/{images,labels}/<source>/<session>/`, and returns scene and label statistics. Sim JPEGs that need no resize are byte-copied, avoiding generation loss.
- **Blocks:** `override_num_blocks` matters. With Ray's default block count a 600-image run used only part of the CPUs.
- **`cv2.setNumThreads(1)`:** OpenCV multithreads internally, so 6 Ray workers × N OpenCV threads oversubscribe the cores and the 1-CPU baseline isn't really single-core. Pinning OpenCV makes Ray the only source of parallelism.

| Ray CPUs | frames/s | MB/s | (1,500-image sample) |
|---|---|---|---|
| 1 | 63 | 48 | |
| 3 | 103 | 78 | |
| 6 | 169 | 128 | chosen: knee of the curve, leaves RAM headroom |
| 10 | 188 | 143 | disk I/O + fixed start-up dominate |

### Label cleaning: clip spilling boxes
614 FSOCO rows had boxes extending past the image (e.g. `cy=0.0024, h=0.117` → top at −0.056): truncated cones from a sloppy conversion. They're clipped to the image in corner space and re-centred; rows that collapse below 0.1 % size are dropped:
```python
x1, y1 = np.clip(b[:, 1] - b[:, 3] / 2, 0, 1), np.clip(b[:, 2] - b[:, 4] / 2, 0, 1)
x2, y2 = np.clip(b[:, 1] + b[:, 3] / 2, 0, 1), np.clip(b[:, 2] + b[:, 4] / 2, 0, 1)
out = np.stack([b[:, 0], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], 1)
```

### Near-duplicate detection: calibrating pHash with the sim as a negative control
pHash = resize to a small grey image → 2D DCT → keep the low-frequency block → 1 bit per coefficient (above/below the median). Similar images give hashes a few bits apart.

The first version (64-bit, 8×8 block, distance ≤ 6) flagged 14.5 % of frames and failed the gate. Sim frames come from **random poses**, so true duplicates are essentially impossible and the sim's duplicate rate is a direct false-positive rate. It was 14.7 %, and 36 % on dark sessions: 64 bits only encode the sky/horizon/asphalt layout every driving frame shares. Even exact 64-bit matches hit 0.18 % of sim frames.

| Hash | dist ≤ | sim (false-positive control) | FSOCO | FSOCO / sim |
|---|---|---|---|---|
| 64-bit | 6 | 14.7 % | 14.2 % | 1.0× |
| 64-bit | 0 | 0.18 % | 0.88 % | 4.9× |
| 256-bit | 16 | 0.33 % | 1.9 % | 5.8× |
| 256-bit | 24 | 0.70 % | 4.4 % | 6.3× |

Visual review of flagged pairs: at 256-bit d = 22–24, FSOCO pairs are consecutive video frames where the car has clearly moved (keep both). At d = 16 they are genuinely near-identical. The few sim pairs at d ≤ 16 are two random poses that landed on almost the same view (correctly dropped). **Chosen: 256-bit, distance ≤ 16.** Hashes are stored as 64-char hex, and distances are computed vectorised:
```python
def hamming_to(H, h):                       # H: (n, 32) uint8 rows, h: (32,) one hash
    return np.unpackbits(H ^ h, axis=1).sum(1)
```

### Split rules (`src/data/split.py`)
| Split | Rule | Why |
|---|---|---|
| `test_fsoco` | original FSOCO `val` (999) | The baseline was trained on FSOCO `train` after the 14 Sep move. Its untouched val is the only fair comparison |
| `test_sim` | every frame of one held-out map (`CompetitionMap2`) | Tests generalisation to an unseen track and layout, not just unseen poses |
| `val` | random 10 % of the remaining pool | FSOCO's own train/val split is random with all 18 teams in both, so grouping by team gains nothing here |
| `train` | the rest | |

**Leakage guard:** any train or val frame within 16 bits of *any* test frame of the same source is dropped. FSOCO's random split put consecutive video frames on both sides. The baseline trained on those, but our model won't, so our comparison is, if anything, stricter on us.

Split files list image paths **relative to the repo root**, so they're portable (laptop, Docker, CI). The training step resolves them to absolute paths at run time. Ultralytics resolves relative list entries against the list file's folder, and its `'./'` replacement corrupts `../` paths.

## Iteration 4 — Training, evaluation, export, gate

### Size-binned AP (`src/train/metrics.py`)
Ultralytics reports one mAP. Cones far away are tiny, and that is where detectors fail, so `ap50_by_size` computes COCO-style AP@0.5 per ground-truth height bin (<16, 16–32, 32–64, ≥64 px). Within a bin, GTs outside it are *ignored*: a detection matched to an out-of-bin GT is neither a TP nor an FP, and unmatched detections count only if their own height is in the bin.
```python
if j >= 0 and ov[j] >= 0.5:
    used[j] = True
    if inb[j]:
        tp.append(1); conf.append(row[1])          # TP only if the matched GT is in this bin
elif lo <= row[5] - row[3] < hi:
    tp.append(0); conf.append(row[1])              # unmatched: FP only if the box itself is in the bin
```

### Per-source caps (`src/train/data.py`)
Sim frames outnumber FSOCO train frames (9.7k vs 6.5k) and are far easier, so the candidate uses at most 3,000 of them, evenly spaced over the sorted list (every map/scenario stays represented):
```python
for src, cap in ((caps or {}).items() if split == train else ()):
    sub = [p for p in lines if p.split('/')[4] == src]
    keep = set(sub[::max(1, len(sub) // cap)][:cap])
```
Only the train split is capped. Val keeps every frame, so model selection still sees the sim domain.

### Remote multi-GPU training as a DVC stage (`src/train/train.py`)
The laptop's 6 GB GPU trains at 1280 px only at batch 2 (~8 img/s). The `train` stage keeps the same command (`python -m src.train.train`), but if `params.yaml:train.remote` is set it:
1. rsyncs `src/`, `params.yaml`, `data/processed` and the baseline to the GPU box (frames were synced once beforehand);
2. starts the fit **detached**, so a dropped SSH session doesn't kill a 1.5 h job, and writes the exit code to a file;
3. polls that file every 60 s, then rsyncs `runs/train/<name>` back.
```python
job = f'... -m src.train.train --fit-only --name {name} > logs/remote_train.log 2>&1; echo $? > logs/remote_train.rc'
subprocess.run(ssh + [host, f"cd {rdir} && ... nohup bash -c '{job}' > /dev/null 2>&1 &"], check=True)
while not (rc := subprocess.run(ssh + [host, f'cat {rdir}/logs/remote_train.rc 2>/dev/null'], capture_output=True, text=True).stdout.strip()):
    time.sleep(60)
```
MLflow stays on the laptop. The run is opened locally, then params, per-epoch metrics (replayed from Ultralytics' `results.csv` with `step=epoch`), the run folder and `candidate.pt` are logged after the pull. There is one tracking store and one registry, and the run still has the `git_commit`/`dvc_lock_md5`/`data_version` tags.

GPU sizing came from a probe: a forward/backward pass of the real model on random 1280² batches, measuring `torch.cuda.max_memory_allocated()` for batch 2/3/4 (2.55/3.85/5.1 GB in FP32). Another user's job holds 5–7 GB per card, so the run uses 2 images per GPU on GPUs 0, 1 and 3 (DDP via `device: '0,1,3'`). Pascal has no fast FP16, so `amp: false`.

### Export: two silent pitfalls (`src/train/export.py`, `pyfunc_model.py`)
- `YOLO.export(device='cpu')` sets `CUDA_VISIBLE_DEVICES=-1` for the whole process, so the ONNX Runtime session created afterwards could not see the GPU and silently fell back to the CPU for the latency benchmark. Export now runs on GPU 0.
- FP32 ONNX Runtime-CUDA on the 3050 gave p95 30.6 ms, just over the 30 ms gate. `half: true` exports FP16 (16.6 ms). The pyfunc reads the graph's input type and casts accordingly:
```python
self.size, self.dtype = self.inp.shape[2], np.float16 if 'float16' in self.inp.type else np.float32
```

### Gate decision (`src/train/gate.py`)
```python
def decide(cand, prod, p95):
    checks = {'map_gain': (round(cand - prod, 4), P['min_map_gain']), 'latency_p95_ms': (p95, P['max_p95_latency_ms'])}
    return checks['map_gain'][0] >= checks['map_gain'][1] and p95 <= checks['latency_p95_ms'][1], checks
```
The candidate is compared with whatever holds `@production` (falling back to the baseline report before anything is registered). If it passes, it is logged as a models-from-code pyfunc (ONNX + drift reference as artifacts), registered, and the aliases move: old production → `@previous`, new → `@production`. `--bootstrap <run>` registered the baseline as v1, so serving works before a candidate exists.

## Iteration 5 — Serving

### Request path
```
browser ──REST──▶ gateway :8000 ──/invocations──▶ inference :8001 (container, CPU) or :8011 (native, GPU)
                     │  validate → base64 → MLflow scoring JSON → detections → drift update → metrics
                     └─ MLflow :5000 (registry, runs), Pushgateway :9091 (stage metrics), dvc.yaml (DAG)
```
The gateway sends the MLflow pyfunc scoring format, so the Jetson node only has to implement the same `/invocations` contract to become a second backend:
```python
body = {'dataframe_split': {'columns': ['image_b64', 'conf'], 'data': [[base64.b64encode(data).decode(), conf]]}}
```

### One error envelope
Every failure raises `ApiError(status, code, message)`. One handler turns it into `{"error": {code, message, request_id}}`, and a catch-all logs the stack trace for unknown errors under the same request id (also returned as `X-Request-ID`). Backend failures map to distinct codes: `httpx.TimeoutException` → 504 `BACKEND_TIMEOUT`, connection errors → 503 `BACKEND_UNAVAILABLE`, a non-200 from the model → 502 `UPSTREAM_ERROR`.

### Pipeline DAG without DVC in the container
`/pipeline/dag` builds edges from `dvc.yaml` itself: a stage depends on another if one of its deps is (or lies under) the other's out. Status comes from the Pushgateway, which every stage writes to in its `finally:` block:
```python
owner = {o if isinstance(o, str) else next(iter(o)): n for n, s in stages.items() for o in s.get('outs', []) + s.get('metrics', [])}
producer = lambda d: next((n for o, n in owner.items() if d == o or d.startswith(o + '/')), None)
edges = sorted({(producer(d), n) for n, s in stages.items() for d in s.get('deps', []) if producer(d) not in (None, n)})
```

### Docker on a 1.2 MB/s link
All three Python services (MLflow server, `mlflow models serve`, the gateway) run from **one** image built from `python:3.11-slim` plus `requirements-serve.txt`, with CPU `onnxruntime` (~15 MB, against ~3 GB of CUDA libraries). The compose file mounts the repo at its *host* path (`${REPO_DIR}:${REPO_DIR}`), because MLflow stored artifact locations as absolute host paths; the same path inside the container makes them resolve without migrating the store. For GPU latency, `scripts/serve_native.sh` starts the same services in the conda env, and the compose gateway can point at it with `INFERENCE_URL=http://host.docker.internal:8011`.

### Warm-up
Through `mlflow models serve` the first requests took ~110 ms against 14 ms in-process. The server runs `predict` on a thread pool, and ONNX Runtime's CUDA EP pays a one-off cost per new thread. After ~15 requests it settles at ~15 ms. `load()` now runs one dummy inference so at least the first thread starts warm.

## Iteration 6 — Monitoring and drift

### PSI on quantile bins (`services/gateway/drift.py`)
At export time each feature's reference histogram uses **training quantiles** as bin edges, so every reference bin holds ~10 % of the mass and PSI is well conditioned (no near-empty reference bins blowing up `ln(c/r)`):
```python
edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
edges[0], edges[-1] = -np.inf, np.inf
```
At serving time the gateway histograms the last 200 images into the same edges and computes `PSI = Σ (c − r)·ln(c / r)` (clipped at 1e-4). Rule of thumb: < 0.1 stable, 0.1–0.2 moderate, > 0.2 shifted, hence the alert threshold.

Features: luma, saturation and blur from the *same* `scene_stats()` used at ingest (no train/serve skew), plus per-detection confidence and box height. Two lessons:
- **Count images, not values.** Each image adds ~19 confidences, so a "30 samples" minimum was reached after two images and fired a false alert. `n` now counts `update()` calls.
- **Reference = deployment domain.** With the mixed (60 % sim) train set as reference, real FSOCO test frames scored luma PSI 1.9. The reference now uses FSOCO frames only (`export.drift_sources`), so real frames stay near 0 while sim/fog streams alarm (E2E-02: luma PSI 5.0).

### Alert → retraining queue
```
gateway /metrics ─▶ Prometheus (rule InputDrift: max(coneops_drift_psi) > 0.2 for 1m) ─▶ Alertmanager ─▶ POST /drift/alert ─▶ logs/retrain_queue.jsonl
```
The queue entry records the alert labels, the max PSI and the model version. `make repro` consumes it. The DVC graph reruns only what changed, and the gate decides whether the retrained model replaces production.

### Dashboard as code
`scripts/make_dashboard.py` holds the 14 panels as a list of `(title, type, [(PromQL, legend)], unit, width)` tuples and lays them out on Grafana's 24-column grid, so panels are reviewed as code rather than as a 500-line JSON file.

## Iteration 7 — Jetson edge node

### Why build the engine on the Jetson
A TensorRT engine is compiled for one GPU architecture and TRT version (kernel tactics are timed on the actual device), so it can't be built on the laptop and copied over. The portable artifact is the ONNX file. `trtexec --fp16` on the Orin Nano picks FP16 kernels per layer and saves `coneops_<tag>_fp16.engine` (6.8 MB). The ONNX is exported as **FP32** with a static 1280² input; TRT does its own precision selection, which is more robust than feeding it an already-FP16 graph.

### TensorRT 10 inference loop (`services/jetson/app.py`)
TRT 10 replaced binding indices with named tensors. Buffers are allocated once at start-up and their device addresses bound to the context, so each request is just copy-in → enqueue → copy-out on one CUDA stream:
```python
for i in range(self.engine.num_io_tensors):
    n = self.engine.get_tensor_name(i)
    host = np.empty(tuple(self.engine.get_tensor_shape(n)), trt.nptype(self.engine.get_tensor_dtype(n)))
    dev = cudart.cudaMalloc(host.nbytes)[1]
    self.ctx.set_tensor_address(n, dev)
...
self.ctx.execute_async_v3(self.stream)
```
An execution context isn't safe for concurrent use, so calls are serialised with a lock (a single-camera car doesn't need more). Pre/post-processing mirrors the pyfunc exactly (letterbox with 114 padding, RGB, /255, un-letterbox, clip), and the end-to-end YOLO26 head outputs final boxes, so no NMS runs on the device.

### Same contract, swappable backend
The node accepts the MLflow scoring body (`dataframe_split` with `image_b64`, `conf`) and returns `{"predictions": [{boxes, scores, classes, infer_ms}]}`. The gateway's `backend=jetson` is therefore just a different URL (`JETSON_URL`); the response, drift-free path and error mapping (503 when unreachable, 504 on timeout) are shared.

### Where the milliseconds go
| Measurement | p95 |
|---|---|
| `trtexec` (H2D + GPU compute + D2H) | 18.3 ms |
| inside the node's `detect()` (adds `np.copyto` of a 20 MB FP32 tensor + pageable-memory H2D) | 27.2 ms |
| laptop gateway → Jetson over Tailscale (adds base64 upload of the JPEG, network RTT) | 166 ms |

The ~9 ms gap between the engine and the node is input transfer. Uploading the uint8 letterboxed image (4.9 MB) to pinned memory and normalising on the GPU would remove most of it.

## Final day — gate outcome and registry hygiene

### Every candidate is registered; only winners are promoted
```python
version = info.registered_model_version
client.set_registered_model_alias(MODEL, 'candidate', version)
if promote:
    if prev:
        client.set_registered_model_alias(MODEL, 'previous', prev)
    client.set_registered_model_alias(MODEL, 'production', version)
```
The first version only registered models that passed, so a rejected run left no registry trace. Now the candidate is always a version (`@candidate`), and the aliases carry the decision. `make rollback` swaps `@production` and `@previous` and restarts inference; `make promote VERSION=N` is the manual override (used for the rollback drill).

### Reading the result
The candidate improved val (0.449 → 0.586) and sim-test (0.230 → 0.608) but lost 0.018 on FSOCO-test. Val is 60 % sim, so it rewards sim fitting; that is exactly why the gate's primary metric is the real-camera test set and not val. The size-binned AP shows where the loss is: tiny cones (< 16 px) drop 0.605 → 0.578, while 16 px+ cones are essentially unchanged.

## Iteration 8 — Closing the gaps found by self-grading

### Pipeline management console (gateway + host worker)
The gateway runs in a container without DVC, CUDA or the data, so it can't run the pipeline itself. It only *queues* work; a small host process executes it:
```
UI "Run" / drift alert ──POST /pipeline/run──▶ gateway ──append──▶ logs/pipeline_queue.jsonl
                                                                        │
                    scripts/pipeline_worker.py (host, ml_lab env) ◀──poll┘ ── dvc repro [--force --single-item <stage>]
                                                                        │
UI jobs table ◀──GET /pipeline/jobs, /pipeline/jobs/{id}/log── gateway ◀┴── logs/pipeline_jobs.json (atomic writes), logs/jobs/<id>.log
```
One writer per file avoids locking: the gateway only appends to the queue, and the worker is the only writer of the state file, replaced atomically:
```python
tmp = STATE.with_suffix('.tmp')
tmp.write_text(json.dumps(state, indent=1))
tmp.replace(STATE)  # atomic: the gateway never reads a half-written file
```
Stages run through the worker push real duration/throughput/status to the Pushgateway (now persisted to a volume), so the DAG cards show measured numbers. A firing `InputDrift` alert queues an `all` job, which closes the monitor → retrain loop. With no new data `dvc repro` is a near no-op, and the gate decides whether anything changes in production.

Two safety fixes came out of this. A queued retrain after the style reformat found every stage "changed" (code hashes) and started re-ingesting; it was stopped, the outputs restored from the DVC cache, and the stages re-recorded with `dvc commit` (black guarantees AST equivalence). The gate is also idempotent per run: re-gating the same candidate reuses its registry version instead of registering a duplicate.

### Video in the browser
The UI accepts a video and samples frames **client-side**: seek a hidden `<video>`, draw the frame on a canvas, encode as JPEG, POST it like any image. The API stays single-image, and the video never leaves the browser in full.
```js
v.currentTime = i * step;
await new Promise((r) => { v.onseeked = r; });
c.getContext('2d').drawImage(v, 0, 0);
const d = await predict(await new Promise((r) => c.toBlob(r, 'image/jpeg', 0.92)), `frame${i}.jpg`);
```
A run id cancels an in-flight video if the user drops another file (two overlapping runs used to interleave their frames). A `[hidden] { display: none !important; }` rule fixes the spinner, which the `.busy { display: flex }` rule had kept visible.

### Every component monitored
| Component | How |
|---|---|
| gateway, inference (:9101 container / :9111 native), Jetson | `prometheus_client` in-process |
| MLflow server | `--expose-prometheus` (needs `prometheus-flask-exporter`, added as its own Docker layer so the big pip layer stays cached) |
| nginx (frontend) | `stub_status` on an internal port → `nginx-prometheus-exporter` |
| laptop GPU | `scripts/gpu_metrics.sh` writes `nvidia-smi` values in Prometheus text format for node-exporter's textfile collector (no GPU or DCGM inside containers) |
| pipeline stages | Pushgateway, now with `--persistence.file` on a volume |

v1 was registered before the inference metrics existed, so the baseline weights were repackaged as **v4** with the current pyfunc and their own drift reference (v3 was deleted after it had been packaged with the candidate's reference by mistake: the DVC-protected `drift_reference.json` hardlink made the manual export fail silently).

### Drift windows sized in images
`conf` and `box_h` add one value per detection, so a 200-value window covered only ~8 images and was noisy (box-height PSI 0.30 on real test frames). Per-detection features now keep `window × 25` values; on 200 real FSOCO test frames every feature scores ≤ 0.08, while sim streams still alarm.

### Style and CI
For the submission the rubric's "standard Python style" overrides the original single-blank-line preference: `black -l 120 -S` (PEP 8 spacing, wrapping, single quotes kept), a `.flake8` config (120 columns, black-compatible ignores) with **0 findings**, and a one-line docstring on every public module, class and function. `make ci` runs flake8, the unit and gateway tests and `dvc status`; `make hooks` installs it as a git pre-push hook, so a push is blocked when lint or tests fail.

### Experiments: control and far-cone sim
`train.py --sources … --set key=value …` runs ad-hoc experiments outside the DVC pipeline (they don't overwrite `models/candidate.pt`), still fully tracked in MLflow. Overrides reach the remote fit as base64 JSON, because YAML like `{sim: {n: 2000, select: far}}` would be mangled by the nested `ssh … bash -c '…'` quoting and brace expansion.

Far-cone selection ranks sim frames by the number of labelled cones under 24 px tall and takes the top frames *per session*, so every map, weather and lighting scenario stays represented:
```python
far = sum(1 for r in rows if r.strip() and float(r.split()[4]) * img_h < max_h_px)
by_sess[p.split('/')[5]].append((far, p))
...
keep = [p for frames in by_sess.values() for _, p in sorted(frames, reverse=True)[:per]]
```
The list is cached in `runs/datasets/sim_far_<n>.txt` (repo-relative) and synced to the GPU box, which only holds labels for frames it has received.

What the four models show: the FSOCO-only control also loses on FSOCO-test (−0.008), so re-training a polished model costs a little regardless of data; sim adds about −0.01 on real images and up to +0.38 on sim. Far-cone selection with a 3× lower LR recovers part of the tiny-cone loss (0.578 → 0.586) but still doesn't beat the baseline, so the gate correctly keeps it.
