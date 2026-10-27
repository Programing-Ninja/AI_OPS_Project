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
