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
