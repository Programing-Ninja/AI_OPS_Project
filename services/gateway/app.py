"""ConeOps gateway: REST API for the UI (validation, backend routing, drift, registry and pipeline views, metrics)."""

import base64
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
import cv2
import httpx
import numpy as np
import yaml
from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from src.data.scene_stats import scene_stats
from services.gateway.drift import DriftMonitor

CLASSES = ['blue', 'yellow', 'orange', 'large_orange']
COLORS = [(255, 80, 0), (0, 220, 255), (0, 140, 255), (0, 60, 255)]
BACKENDS = {
    'local': os.environ.get('INFERENCE_URL', 'http://localhost:8001'),
    'jetson': os.environ.get('JETSON_URL', ''),
}
MLFLOW = os.environ.get('MLFLOW_TRACKING_URI', 'http://localhost:5000')
PUSHGW = os.environ.get('PUSHGATEWAY_URL', 'http://localhost:9091')
TIMEOUT, MAX_MB = float(os.environ.get('BACKEND_TIMEOUT_S', 5)), float(os.environ.get('MAX_UPLOAD_MB', 10))
REPO = Path(os.environ.get('REPO_DIR', Path(__file__).resolve().parents[2]))
QUEUE = Path(os.environ.get('RETRAIN_QUEUE', REPO / 'logs/retrain_queue.jsonl'))
JOBS_Q, JOBS = (
    REPO / 'logs/pipeline_queue.jsonl',
    REPO / 'logs/pipeline_jobs.json',
)  # consumed / written by scripts/pipeline_worker.py on the host
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s gateway: %(message)s')
log = logging.getLogger('gateway')

REQS = Counter('coneops_requests_total', 'requests', ['endpoint', 'status'])
REQ_LAT = Histogram('coneops_request_latency_seconds', 'end-to-end latency', ['endpoint', 'backend'])
BACK_LAT = Histogram('coneops_backend_latency_seconds', 'backend round trip', ['backend'])
DETS = Counter('coneops_detections_total', 'detections', ['cls'])
CONF = Histogram('coneops_confidence', 'detection confidence', ['cls'], buckets=[i / 10 for i in range(1, 11)])
PSI = Gauge('coneops_drift_psi', 'PSI vs training reference', ['feature'])
VERSION = Gauge('coneops_model_version', 'served model version', ['backend'])


class ApiError(Exception):
    """Error carrying an HTTP status and a stable error code for the JSON error envelope."""

    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message


@asynccontextmanager
async def lifespan(app):
    """Load the production model version and its drift reference at start-up."""
    refresh_model()
    yield


app = FastAPI(title='ConeOps gateway', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
state = {'version': None, 'drift': None}


def mlflow_client():
    """MLflow client bound to the tracking server."""
    from mlflow import MlflowClient

    return MlflowClient(MLFLOW)


def refresh_model():
    """Production version + its drift reference from the registry; keeps the last good state if MLflow is down."""
    try:
        import mlflow

        v = mlflow_client().get_model_version_by_alias('coneops', 'production')
        if v.version != state['version']:
            mlflow.set_tracking_uri(MLFLOW)
            ref = json.loads(
                Path(mlflow.artifacts.download_artifacts(f'models:/coneops/{v.version}'))
                .joinpath('artifacts/drift_reference.json')
                .read_text()
            )
            state.update(version=v.version, drift=DriftMonitor(ref))
            VERSION.labels('local').set(int(v.version))
            log.info('serving model v%s', v.version)
    except Exception as e:
        log.warning('registry refresh failed: %s', e)


@app.middleware('http')
async def request_id(request: Request, call_next):
    """Attach a request id to every response and count requests per endpoint/status."""
    request.state.rid = uuid.uuid4().hex[:12]
    resp = await call_next(request)
    resp.headers['X-Request-ID'] = request.state.rid
    if request.url.path.startswith(('/predict', '/health', '/models', '/pipeline', '/drift')):
        REQS.labels(request.url.path, resp.status_code).inc()
    return resp


@app.exception_handler(ApiError)
async def api_error(request: Request, e: ApiError):
    """Render ApiError as the JSON error envelope."""
    return JSONResponse({'error': {'code': e.code, 'message': e.message, 'request_id': request.state.rid}}, e.status)


@app.exception_handler(Exception)
async def internal_error(request: Request, e: Exception):
    """Log unexpected exceptions with the request id and return a 500 envelope."""
    log.exception('request %s failed', request.state.rid)
    return JSONResponse({'error': {'code': 'INTERNAL', 'message': str(e), 'request_id': request.state.rid}}, 500)


def overlay(img, dets):
    """Draw detections on the image and return it as base64 JPEG."""
    for d in dets:
        x1, y1, x2, y2 = map(int, d['box'])
        cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[d['cls']], 2)
        cv2.putText(
            img,
            f"{d['label']} {d['conf']:.2f}",
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            COLORS[d['cls']],
            1,
        )
    return base64.b64encode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()


@app.post('/predict')
async def predict(
    file: UploadFile = File(...),
    backend: str = Query('local'),
    conf: float = Query(0.25),
    annotate: bool = Query(False),
):
    """Validate an upload, run it on the chosen backend, update drift and metrics."""
    t0 = time.perf_counter()
    if backend not in BACKENDS or not 0 <= conf <= 1:
        raise ApiError(400, 'INVALID_PARAM', f'backend must be one of {list(BACKENDS)} and 0 <= conf <= 1')
    if file.content_type not in ('image/jpeg', 'image/png', 'image/webp'):
        raise ApiError(415, 'UNSUPPORTED_TYPE', f'unsupported content type {file.content_type}')
    data = await file.read()
    if len(data) > MAX_MB * 2**20:
        raise ApiError(413, 'FILE_TOO_LARGE', f'upload exceeds {MAX_MB} MB')
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ApiError(400, 'INVALID_IMAGE', 'could not decode image')
    if not BACKENDS[backend]:
        raise ApiError(503, 'BACKEND_UNAVAILABLE', f'{backend} backend not configured')
    body = {'dataframe_split': {'columns': ['image_b64', 'conf'], 'data': [[base64.b64encode(data).decode(), conf]]}}
    tb = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as c:
            r = await c.post(f'{BACKENDS[backend]}/invocations', json=body)
    except httpx.TimeoutException:
        raise ApiError(504, 'BACKEND_TIMEOUT', f'{backend} slower than {TIMEOUT}s')
    except httpx.HTTPError as e:
        raise ApiError(503, 'BACKEND_UNAVAILABLE', f'{backend}: {e}')
    if r.status_code != 200:
        raise ApiError(502, 'UPSTREAM_ERROR', f'{backend} returned {r.status_code}: {r.text[:200]}')
    back_s = time.perf_counter() - tb
    p = r.json()['predictions'][0]
    dets = [
        {'cls': c, 'label': CLASSES[c], 'conf': s, 'box': b} for b, s, c in zip(p['boxes'], p['scores'], p['classes'])
    ]
    for d in dets:
        DETS.labels(d['label']).inc()
        CONF.labels(d['label']).observe(d['conf'])
    drift = None
    if state['drift'] and backend == 'local':
        state['drift'].update(
            {**scene_stats(img), 'conf': p['scores'], 'box_h': [(b[3] - b[1]) / img.shape[0] for b in p['boxes']]}
        )
        st = state['drift'].status()
        for k, v in st['features'].items():
            PSI.labels(k).set(v)
        drift = {'max_psi': st['max_psi'], 'alert': st['alert']}
    total = time.perf_counter() - t0
    BACK_LAT.labels(backend).observe(back_s)
    REQ_LAT.labels('/predict', backend).observe(total)
    out = {
        'detections': dets,
        'counts': {c: sum(d['label'] == c for d in dets) for c in CLASSES},
        'latency_ms': {'total': round(total * 1000, 1), 'backend': round(back_s * 1000, 1), 'infer': p.get('infer_ms')},
        'model_version': state['version'],
        'backend': backend,
        'image': {'width': img.shape[1], 'height': img.shape[0]},
        'drift': drift,
        'overlay_b64': overlay(img, dets) if annotate else None,
    }
    return JSONResponse(out, headers={'X-Model-Version': str(state['version'])})


async def up(url):
    """Return 'up' if a dependency answers 200 within 2 s."""
    try:
        async with httpx.AsyncClient(timeout=2) as c:
            return 'up' if (await c.get(url)).status_code == 200 else 'down'
    except httpx.HTTPError:
        return 'down'


@app.get('/health')
async def health():
    """Dependency status (backends, MLflow) and the served model version."""
    refresh_model()
    deps = {
        'backends': {k: (await up(f'{u}/ping')) if u else 'down' for k, u in BACKENDS.items()},
        'mlflow': await up(f'{MLFLOW}/health'),
    }
    ok = deps['backends']['local'] == 'up' and deps['mlflow'] == 'up'
    return {'status': 'ok' if ok else 'degraded', **deps, 'model_version': state['version']}


@app.get('/models')
def models():
    """Registered coneops versions with aliases, git commit and test metrics."""
    try:
        c = mlflow_client()
        out = []
        for v in sorted(
            (c.get_model_version('coneops', v.version) for v in c.search_model_versions("name='coneops'")),
            key=lambda v: -int(v.version),
        ):  # search omits aliases
            run = c.get_run(v.run_id)
            out.append(
                {
                    'version': v.version,
                    'aliases': list(v.aliases),
                    'run_id': v.run_id,
                    'run_name': run.info.run_name,
                    'git_commit': run.data.tags.get('git_commit'),
                    'created': v.creation_timestamp,
                    'metrics': {
                        k: round(m, 4)
                        for k, m in run.data.metrics.items()
                        if k.startswith(('test_fsoco/', 'test_sim/', 'export/'))
                    },
                }
            )
        return {'models': out}
    except Exception as e:
        raise ApiError(502, 'UPSTREAM_ERROR', f'mlflow: {e}')


@app.get('/pipeline/runs')
def pipeline_runs(limit: int = Query(20, ge=1, le=200)):
    """Recent MLflow runs of the coneops experiment."""
    try:
        runs = mlflow_client().search_runs(
            [mlflow_client().get_experiment_by_name('coneops').experiment_id],
            max_results=limit,
            order_by=['start_time DESC'],
        )
    except Exception as e:
        raise ApiError(502, 'UPSTREAM_ERROR', f'mlflow: {e}')
    return {
        'runs': [
            {
                'run_id': r.info.run_id,
                'name': r.info.run_name,
                'status': r.info.status,
                'start': r.info.start_time,
                'duration_s': round((r.info.end_time - r.info.start_time) / 1000) if r.info.end_time else None,
                'params': r.data.params,
                'metrics': r.data.metrics,
                'tags': {k: v for k, v in r.data.tags.items() if not k.startswith('mlflow.')},
            }
            for r in runs
        ]
    }


def pushgateway_stages():
    """{stage: {metric: value}} parsed from the Pushgateway's own /metrics exposition."""
    from prometheus_client.parser import text_string_to_metric_families

    out = {}
    try:
        for fam in text_string_to_metric_families(httpx.get(f'{PUSHGW}/metrics', timeout=2).text):
            for s in fam.samples:
                if s.name.startswith('coneops_stage_') and 'stage' in s.labels:
                    key = s.name.removeprefix('coneops_stage_') + (f"_{s.labels['unit']}" if 'unit' in s.labels else '')
                    out.setdefault(s.labels['stage'], {})[key] = s.value
    except httpx.HTTPError:
        pass
    return out


@app.get('/pipeline/dag')
def pipeline_dag():
    """DVC stages and edges from dvc.yaml, with last status/duration/throughput from the Pushgateway."""
    stages = yaml.safe_load((REPO / 'dvc.yaml').read_text())['stages']
    lock = yaml.safe_load((REPO / 'dvc.lock').read_text()).get('stages', {}) if (REPO / 'dvc.lock').exists() else {}
    owner = {
        o if isinstance(o, str) else next(iter(o)): n
        for n, s in stages.items()
        for o in s.get('outs', []) + s.get('metrics', [])
    }
    producer = lambda d: next((n for o, n in owner.items() if d == o or d.startswith(o + '/')), None)
    edges = sorted(
        {(producer(d), n) for n, s in stages.items() for d in s.get('deps', []) if producer(d) not in (None, n)}
    )
    pg = pushgateway_stages()
    nodes = [
        {
            'id': n,
            'cmd': s['cmd'],
            'locked': n in lock,
            'status': {1.0: 'ok', 0.0: 'failed'}.get(pg.get(n, {}).get('status'), 'unknown'),
            'last_duration_s': pg.get(n, {}).get('duration_seconds'),
            'throughput': {
                k.removeprefix('throughput_'): v for k, v in pg.get(n, {}).items() if k.startswith('throughput_')
            },
        }
        for n, s in stages.items()
    ]
    return {'nodes': nodes, 'edges': edges}


def enqueue(target, reason, force=False):
    """Append a pipeline job for the host worker."""
    job = {
        'id': f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}",
        'target': target,
        'force': force,
        'reason': reason,
        'queued': time.time(),
    }
    JOBS_Q.parent.mkdir(parents=True, exist_ok=True)
    with JOBS_Q.open('a') as f:
        f.write(json.dumps(job) + '\n')
    return job


@app.post('/pipeline/run', status_code=202)
async def pipeline_run(request: Request):
    """Queue a `dvc repro` of all stages or one (optionally forced) stage."""
    body = await request.json()
    stages = yaml.safe_load((REPO / 'dvc.yaml').read_text())['stages']
    target = body.get('target', 'all')
    if target != 'all' and target not in stages:
        raise ApiError(400, 'INVALID_PARAM', f"target must be 'all' or one of {list(stages)}")
    job = enqueue(target, body.get('reason', 'manual (UI)'), bool(body.get('force')))
    log.info('pipeline job queued: %s', job)
    return job


@app.get('/pipeline/jobs')
def pipeline_jobs(limit: int = Query(20, ge=1, le=200)):
    """Queued, running and finished pipeline jobs."""
    done = json.loads(JOBS.read_text()) if JOBS.exists() else {}
    queued = [json.loads(ln) for ln in JOBS_Q.read_text().splitlines() if ln.strip()] if JOBS_Q.exists() else []
    jobs = [done.get(j['id'], {**j, 'state': 'queued'}) for j in queued]
    return {
        'jobs': sorted(jobs, key=lambda j: -j['queued'])[:limit],
        'worker': 'up' if JOBS.exists() or not queued or time.time() - queued[-1]['queued'] < 10 else 'down?',
    }


@app.get('/pipeline/jobs/{job_id}/log')
def pipeline_job_log(job_id: str, tail: int = Query(80, ge=1, le=2000)):
    """Tail of a pipeline job log."""
    f = REPO / 'logs/jobs' / f'{Path(job_id).name}.log'  # .name: no path traversal
    if not f.exists():
        raise ApiError(404, 'NOT_FOUND', f'no log for job {job_id}')
    return Response('\n'.join(f.read_text(errors='replace').splitlines()[-tail:]), media_type='text/plain')


@app.get('/drift')
def drift():
    """Current PSI per feature against the production reference."""
    if not state['drift']:
        raise ApiError(503, 'BACKEND_UNAVAILABLE', 'no drift reference loaded (registry unreachable?)')
    return {**state['drift'].status(), 'reference_version': state['version']}


@app.post('/drift/alert', status_code=202)
async def drift_alert(request: Request):
    """Alertmanager webhook: record the alert and queue a retraining job."""
    body = await request.json()
    QUEUE.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        'ts': time.time(),
        'reason': body.get('status', 'firing'),
        'labels': [a.get('labels', {}) for a in body.get('alerts', [])],
        'max_psi': state['drift'].status()['max_psi'] if state['drift'] else None,
        'model_version': state['version'],
    }
    with QUEUE.open('a') as f:
        f.write(json.dumps(entry) + '\n')
    if body.get('status', 'firing') == 'firing':
        entry['job'] = enqueue('all', f"drift alert (max PSI {entry['max_psi']})")[
            'id'
        ]  # closes the loop: the worker reruns the DAG
    log.warning('drift alert queued for retraining: %s', entry)
    return {'queued': True, 'queue_len': len(QUEUE.read_text().splitlines()), 'job': entry.get('job')}


@app.get('/metrics')
def metrics():
    """Prometheus exposition."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
