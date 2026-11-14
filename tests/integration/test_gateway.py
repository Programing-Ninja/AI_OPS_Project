import json
import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
import services.gateway.app as gw

JPEG = cv2.imencode('.jpg', np.full((360, 640, 3), 120, np.uint8))[1].tobytes()
PRED = {'predictions': [{'boxes': [[10.0, 20.0, 30.0, 60.0]], 'scores': [0.9], 'classes': [1], 'infer_ms': 5.0}]}


class FakeClient:
    """Stands in for httpx.AsyncClient: behaviour picked by the test via FakeClient.mode."""

    mode = 'ok'

    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        pass

    async def post(self, url, json=None):
        if self.mode == 'down':
            raise httpx.ConnectError('refused')
        if self.mode == 'slow':
            raise httpx.ReadTimeout('slow')
        return httpx.Response(200, json=PRED)

    async def get(self, url):
        if 'jetson' in url or self.mode == 'down':
            raise httpx.ConnectError('refused')
        return httpx.Response(200)


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(gw, 'refresh_model', lambda: None)
    monkeypatch.setattr(gw.httpx, 'AsyncClient', FakeClient)
    monkeypatch.setattr(gw, 'QUEUE', tmp_path / 'queue.jsonl')
    monkeypatch.setattr(gw, 'JOBS_Q', tmp_path / 'pipeline_queue.jsonl')
    monkeypatch.setattr(gw, 'JOBS', tmp_path / 'pipeline_jobs.json')
    monkeypatch.setitem(gw.BACKENDS, 'jetson', 'http://jetson:8002')
    gw.state.update(version='7', drift=None)
    FakeClient.mode = 'ok'
    with TestClient(gw.app) as c:
        yield c


def post(c, data=JPEG, ctype='image/jpeg', **q):
    return c.post('/predict', files={'file': ('x.jpg', data, ctype)}, params=q)


def test_predict_ok(client):  # IT-01
    r = post(client, annotate='true')
    d = r.json()
    assert r.status_code == 200 and r.headers['X-Model-Version'] == '7' and 'X-Request-ID' in r.headers
    assert d['detections'][0]['label'] == 'yellow' and d['counts']['yellow'] == 1 and d['overlay_b64']


def test_invalid_image(client):  # IT-02
    r = post(client, data=b'not an image')
    assert r.status_code == 400 and r.json()['error']['code'] == 'INVALID_IMAGE' and r.json()['error']['request_id']


def test_too_large(client):  # IT-03
    assert post(client, data=b'0' * (11 * 2**20)).json()['error']['code'] == 'FILE_TOO_LARGE'


def test_unsupported_type(client):
    assert post(client, ctype='text/plain').status_code == 415


@pytest.mark.parametrize('q', [{'backend': 'foo'}, {'conf': 2}])
def test_invalid_param(client, q):  # IT-04
    r = post(client, **q)
    assert r.status_code == 400 and r.json()['error']['code'] == 'INVALID_PARAM'


@pytest.mark.parametrize('mode,status,code', [('down', 503, 'BACKEND_UNAVAILABLE'), ('slow', 504, 'BACKEND_TIMEOUT')])
def test_backend_failures(client, mode, status, code):  # IT-05
    FakeClient.mode = mode
    r = post(client)
    assert r.status_code == status and r.json()['error']['code'] == code


def test_health_degraded_when_jetson_down(client):  # IT-06
    d = client.get('/health').json()
    assert d['status'] == 'ok' and d['backends'] == {'local': 'up', 'jetson': 'down'}
    FakeClient.mode = 'down'
    assert client.get('/health').json()['status'] == 'degraded'


def test_drift_alert_queues(client):  # IT-09
    body = {'status': 'firing', 'alerts': [{'labels': {'alertname': 'InputDrift'}}]}
    r = client.post('/drift/alert', json=body)
    assert r.status_code == 202 and r.json()['queued'] and r.json()['queue_len'] == 1
    assert json.loads(gw.QUEUE.read_text())['labels'][0]['alertname'] == 'InputDrift'
    assert client.get('/pipeline/jobs').json()['jobs'][0]['target'] == 'all'  # the alert also queued a retrain job


def test_metrics_exposed(client):  # IT-11 (gateway)
    post(client)
    text = client.get('/metrics').text
    assert all(
        m in text
        for m in (
            'coneops_requests_total',
            'coneops_backend_latency_seconds',
            'coneops_detections_total',
            'coneops_confidence',
        )
    )


def test_pipeline_dag_from_dvc_yaml(client):  # IT-08 (DAG part; no MLflow needed)
    d = client.get('/pipeline/dag').json()
    assert {'ingest', 'train', 'gate'} <= {n['id'] for n in d['nodes']} and ['train', 'evaluate'] in d['edges']


def test_pipeline_run_and_jobs(client):  # pipeline console: queue, list, validate, log
    assert client.post('/pipeline/run', json={'target': 'nope'}).json()['error']['code'] == 'INVALID_PARAM'
    job = client.post('/pipeline/run', json={'target': 'validate', 'force': True}).json()
    jobs = client.get('/pipeline/jobs').json()['jobs']
    assert jobs[0]['id'] == job['id'] and jobs[0]['state'] == 'queued' and jobs[0]['force']
    gw.JOBS.write_text(json.dumps({job['id']: {**job, 'state': 'failed', 'exit_code': 1}}))
    assert client.get('/pipeline/jobs').json()['jobs'][0]['state'] == 'failed'
    assert client.get(f"/pipeline/jobs/{job['id']}/log").status_code == 404
