"""Against the running stack (make up / native serve). Skipped when the gateway is not reachable."""

import os
import time
from pathlib import Path
import httpx
import numpy as np
import pytest

GW = os.environ.get('GATEWAY_URL', 'http://localhost:8000')
ROOT = Path(__file__).resolve().parents[2]
try:
    httpx.get(f'{GW}/health', timeout=2)
except httpx.HTTPError:
    pytest.skip('gateway not running', allow_module_level=True)


def frames(split, n, source=None):
    lines = [
        p for p in (ROOT / 'data/processed' / f'{split}.txt').read_text().split() if not source or f'/{source}/' in p
    ]
    return [ROOT / p for p in lines[:: max(1, len(lines) // n)][:n]]


def predict(p, **q):
    return httpx.post(f'{GW}/predict', files={'file': (p.name, p.read_bytes(), 'image/jpeg')}, params=q, timeout=30)


def test_live_predict_matches_labels():  # IT-07 (through the gateway to the real inference service)
    hits = 0
    for p in frames('test_fsoco', 10):
        d = predict(p).json()
        gt = {
            int(ln.split()[0])
            for ln in Path(str(p).replace('/images/', '/labels/')).with_suffix('.txt').read_text().splitlines()
        }
        hits += bool(gt & {x['cls'] for x in d['detections']})
    assert hits >= 8


def test_live_registry_endpoints():  # IT-08
    assert any('production' in m['aliases'] for m in httpx.get(f'{GW}/models', timeout=30).json()['models'])
    assert httpx.get(f'{GW}/pipeline/runs?limit=5', timeout=30).json()['runs']


def test_latency_p95():  # PT-02: 200 sequential requests at 1280 px, p95 <= 150 ms (AC8)
    ps = frames('test_fsoco', 200)
    lat = []
    for p in ps:
        t = time.perf_counter()
        assert predict(p).status_code == 200
        lat.append((time.perf_counter() - t) * 1000)
    p95 = float(np.percentile(lat[10:], 95))
    print(f'PT-02 p50 {np.percentile(lat[10:], 50):.1f} ms, p95 {p95:.1f} ms')
    assert p95 <= 150


def test_sim_stream_triggers_drift():  # E2E-02 (gateway side): sim frames vs real-camera reference
    for p in frames('test_sim', 200, 'sim'):
        predict(p)
    d = httpx.get(f'{GW}/drift', timeout=10).json()
    print('E2E-02 drift', d['features'])
    assert d['alert'] and d['max_psi'] > 0.2
