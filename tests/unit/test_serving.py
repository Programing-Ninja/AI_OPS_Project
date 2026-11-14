import numpy as np
from services.gateway.drift import DriftMonitor, psi
from src.train.data import dataset_yaml
from src.train.gate import decide
from src.train.pyfunc_model import letterbox

REF = {'luma': {'edges': [-np.inf, 0.25, 0.5, 0.75, np.inf], 'hist': [0.25] * 4}}


def test_psi_identical_is_zero():  # UT-05
    assert psi(np.array([0.25] * 4), np.array([0.25] * 4)) == 0


def test_psi_shifted_above_threshold():  # UT-06
    assert psi(np.array([0.25] * 4), np.array([0.0, 0.0, 0.3, 0.7])) > 0.2


def test_drift_monitor_window_and_alert():  # UT-07
    m = DriftMonitor(REF, window=200, min_n=30)
    for x in np.random.default_rng(0).uniform(0, 1, 250):
        m.update({'luma': float(x)})
    s = m.status()
    assert len(m.buf['luma']) == 200 and s['n'] == 200 and not s['alert']
    for _ in range(200):
        m.update({'luma': 0.9})
    assert m.status()['alert'] and m.status()['features']['luma'] > 0.2


def test_drift_needs_min_images():
    m = DriftMonitor(REF, min_n=30)
    m.update({'luma': [0.9] * 50})  # many values from one image do not count as 50 images
    assert m.status()['features'] == {}


def test_letterbox_round_trip():  # UT-12
    img = np.zeros((720, 1280, 3), np.uint8)
    out, r, left, top = letterbox(img, 640)
    box = np.array([100, 200, 300, 400.0])
    lb = box * r + [left, top, left, top]
    assert out.shape == (640, 640, 3) and np.abs((lb - [left, top, left, top]) / r - box).max() < 1


def test_gate_rejects_small_gain_or_slow_model():  # UT-13
    assert decide(0.60, 0.573, 16.6)[0]
    assert not decide(0.58, 0.573, 16.6)[0]
    assert not decide(0.70, 0.573, 45.0)[0]


def test_dataset_caps_subsample_train_only():
    import yaml

    y = yaml.safe_load(open(dataset_yaml('train', 'val', 'pytest_caps', ['sim', 'fsoco'], {'sim': 100})))
    train = open(y['train']).read().split()
    assert sum('/sim/' in p for p in train) == 100 and sum('/fsoco/' in p for p in train) > 1000
    assert sum('/sim/' in p for p in open(y['val']).read().split()) > 100
