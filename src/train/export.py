"""ONNX export, drift reference histograms and latency benchmark."""

import argparse
import hashlib
import json
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from src.common.config import ROOT, mlflow_setup, params
from src.common.log import get_logger
from src.common.metrics import stage_metrics
from src.train.pyfunc_model import ConeModel

log = get_logger('export')
P = params('export')


def quantile_hist(x, bins):
    """Reference histogram on training-quantile edges (so reference shares are ~uniform and PSI is well-conditioned)."""
    edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return {'edges': edges.tolist(), 'hist': (np.histogram(x, edges)[0] / len(x)).tolist()}


def main():
    """Export, build the drift reference, benchmark, log to the train run."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default=str(ROOT / 'models/candidate.pt'))
    a = ap.parse_args()
    with stage_metrics('export', log):
        onnx = Path(
            YOLO(a.weights).export(
                format='onnx', imgsz=params('train')['imgsz'], opset=P['opset'], half=P['half'], simplify=True, device=0
            )
        ).resolve()  # device='cpu' would hide the GPU from ORT
        model = ConeModel().load(str(onnx))
        splits = pd.read_parquet(ROOT / 'data/processed/splits.parquet')
        man = pd.read_parquet(ROOT / 'data/interim/manifest.parquet').merge(
            splits[['frame_id', 'split']], on='frame_id'
        )
        train = man[(man.split == 'train') & man.source.isin(P['drift_sources'])]
        val = splits[(splits.split == 'val') & splits.source.isin(P['drift_sources'])].sample(
            P['bench_images'], random_state=params()['seed']
        )
        lat, conf, box_h = [], [], []
        for p in val.path:
            img = cv2.imread(str(ROOT / p))
            t = time.perf_counter()
            d = model.detect(img)
            lat.append(((time.perf_counter() - t) * 1000, d['infer_ms']))
            conf += d['scores']
            box_h += [(b[3] - b[1]) / img.shape[0] for b in d['boxes']]
        e2e, inf = np.array(lat[5:]).T  # skip warm-up
        ref = {k: quantile_hist(train[k].to_numpy(), P['drift_bins']) for k in ('luma', 'saturation', 'blur')}
        ref |= {
            'conf': quantile_hist(np.array(conf), P['drift_bins']),
            'box_h': quantile_hist(np.array(box_h), P['drift_bins']),
        }
        (ROOT / 'models/drift_reference.json').write_text(json.dumps(ref))
        rep = {
            'onnx': str(onnx.relative_to(ROOT)),
            'onnx_md5': hashlib.md5(onnx.read_bytes()).hexdigest(),
            'onnx_mb': round(onnx.stat().st_size / 2**20, 2),
            'provider': model.provider,
            'infer_p50_ms': round(float(np.percentile(inf, 50)), 2),
            'infer_p95_ms': round(float(np.percentile(inf, 95)), 2),
            'e2e_p95_ms': round(float(np.percentile(e2e, 95)), 2),
        }
        (ROOT / 'reports/export.json').write_text(json.dumps(rep, indent=1))
        log.info('%s', rep)
        run_id = (
            json.loads((ROOT / 'reports/train.json').read_text())['run_id']
            if Path(a.weights).name == 'candidate.pt'
            else None
        )
        if run_id:
            mlflow = mlflow_setup()
            with mlflow.start_run(run_id=run_id):
                mlflow.log_metrics({f'export/{k}': v for k, v in rep.items() if isinstance(v, float)})
                mlflow.log_artifact(str(onnx), 'onnx')
                mlflow.log_artifact(str(ROOT / 'models/drift_reference.json'), 'onnx')


if __name__ == '__main__':
    main()
