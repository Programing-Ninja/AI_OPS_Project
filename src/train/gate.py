"""Promotion gate: compare the candidate with @production, register it and move aliases if it passes."""

import argparse
import json
from mlflow import MlflowClient
from src.common.config import ROOT, mlflow_setup, params
from src.common.log import get_logger
from src.common.metrics import stage_metrics

log = get_logger('gate')
P = params('gate')
MODEL = 'coneops'


def production_metric(client, key):
    """Primary metric of the current @production version (baseline report before anything is registered)."""
    try:
        v = client.get_model_version_by_alias(MODEL, 'production')
        return client.get_run(v.run_id).data.metrics[key], f'v{v.version}', v.version
    except Exception:
        split, metric = key.split('/')
        return json.loads((ROOT / 'reports/eval_baseline.json').read_text())[split][metric], 'baseline', None


def register(mlflow, client, run_id, prev, name='candidate', promote=True):
    """Register the candidate (alias @candidate); promote moves @production to it and the old one to @previous."""
    existing = client.search_model_versions(f"name='{MODEL}' and run_id='{run_id}'")
    if existing:  # gate re-run on the same candidate (e.g. a queued retrain with no new data): reuse, don't duplicate
        version = existing[0].version
    else:
        version = _log(mlflow, run_id, name)
    client.set_registered_model_alias(MODEL, 'candidate', version)
    if promote:
        if prev and prev != version:
            client.set_registered_model_alias(MODEL, 'previous', prev)
        client.set_registered_model_alias(MODEL, 'production', version)
    return version


def _log(mlflow, run_id, name):
    with mlflow.start_run(run_id=run_id):
        info = mlflow.pyfunc.log_model(
            name='model',
            python_model=str(ROOT / 'src/train/pyfunc_model.py'),
            registered_model_name=MODEL,
            artifacts={
                'onnx': str(ROOT / f'models/{name}.onnx'),
                'drift_reference': str(ROOT / 'models/drift_reference.json'),
            },
            pip_requirements=[
                'onnxruntime',
                'opencv-python-headless',
                'numpy',
                'pandas',
                'mlflow',
                'prometheus_client',
            ],
        )
    return info.registered_model_version


def decide(cand, prod, p95):
    """Pass if the mAP gain and latency checks both hold."""
    checks = {'map_gain': (round(cand - prod, 4), P['min_map_gain']), 'latency_p95_ms': (p95, P['max_p95_latency_ms'])}
    return checks['map_gain'][0] >= checks['map_gain'][1] and p95 <= checks['latency_p95_ms'][1], checks


def main():
    """Gate the candidate (or bootstrap the baseline) and write the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--bootstrap',
        metavar='RUN_ID',
        help='register models/baseline.onnx unconditionally as the first @production version',
    )
    a = ap.parse_args()
    with stage_metrics('gate', log):
        mlflow = mlflow_setup()
        client = MlflowClient()
        if a.bootstrap:
            return log.info('baseline registered as v%s', register(mlflow, client, a.bootstrap, None, 'baseline'))
        run_id = json.loads((ROOT / 'reports/train.json').read_text())['run_id']
        cand = json.loads((ROOT / 'reports/eval_candidate.json').read_text())
        exp = json.loads((ROOT / 'reports/export.json').read_text())
        split, metric = P['primary_metric'].split('/')
        prod, prod_name, prod_version = production_metric(client, P['primary_metric'])
        ok, checks = decide(cand[split][metric], prod, exp['infer_p95_ms'])
        report = {
            'promoted': ok,
            'candidate_run': run_id,
            'compared_to': prod_name,
            'candidate': cand[split][metric],
            'production': prod,
            'checks': {k: {'value': v, 'threshold': t} for k, (v, t) in checks.items()},
        }
        report['registered_version'] = register(
            mlflow, client, run_id, prod_version, promote=ok
        )  # rejected models stay traceable as @candidate
        client.set_tag(run_id, 'gate', 'promoted' if ok else 'rejected')
        (ROOT / 'reports/gate.json').write_text(json.dumps(report, indent=1))
        log.info('%s', report)
        if not ok:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
