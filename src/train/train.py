"""Train stage: fine-tune locally or as a detached DDP job on the remote GPU box; MLflow logging stays local."""

import argparse
import base64
import csv
import os
import json
import shutil
import subprocess
import time
import yaml
from pathlib import Path
from src.common.config import ROOT, mlflow_setup, params, repro_tags
from src.common.log import get_logger
from src.common.metrics import stage_metrics
from src.train.data import dataset_yaml

log = get_logger('train')
P = params('train')
OVERRIDES = {}  # --set overrides, forwarded to the remote fit as base64 JSON (survives nested shell quoting)
HP = (
    'imgsz',
    'epochs',
    'batch',
    'patience',
    'optimizer',
    'lr0',
    'lrf',
    'momentum',
    'warmup_epochs',
    'mosaic',
    'close_mosaic',
    'hsv_h',
    'hsv_s',
    'hsv_v',
    'translate',
    'scale',
    'fliplr',
    'erasing',
    'amp',
    'fraction',
    'workers',
    'cache',
    'device',
)


def fit(name, sources):
    """Ultralytics fine-tune; writes runs/train/<name>. Runs locally or on the remote GPU box (no MLflow there)."""
    from ultralytics import YOLO

    data = dataset_yaml('train', 'val', name, sources, P.get('caps'))
    YOLO(str(ROOT / P['init'])).train(
        data=data,
        project=str(ROOT / 'runs/train'),
        name=name,
        exist_ok=True,
        seed=params()['seed'],
        deterministic=True,
        plots=True,
        **{k: P[k] for k in HP},
    )


def remote_fit(name, sources):
    """Sync code/params/splits to the remote box, train there, pull the run directory back."""
    host, rdir, ssh = (
        P['remote']['host'],
        P['remote']['dir'],
        ['ssh', '-o', 'IdentitiesOnly=yes', '-i', str(ROOT.home() / '.ssh/id_ed25519')],
    )
    rsync = ['rsync', '-a', '-e', ' '.join(ssh)]
    subprocess.run(
        rsync
        + [
            '--relative',
            'src',
            'params.yaml',
            'data/processed',
            'models/baseline.pt',
            'runs/datasets',
            f'{host}:{rdir}/',
        ],
        cwd=ROOT,
        check=True,
    )
    b64 = base64.b64encode(json.dumps(OVERRIDES).encode()).decode()
    job = (
        f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {P["remote"]["python"]} -m src.train.train --fit-only'
        f' --name {name} --sources {" ".join(sources)} --overrides {b64}'
        ' > logs/remote_train.log 2>&1;'
        ' echo $? > logs/remote_train.rc'
    )
    if not os.environ.get(
        'CONEOPS_ATTACH'
    ):  # attach = collect an already-running/finished remote job instead of launching one
        subprocess.run(
            ssh
            + [
                host,
                f"cd {rdir} && mkdir -p logs && rm -f logs/remote_train.rc"
                f" && setsid nohup bash -c '{job}' > /dev/null 2>&1 < /dev/null &",
            ],
            check=True,
        )  # detached: survives SSH drops
    while not (
        rc := subprocess.run(
            ssh + [host, f'cat {rdir}/logs/remote_train.rc 2>/dev/null'], capture_output=True, text=True
        ).stdout.strip()
    ):
        time.sleep(60)
    if rc != '0':
        raise SystemExit(f'remote training failed (rc={rc}), see {host}:{rdir}/logs/remote_train.log')
    (ROOT / 'runs/train').mkdir(parents=True, exist_ok=True)
    subprocess.run(rsync + [f'{host}:{rdir}/runs/train/{name}/', str(ROOT / 'runs/train' / name)], check=True)
    dataset_yaml('train', 'val', name, sources, P.get('caps'))


def main():
    """Train, log params/epoch metrics/artifacts to MLflow, write the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default=P['name'])
    ap.add_argument('--out', default=str(ROOT / 'models/candidate.pt'))
    ap.add_argument(
        '--sources',
        nargs='+',
        default=P['sources'],
        help='override for ad-hoc experiments (e.g. an FSOCO-only control)',
    )
    ap.add_argument('--report', default=str(ROOT / 'reports/train.json'))
    ap.add_argument('--fit-only', action='store_true')
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=YAML', help='experiment overrides of params:train')
    ap.add_argument('--overrides', default='', help=argparse.SUPPRESS)
    a = ap.parse_args()
    OVERRIDES.update({k: yaml.safe_load(v) for k, v in (kv.split('=', 1) for kv in a.set)})
    OVERRIDES.update(json.loads(base64.b64decode(a.overrides)) if a.overrides else {})
    P.update(OVERRIDES)
    if a.fit_only:
        return fit(a.name, a.sources)
    mlflow = mlflow_setup()
    with stage_metrics('train', log) as m, mlflow.start_run(run_name=a.name) as run:
        mlflow.set_tags(
            {
                **repro_tags(),
                'role': 'candidate',
                'init': P['init'],
                'sources': ','.join(a.sources),
                'trained_on': P['remote']['host'] if P.get('remote') else 'local',
            }
        )
        mlflow.log_params({k: P[k] for k in HP} | {'caps': P.get('caps'), 'overrides': json.dumps(OVERRIDES) or '{}'})
        t0 = time.time()
        remote_fit(a.name, a.sources) if P.get('remote') else fit(a.name, a.sources)
        rd = ROOT / 'runs/train' / a.name
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(rd / 'results.csv'))]
        for r in rows:
            mlflow.log_metrics(
                {k.replace('(B)', '').replace('/', '_'): float(v) for k, v in r.items() if k not in ('epoch', 'time')},
                step=int(float(r['epoch'])),
            )
        shutil.copy(rd / 'weights/best.pt', a.out)
        mlflow.log_artifacts(str(rd), 'train_run')
        n_train = len((ROOT / 'runs/datasets' / f'{a.name}_train.txt').read_text().split())
        m['throughput'] = {'img_s': n_train * len(rows) / (time.time() - t0)}
        mlflow.log_metrics({'n_train_images': n_train, 'epochs_run': len(rows)})
        Path(a.report).write_text(
            json.dumps(
                {
                    'run_id': run.info.run_id,
                    'name': a.name,
                    'n_train': n_train,
                    'epochs_run': len(rows),
                    'wall_s': round(time.time() - t0),
                },
                indent=1,
            )
        )
        log.info('run %s done in %.0fs', run.info.run_id, time.time() - t0)


if __name__ == '__main__':
    main()
