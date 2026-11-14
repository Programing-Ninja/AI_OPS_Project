"""Project paths, params.yaml access, simulator camera and MLflow set-up helpers."""

import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def params(section=None):
    """Section of params.yaml (or all of it)."""
    p = yaml.safe_load((ROOT / 'params.yaml').read_text())
    return p[section] if section else p


def fsds_camera(name='cam'):
    """Camera intrinsics/extrinsics from configs/fsds/settings.json."""
    cam = json.loads((ROOT / 'configs/fsds/settings.json').read_text())['Vehicles']['FSCar']['Cameras'][name]
    rgb, depth = cam['CaptureSettings']
    return {
        'width': rgb['Width'],
        'height': rgb['Height'],
        'fov_deg': rgb['FOV_Degrees'],
        'depth_size': [depth['Width'], depth['Height']],
    }


def mlflow_setup(experiment='coneops'):
    """Tracking URI from env (server in compose) or a local sqlite store; artifacts under mlartifacts/."""
    import os
    import mlflow

    os.environ.setdefault('MLFLOW_TRACKING_URI', f'sqlite:///{ROOT}/mlflow.db')
    os.environ.update(
        MLFLOW_EXPERIMENT_NAME=experiment, MLFLOW_KEEP_RUN_ACTIVE='true', MLFLOW_DISABLE_AGENT_HINT='1'
    )  # ultralytics callback joins our run
    mlflow.set_tracking_uri(os.environ['MLFLOW_TRACKING_URI'])
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(ROOT / 'mlartifacts').as_uri())
    mlflow.set_experiment(experiment)
    return mlflow


def repro_tags():
    """Reproducibility contract: git commit + dirty flag, dvc.lock md5 and the split-list md5 (dataset version)."""
    import hashlib
    import subprocess

    git = lambda *a: subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else ''
    data = hashlib.md5(b''.join(md5(p).encode() for p in sorted((ROOT / 'data/processed').glob('*.txt')))).hexdigest()
    return {
        'git_commit': git('rev-parse', '--short', 'HEAD'),
        'git_dirty': str(bool(git('status', '--porcelain', '--untracked-files=no'))),
        'dvc_lock_md5': md5(ROOT / 'dvc.lock'),
        'data_version': data,
    }
