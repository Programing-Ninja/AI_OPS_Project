import argparse
import json
import shutil
import time
from ultralytics import YOLO
from src.common.config import ROOT, mlflow_setup, params, repro_tags
from src.common.log import get_logger
from src.common.metrics import stage_metrics
from src.train.data import dataset_yaml

log = get_logger('train')
P = params('train')
HP = ('imgsz', 'epochs', 'batch', 'patience', 'optimizer', 'lr0', 'lrf', 'mosaic', 'close_mosaic', 'hsv_v', 'fraction', 'workers')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default=P['name'])
    ap.add_argument('--out', default=str(ROOT / 'models/candidate.pt'))
    a = ap.parse_args()
    mlflow = mlflow_setup()
    with stage_metrics('train', log) as m, mlflow.start_run(run_name=a.name) as run:
        mlflow.set_tags({**repro_tags(), 'role': 'candidate', 'init': P['init'], 'sources': ','.join(P['sources'])})
        data = dataset_yaml('train', 'val', a.name, P['sources'])
        mlflow.log_artifact(data, 'dataset')
        t0 = time.time()
        model = YOLO(str(ROOT / P['init']) if P['init'].startswith('models/') else P['init'])
        model.train(data=data, project=str(ROOT / 'runs/train'), name=a.name, exist_ok=True, seed=params()['seed'], deterministic=True, plots=True, **{k: P[k] for k in HP})
        best = model.trainer.best
        shutil.copy(best, a.out)
        n_train = len((ROOT / 'runs/datasets' / f'{a.name}_train.txt').read_text().split())
        m['throughput'] = {'img_s': n_train * (model.trainer.epoch + 1) / (time.time() - t0)}
        mlflow.log_metrics({'n_train_images': n_train, 'epochs_run': model.trainer.epoch + 1, 'best_fitness': float(model.trainer.best_fitness or 0)})
        (ROOT / 'reports/train.json').write_text(json.dumps({'run_id': run.info.run_id, 'name': a.name, 'best': str(best), 'n_train': n_train, 'epochs_run': model.trainer.epoch + 1}, indent=1))
        log.info('run %s best %s', run.info.run_id, best)

if __name__ == '__main__':
    main()
