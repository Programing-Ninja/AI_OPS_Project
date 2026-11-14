"""Model evaluation on the test splits with Ultralytics val plus AP by box size; logs to MLflow."""

import argparse
import json
from pathlib import Path
import numpy as np
from ultralytics import YOLO
from src.common.config import ROOT, mlflow_setup, params
from src.common.log import get_logger
from src.train.data import dataset_yaml
from src.train.metrics import ap50_by_size

log = get_logger('evaluate')
CLASSES = params()['classes']


def yolo_to_px(txt, w, h):
    """Normalised YOLO label rows to pixel boxes."""
    b = np.array([r.split() for r in txt.splitlines() if r.strip()], float).reshape(-1, 5)
    return np.stack(
        [
            b[:, 0],
            (b[:, 1] - b[:, 3] / 2) * w,
            (b[:, 2] - b[:, 4] / 2) * h,
            (b[:, 1] + b[:, 3] / 2) * w,
            (b[:, 2] + b[:, 4] / 2) * h,
        ],
        1,
    )


def size_ap(model, split, imgsz, batch):
    """AP50 per box-height bin, predicting in batch-sized chunks."""
    paths = [ROOT / p for p in (ROOT / 'data/processed' / f'{split}.txt').read_text().split()]
    preds, gts = [], []
    for i in range(0, len(paths), batch):  # ultralytics loads a whole list source at once, so feed batch-sized chunks
        chunk = paths[i : i + batch]
        for p, r in zip(
            chunk, model.predict([str(x) for x in chunk], imgsz=imgsz, conf=0.001, iou=0.6, batch=batch, verbose=False)
        ):
            b, (h, w) = r.boxes, r.orig_shape
            preds.append(
                np.concatenate([b.cls.cpu().numpy()[:, None], b.conf.cpu().numpy()[:, None], b.xyxy.cpu().numpy()], 1)
            )
            gts.append(yolo_to_px(Path(str(p).replace('/images/', '/labels/')).with_suffix('.txt').read_text(), w, h))
    return ap50_by_size(preds, gts, len(CLASSES))


def evaluate(weights, splits, imgsz, batch=8):
    """Metrics per split for one set of weights."""
    model, res = YOLO(weights), {}
    for split in splits:
        m = model.val(
            data=dataset_yaml(split, split, f'eval_{split}'),
            split='val',
            imgsz=imgsz,
            batch=batch,
            plots=False,
            verbose=False,
            workers=4,
        )
        res[split] = {
            'map50_95': float(m.box.map),
            'map50': float(m.box.map50),
            'precision': float(m.box.mp),
            'recall': float(m.box.mr),
            **{f'ap50_95_{c}': float(v) for c, v in zip(CLASSES, m.box.maps)},
            **{f'ap50_size_{k}': v for k, v in size_ap(model, split, imgsz, batch).items()},
            'ms_per_img': float(m.speed['inference']),
        }
        log.info('%s %s: %s', Path(weights).name, split, {k: round(v, 4) for k, v in res[split].items()})
    return res


def main():
    """CLI: evaluate weights, write the report, log to MLflow."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--name', required=True, help='report name, e.g. baseline / candidate')
    ap.add_argument('--splits', nargs='+', default=['test_fsoco', 'test_sim'])
    ap.add_argument('--imgsz', type=int, default=params('train')['imgsz'])
    ap.add_argument('--run-id', help='log into this MLflow run (default: new run named --name)')
    a = ap.parse_args()
    if a.name == 'candidate' and not a.run_id:
        a.run_id = json.loads((ROOT / 'reports/train.json').read_text())['run_id']  # log into the training run
    res = evaluate(a.weights, a.splits, a.imgsz)
    (ROOT / 'reports').mkdir(exist_ok=True)
    (ROOT / f'reports/eval_{a.name}.json').write_text(json.dumps(res, indent=1))
    mlflow = mlflow_setup()
    with mlflow.start_run(run_id=a.run_id, run_name=None if a.run_id else a.name):
        mlflow.log_metrics({f'{s}/{k}': v for s, r in res.items() for k, v in r.items() if not np.isnan(v)})
        mlflow.log_artifact(str(ROOT / f'reports/eval_{a.name}.json'))
        if not a.run_id:
            from src.common.config import repro_tags

            mlflow.set_tags({**repro_tags(), 'role': a.name, 'weights': str(a.weights)})


if __name__ == '__main__':
    main()
