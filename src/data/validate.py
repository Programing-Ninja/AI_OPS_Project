"""Data quality gate over the manifest (fails the pipeline on violations)."""

import json
from pathlib import Path
import pandas as pd
from src.common.config import ROOT, params
from src.common.log import get_logger
from src.common.metrics import stage_metrics

log = get_logger('validate')
P = params('validate')
CLASSES = params()['classes']


def label_errors(text):
    """Malformed YOLO rows: wrong arity, unknown class, centre outside [0,1], non-positive or >1 size, box spilling out of the image."""
    errs = 0
    for r in text.splitlines():
        v = r.split()
        if not v:
            continue
        if len(v) != 5 or not v[0].isdigit() or int(v[0]) >= len(CLASSES):
            errs += 1
            continue
        cx, cy, w, h = map(float, v[1:])
        errs += not (
            0 <= cx <= 1
            and 0 <= cy <= 1
            and 0 < w <= 1
            and 0 < h <= 1
            and cx - w / 2 > -0.01
            and cx + w / 2 < 1.01
            and cy - h / 2 > -0.01
            and cy + h / 2 < 1.01
        )
    return errs


def run_checks(df):
    """Evaluate every check against its threshold."""
    ok = df[df.ok & ~df.dup]
    bad_rows = int(sum(label_errors((ROOT / p).read_text()) for p in ok.label_path))
    train_pool = ok[ok.hint != 'test']
    per_class = {c: int(train_pool[f'n_{c}'].sum()) for c in CLASSES}
    checks = {
        'decode_failures': (int((~df.ok).sum()), 0, 'max'),
        'malformed_label_rows': (bad_rows, 0, 'max'),
        'empty_frame_frac': (round(float((ok.n_boxes == 0).mean()), 4), P['max_empty_frac'], 'max'),
        'min_class_count_trainable': (min(per_class.values()), P['min_per_class'], 'min'),
        'duplicate_frac': (round(float(df.dup.mean()), 4), P['max_dup_frac'], 'max'),
        'blurry_frac': (round(float(ok.blurry.mean()), 4), P['max_blurry_frac'], 'max'),
    }
    res = {
        k: {'value': v, 'threshold': t, 'ok': bool(v <= t if kind == 'max' else v >= t)}
        for k, (v, t, kind) in checks.items()
    }
    return res, per_class


def main():
    """Run checks, write the report, exit 1 on failure."""
    with stage_metrics('validate', log):
        df = pd.read_parquet(ROOT / 'data/interim/manifest.parquet')
        res, per_class = run_checks(df)
        passed = all(c['ok'] for c in res.values())
        Path(ROOT / 'reports/validate.json').write_text(
            json.dumps({'ok': passed, 'checks': res, 'class_counts_trainable': per_class}, indent=1)
        )
        for k, c in res.items():
            (log.info if c['ok'] else log.error)(
                '%-28s %s (threshold %s) %s', k, c['value'], c['threshold'], 'OK' if c['ok'] else 'FAIL'
            )
        if not passed:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
