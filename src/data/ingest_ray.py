"""Ray Data ingestion: resize, clip labels, scene stats, pHash dedup → manifest.parquet."""

import argparse
import json
import os
import shutil
import time
from pathlib import Path
import cv2
import numpy as np
import ray
from src.common.config import ROOT, params
from src.common.log import get_logger
from src.common.metrics import stage_metrics
from src.data.scene_stats import hamming_to, hash_matrix, scene_stats

log = get_logger('ingest')
P = params('ingest')
CLASSES = params()['classes']
OUT = ROOT / 'data/interim/frames'
cv2.setNumThreads(1)  # Ray provides the parallelism; OpenCV threads would oversubscribe the cores


def sources():
    """One row per raw image across sources: paths, session (split group) and label source."""
    rows = []
    for sess in sorted(p for p in (ROOT / 'data/raw/sim').iterdir() if p.is_dir()):
        for img in sorted(sess.glob('[0-9]*[0-9].jpg')):
            rows.append(
                {
                    'src': str(img),
                    'lbl': str(ROOT / 'data/interim/labels/sim' / sess.name / f'{img.stem}.txt'),
                    'source': 'sim',
                    'session': sess.name,
                    'label_source': 'gt_sim',
                    'hint': '',
                }
            )
    for split in ('train', 'val'):
        for img in sorted((ROOT / 'data/raw/fsoco/images' / split).iterdir()):
            rows.append(
                {
                    'src': str(img),
                    'lbl': str(ROOT / 'data/raw/fsoco/labels' / split / f'{img.stem}.txt'),
                    'source': 'fsoco',
                    'session': img.stem.rsplit('_', 1)[0],
                    'label_source': 'fsoco',
                    'hint': 'test' if split == 'val' else '',
                }
            )
    return rows


def clip_boxes(b):
    """Clip YOLO boxes to the image (some FSOCO boxes spill past the border); drop rows that end up degenerate."""
    x1, y1 = np.clip(b[:, 1] - b[:, 3] / 2, 0, 1), np.clip(b[:, 2] - b[:, 4] / 2, 0, 1)
    x2, y2 = np.clip(b[:, 1] + b[:, 3] / 2, 0, 1), np.clip(b[:, 2] + b[:, 4] / 2, 0, 1)
    out = np.stack([b[:, 0], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], 1)
    changed = int((np.abs(out - b).max(1) > 1e-6).sum()) if len(b) else 0
    return out[(out[:, 3] > 1e-3) & (out[:, 4] > 1e-3)], changed


def process(row):
    """Decode, cap the long side at max_side, write JPEG + label into the frames tree, compute scene stats and label stats."""
    src, stem = Path(row['src']), Path(row['src']).stem
    img_out = OUT / 'images' / row['source'] / row['session'] / f'{stem}.jpg'
    lbl_out = OUT / 'labels' / row['source'] / row['session'] / f'{stem}.txt'
    rec = {
        **row,
        'frame_id': f"{row['source']}/{row['session']}/{stem}",
        'path': str(img_out.relative_to(ROOT)),
        'label_path': str(lbl_out.relative_to(ROOT)),
        'bytes_in': os.path.getsize(src),
        'ok': False,
    }
    img = cv2.imread(str(src))
    if img is None:
        return {**rec, 'error': 'undecodable'}
    h, w = img.shape[:2]
    s = P['max_side'] / max(h, w)
    img_out.parent.mkdir(parents=True, exist_ok=True)
    lbl_out.parent.mkdir(parents=True, exist_ok=True)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    if s < 1 or src.suffix.lower() != '.jpg':
        cv2.imwrite(str(img_out), img, [cv2.IMWRITE_JPEG_QUALITY, P['jpeg_quality']])
    else:
        shutil.copyfile(src, img_out)  # already a small JPEG: copy, no generation loss
    text = Path(row['lbl']).read_text() if Path(row['lbl']).exists() else ''
    boxes, clipped = clip_boxes(
        np.array([r.split() for r in text.splitlines() if r.strip()], dtype=float).reshape(-1, 5)
    )
    lbl_out.write_text(''.join(f'{int(k)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n' for k, cx, cy, w, h in boxes))
    counts = {f'n_{c}': int((boxes[:, 0] == k).sum()) for k, c in enumerate(CLASSES)}
    st = scene_stats(img)
    return {
        **rec,
        **counts,
        'ok': True,
        'error': '',
        'has_label': bool(text),
        'n_boxes': len(boxes),
        'boxes_clipped': clipped,
        'orig_w': w,
        'orig_h': h,
        'width': img.shape[1],
        'height': img.shape[0],
        'min_box_px': float(boxes[:, 4].min() * img.shape[0]) if len(boxes) else 0.0,
        **st,
    }


def mark_duplicates(df):
    """Greedy near-duplicate removal within each session (pHash within phash_max_dist bits of a kept frame). Test frames go first and are never dropped."""
    df['dup'] = False
    for _, g in df[df.ok].groupby('session'):
        g = g.sort_values('hint', ascending=False, kind='stable')
        H, kept = hash_matrix(g.phash), []
        for pos, i in enumerate(g.index):
            if g.at[i, 'hint'] != 'test' and kept and hamming_to(H[kept], H[pos]).min() <= P['phash_max_dist']:
                df.at[i, 'dup'] = True
            else:
                kept.append(pos)
    return df


def main():
    """Run ingestion over all sources and write the manifest and report."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='benchmark on the first N rows')
    ap.add_argument('--num-cpus', type=int, default=P['ray']['num_cpus'])
    ap.add_argument('--report', default=str(ROOT / 'reports/ingest.json'))
    a = ap.parse_args()
    with stage_metrics('ingest', log) as m:
        rows = sources()
        rows = rows[:: max(1, len(rows) // a.limit)][: a.limit] if a.limit else rows
        ray.init(
            num_cpus=a.num_cpus,
            object_store_memory=P['ray']['object_store_mb'] * 2**20,
            include_dashboard=False,
            log_to_driver=False,
        )
        log.info('ingesting %d images with %d Ray CPUs', len(rows), a.num_cpus)
        t0 = time.time()
        df = ray.data.from_items(rows, override_num_blocks=a.num_cpus * 8).map(process).to_pandas()
        t_ray, mb = time.time() - t0, df.bytes_in.sum() / 2**20
        ray.shutdown()
        df = mark_duplicates(df)
        df['blurry'] = df.blur < P['min_blur_var']
        df.to_parquet(ROOT / 'data/interim/manifest.parquet', index=False)
        m['throughput'] = {'frames_s': len(df) / t_ray, 'mb_s': mb / t_ray}
    report = {
        'frames': len(df),
        'failed': int((~df.ok).sum()),
        'duplicates': int(df.dup.sum()),
        'boxes_clipped': int(df.boxes_clipped.sum()),
        'blurry': int(df.blurry.sum()),
        'no_label': int((df.ok & ~df.has_label).sum()),
        'by_source': df.groupby('source').size().to_dict(),
        'input_mb': round(mb, 1),
        'num_cpus': a.num_cpus,
        'ray_s': round(t_ray, 1),
        'total_s': round(m['duration_s'], 1),
        'frames_s': round(len(df) / t_ray, 1),
        'mb_s': round(mb / t_ray, 1),
    }
    Path(a.report).write_text(json.dumps(report, indent=1))
    log.info('%s', report)


if __name__ == '__main__':
    main()
