"""Simulator ground truth: project referee cones into 2D YOLO boxes with visibility and depth checks."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from src.common.config import ROOT, params
from src.common.log import get_logger

log = get_logger('label_sim')
P = params('label')
CLASSES = params()['classes']


def quat_to_R(w, x, y, z):
    """Rotation matrix from a (w, x, y, z) quaternion."""
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def cone_depth(depth, x1, y1, x2, y2, W, H):
    """Planar depths in the upper 60 % of the box, where only the cone (not the ground at its base) sits at the cone's distance."""
    dh, dw = depth.shape
    ys, xs = slice(int(y1 * dh / H), max(int((y1 + 0.6 * (y2 - y1)) * dh / H), int(y1 * dh / H) + 1)), slice(
        int(x1 * dw / W), max(int(x2 * dw / W), int(x1 * dw / W) + 1)
    )
    return depth[ys, xs]


def project_cones(cones, cam_t, cam_q, ground_z, cam, depth=None):
    """ENU cones -> [(cls, x1, y1, x2, y2)] in pixels. Camera body frame is x fwd, y left, z up."""
    W, H = cam['width'], cam['height']
    f = (W / 2) / np.tan(np.radians(cam['fov_deg']) / 2)
    boxes = []
    for c in cones:
        if c['color'] not in CLASSES:
            continue
        h, r = P['cone_dims_m']['large' if c['color'] == 'large_orange' else 'small']
        xc, yc, zc = (np.array([*c['xyz'], ground_z]) - cam_t) @ quat_to_R(*cam_q)
        if xc < 0.5:
            continue
        u, half = W / 2 - f * yc / xc, f * r / xc
        full = np.array([u - half, H / 2 - f * (zc + h) / xc, u + half, H / 2 - f * zc / xc])
        x1, y1, x2, y2 = np.clip(full, 0, [W - 1, H - 1, W - 1, H - 1])
        if y2 - y1 < P['min_box_px'] or (x2 - x1) * (y2 - y1) < P['min_visible_frac'] * (full[2] - full[0]) * (
            full[3] - full[1]
        ):
            continue
        if depth is not None:
            d = cone_depth(depth, x1, y1, x2, y2, W, H)
            if np.median(d) < xc - P['occlusion_margin_m']:
                continue  # mostly hidden behind something nearer
            if y2 - y1 >= P['verify_min_px'] and d.min() > xc + max(0.3, P['missing_rel'] * xc):
                continue  # only ground behind: the cone was knocked away, referee positions are initial ones
        boxes.append((CLASSES.index(c['color']), x1, y1, x2, y2))
    return boxes


def to_yolo(boxes, W, H):
    """Pixel boxes to normalised YOLO rows."""
    return ''.join(
        f'{k} {(a + c) / 2 / W:.6f} {(b + d) / 2 / H:.6f} {(c - a) / W:.6f} {(d - b) / H:.6f}\n'
        for k, a, b, c, d in boxes
    )


def label_session(sess, out, preview=0):
    """Label every frame of one capture session and return label stats."""
    meta = json.loads((sess / 'session.json').read_text())
    cam, counts, empty = meta['camera'], np.zeros(len(CLASSES), int), 0
    out.mkdir(parents=True, exist_ok=True)
    lines = (sess / 'frames.jsonl').read_text().splitlines()
    for line in lines:
        fr = json.loads(line)
        depth = cv2.imread(str(sess / f"{fr['idx']:06d}_depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        boxes = project_cones(meta['cones'], np.array(fr['cam_t']), fr['cam_q'], fr['ground_z'], cam, depth)
        (out / f"{fr['idx']:06d}.txt").write_text(to_yolo(boxes, cam['width'], cam['height']))
        for b in boxes:
            counts[b[0]] += 1
        empty += not boxes
        if fr['idx'] < preview:
            img = cv2.imread(str(sess / f"{fr['idx']:06d}.jpg"))
            for k, a, b, c, d in boxes:
                cv2.rectangle(img, (int(a), int(b)), (int(c), int(d)), (0, 255, 0), 1)
                cv2.putText(img, CLASSES[k], (int(a), int(b) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
            (out / 'preview').mkdir(exist_ok=True)
            cv2.imwrite(str(out / 'preview' / f"{fr['idx']:06d}.jpg"), img)
    return {'frames': len(lines), 'empty_frames': empty, **dict(zip(CLASSES, counts.tolist()))}


def main():
    """Label all sessions and write the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=str(ROOT / 'data/raw/sim'))
    ap.add_argument('--out', default=str(ROOT / 'data/interim/labels/sim'))
    ap.add_argument('--preview', type=int, default=0, help='draw boxes on the first N frames of each session')
    ap.add_argument('--report', default=str(ROOT / 'reports/label_sim.json'))
    a = ap.parse_args()
    stats = {}
    for sess in sorted(p for p in Path(a.raw).iterdir() if (p / 'frames.jsonl').exists()):
        stats[sess.name] = label_session(sess, Path(a.out) / sess.name, a.preview)
        log.info('%s: %s', sess.name, stats[sess.name])
    total = {k: sum(v[k] for v in stats.values()) for k in next(iter(stats.values()))}
    Path(a.report).parent.mkdir(exist_ok=True)
    Path(a.report).write_text(
        json.dumps(
            {'total': total, 'boxes_per_frame': sum(total[c] for c in CLASSES) / total['frames'], 'sessions': stats},
            indent=1,
        )
    )


if __name__ == '__main__':
    main()
