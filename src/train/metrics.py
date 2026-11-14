"""Detection metrics: IoU, average precision and AP50 by ground-truth box height."""

import numpy as np

SIZE_BINS = {'tiny': (0, 16), 'small': (16, 32), 'medium': (32, 64), 'large': (64, 1e9)}


def iou(b, G):
    """IoU of one box b (x1,y1,x2,y2) against rows of G."""
    w = np.clip(np.minimum(b[2], G[:, 2]) - np.maximum(b[0], G[:, 0]), 0, None)
    h = np.clip(np.minimum(b[3], G[:, 3]) - np.maximum(b[1], G[:, 1]), 0, None)
    inter = w * h
    return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (G[:, 2] - G[:, 0]) * (G[:, 3] - G[:, 1]) - inter + 1e-9)


def average_precision(tp, conf, npos):
    """All-point interpolated AP from per-detection TP flags."""
    if npos == 0:
        return np.nan
    o = np.argsort(-conf)
    tp = np.asarray(tp, float)[o]
    rec, prec = np.cumsum(tp) / npos, np.cumsum(tp) / np.arange(1, len(tp) + 1)
    prec = np.maximum.accumulate(np.concatenate([[0], prec, [0]])[::-1])[::-1]
    rec = np.concatenate([[0], rec, [1]])
    return float(np.sum((rec[1:] - rec[:-1]) * prec[1:]))


def ap50_by_size(preds, gts, n_cls, bins=SIZE_BINS):
    """COCO-style AP@0.5 per GT-height bin.

    GTs outside the bin are ignored, as are detections matched to them or (unmatched) outside the bin.
    preds[i]: (k,6) cls,conf,x1,y1,x2,y2 px; gts[i]: (m,5) cls,x1,y1,x2,y2 px. Returns {bin: mean AP over classes}.
    """
    out = {}
    for name, (lo, hi) in bins.items():
        aps = []
        for c in range(n_cls):
            tp, conf, npos = [], [], 0
            for P, G in zip(preds, gts):
                g, p = G[G[:, 0] == c, 1:], P[P[:, 0] == c]
                inb = ((g[:, 3] - g[:, 1]) >= lo) & ((g[:, 3] - g[:, 1]) < hi)
                npos += int(inb.sum())
                used = np.zeros(len(g), bool)
                for row in p[np.argsort(-p[:, 1])]:
                    ov = iou(row[2:], g) if len(g) else np.zeros(0)
                    ov[used] = 0
                    j = int(np.argmax(ov)) if len(ov) else -1
                    if j >= 0 and ov[j] >= 0.5:
                        used[j] = True
                        if inb[j]:
                            tp.append(1)
                            conf.append(row[1])
                    elif lo <= row[5] - row[3] < hi:
                        tp.append(0)
                        conf.append(row[1])
            ap = average_precision(tp, np.array(conf), npos)
            if not np.isnan(ap):
                aps.append(ap)
        out[name] = float(np.mean(aps)) if aps else float('nan')
    return out
