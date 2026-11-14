"""Population Stability Index drift monitoring over a rolling window of serving-time features."""

from collections import deque
import numpy as np


def psi(ref, cur, eps=1e-4):
    """PSI between reference and current bin shares (clipped to avoid log(0))."""
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


class DriftMonitor:
    """Rolling window of serving-time features compared bin-wise to the training reference (quantile bins)."""

    def __init__(self, reference, window=200, threshold=0.2, min_n=30, per_det=('conf', 'box_h'), dets_per_img=25):
        self.ref, self.threshold, self.min_n, self.window = reference, threshold, min_n, window
        # per-detection features get ~window images' worth of values, not `window` values (~8 images)
        self.buf = {k: deque(maxlen=window * (dets_per_img if k in per_det else 1)) for k in reference}
        self.n = 0

    def update(self, feats):
        """Add one image worth of features (scalars or per-detection lists)."""
        self.n += 1
        for k, v in feats.items():
            if k in self.buf:
                self.buf[k].extend(v if isinstance(v, list) else [v])

    def psi(self):
        """PSI per feature once enough images are in the window."""
        out = {}
        for k, b in self.buf.items():
            if min(self.n, len(b)) >= self.min_n:
                cur = np.histogram(np.array(b), np.array(self.ref[k]['edges']))[0] / len(b)
                out[k] = round(psi(np.array(self.ref[k]['hist']), cur), 4)
        return out

    def status(self):
        """Window size, image count, PSI per feature, max PSI and alert flag."""
        p = self.psi()
        m = max(p.values(), default=0.0)
        return {
            'window': self.window,
            'n': min(self.n, self.window),
            'features': p,
            'max_psi': m,
            'threshold': self.threshold,
            'alert': m > self.threshold,
        }
