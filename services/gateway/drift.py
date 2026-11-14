from collections import deque
import numpy as np

def psi(ref, cur, eps=1e-4):
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))

class DriftMonitor:
    """Rolling window of serving-time features compared bin-wise to the training reference (quantile bins from export)."""

    def __init__(self, reference, window=200, threshold=0.2, min_n=30):
        self.ref, self.threshold, self.min_n = reference, threshold, min_n
        self.buf, self.n = {k: deque(maxlen=window) for k in reference}, 0

    def update(self, feats):
        self.n += 1
        for k, v in feats.items():
            if k in self.buf:
                self.buf[k].extend(v if isinstance(v, list) else [v])

    def psi(self):
        out = {}
        for k, b in self.buf.items():
            if min(self.n, len(b)) >= self.min_n:
                cur = np.histogram(np.array(b), np.array(self.ref[k]['edges']))[0] / len(b)
                out[k] = round(psi(np.array(self.ref[k]['hist']), cur), 4)
        return out

    def status(self):
        p = self.psi()
        m = max(p.values(), default=0.0)
        return {'window': self.buf[next(iter(self.buf))].maxlen, 'n': min(self.n, self.buf[next(iter(self.buf))].maxlen), 'features': p, 'max_psi': m, 'threshold': self.threshold, 'alert': m > self.threshold}
